"""The annotate run: read pairs, call the model, validate, store."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from crosstrace.autoannotate.prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_message,
    prepare,
)
from crosstrace.autoannotate.provider import Provider, classify
from crosstrace.autoannotate.schema import Evidence, Label, Pair
from crosstrace.autoannotate.store import AnnotationRecord, AnnotationStore, make_record
from crosstrace.autoannotate.validate import (
    DEFAULT_MIN_CONFIDENCE,
    REASON_TEXT,
    assess,
)

OnRecord = Callable[[int, int, AnnotationRecord], None]


class ReviewItem(BaseModel):
    """One line of review.jsonl."""

    pair_id: str
    source_url: str
    target_url: str
    label: Label | None
    confidence: float | None
    reasons: list[str]
    reason_text: str
    evidence: list[Evidence]
    explanation: str


@dataclass(frozen=True)
class RunSummary:
    """Counts for one run."""

    total: int
    already_done: int
    processed: int
    accepted: int
    review: int
    failed: int


def review_item(record: AnnotationRecord) -> ReviewItem:
    """Build a review line from a record."""
    return ReviewItem(
        pair_id=record.pair_id,
        source_url=record.source_url,
        target_url=record.target_url,
        label=record.label,
        confidence=record.confidence,
        reasons=record.review_reasons,
        reason_text=" ".join(REASON_TEXT.get(c, c) for c in record.review_reasons),
        evidence=record.evidence,
        explanation=record.explanation,
    )


def annotate_pairs(
    pairs: Sequence[Pair],
    provider: Provider,
    store: AnnotationStore,
    prompt_version: str = PROMPT_VERSION,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    limit: int | None = None,
    max_attempts: int = 3,
    on_record: OnRecord | None = None,
) -> RunSummary:
    """Annotate the pairs that are not done. Save each record at once."""
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    pending = store.pending(pairs, provider.name, prompt_version)
    todo = pending if limit is None else pending[:limit]
    accepted = review = failed = 0
    for index, pair in enumerate(todo, start=1):
        prepared = prepare(pair)
        verdict = classify(
            provider,
            SYSTEM_PROMPT,
            build_user_message(prepared),
            max_attempts=max_attempts,
        )
        assessment = assess(prepared, verdict, min_confidence)
        record = make_record(pair, verdict, assessment, provider.name, prompt_version)
        store.append(record)
        if record.label is None:
            failed += 1
        elif record.status == "accepted":
            accepted += 1
        else:
            review += 1
        if on_record:
            on_record(index, len(todo), record)
    return RunSummary(
        total=len(pairs),
        already_done=len(pairs) - len(pending),
        processed=len(todo),
        accepted=accepted,
        review=review,
        failed=failed,
    )


def write_review(
    store: AnnotationStore,
    pairs: Sequence[Pair],
    model: str,
    prompt_version: str,
    path: str | Path,
) -> int:
    """Write review.jsonl. Keep the input order. Return the number of lines."""
    latest = {
        record.pair_id: record
        for record in store.records()
        if record.model == model and record.prompt_version == prompt_version
    }
    items = [
        review_item(latest[pair.pair_id])
        for pair in pairs
        if pair.pair_id in latest and latest[pair.pair_id].status == "review"
    ]
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_text(
        "".join(item.model_dump_json() + "\n" for item in items), encoding="utf-8"
    )
    os.replace(temporary, out)
    return len(items)