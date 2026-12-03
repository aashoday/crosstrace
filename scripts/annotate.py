"""Annotate pairs with an LLM.

Example:
    uv run python scripts/annotate.py --input data/pairs.jsonl --limit 20
"""

from __future__ import annotations

import argparse

from crosstrace.autoannotate.annotate import annotate_pairs, write_review
from crosstrace.autoannotate.ingest import read_pairs
from crosstrace.autoannotate.prompt import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    build_user_message,
    prepare,
)
from crosstrace.autoannotate.provider import OllamaProvider, ProviderError
from crosstrace.autoannotate.store import AnnotationRecord, AnnotationStore
from crosstrace.autoannotate.validate import DEFAULT_MIN_CONFIDENCE


def show_progress(index: int, total: int, record: AnnotationRecord) -> None:
    label = record.label or "no verdict"
    print(f"[{index}/{total}] {record.status:<8} {label:<10} {record.pair_id}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument("--annotated", default="annotations/annotated.jsonl")
    parser.add_argument("--review", default="annotations/review.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--min-confidence", type=float, default=DEFAULT_MIN_CONFIDENCE)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    pairs, problems = read_pairs(args.input)
    print(f"pairs read: {len(pairs)}   problems: {len(problems)}")
    for problem in problems[:5]:
        print(f"  {problem}")
    if not pairs:
        return 1

    provider = OllamaProvider(args.model)
    store = AnnotationStore(args.annotated)
    if store.skipped_lines:
        print(f"warning: {store.skipped_lines} bad line(s) in {args.annotated}")
    pending = store.pending(pairs, provider.name, PROMPT_VERSION)
    print(f"model: {provider.name}   prompt: {PROMPT_VERSION}")
    print(f"already done: {len(pairs) - len(pending)}   to do: {len(pending)}")

    if args.dry_run:
        if pending:
            print("\n--- system prompt ---")
            print(SYSTEM_PROMPT)
            print("--- user message ---")
            print(build_user_message(prepare(pending[0])))
        print("\ndry run: no model call, no file written")
        return 0

    code = 0
    try:
        summary = annotate_pairs(
            pairs,
            provider,
            store,
            min_confidence=args.min_confidence,
            limit=args.limit,
            max_attempts=args.max_attempts,
            on_record=show_progress,
        )
        print(
            f"\nprocessed: {summary.processed}   accepted: {summary.accepted}   "
            f"review: {summary.review}   failed: {summary.failed}"
        )
    except ProviderError as error:
        print(f"\nstopped: {error}")
        print("finished records are saved. Run the command again to continue.")
        code = 1
    finally:
        count = write_review(store, pairs, provider.name, PROMPT_VERSION, args.review)
        print(f"review file: {args.review} ({count} pairs)")
    return code


if __name__ == "__main__":
    raise SystemExit(main())