"""Export cross-reference pairs from SQLite to JSONL.

Each pair has the title and body of both items. The source text comes from
the issues table when it is there. Otherwise it comes from GitHub.
"""

from __future__ import annotations

import json
import os
import sqlite3
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx

UNAVAILABLE = (404, 410, 451)

_REFS = """
SELECT source_repo, source_number, source_type,
       target_repo, target_number, will_close_target
FROM cross_refs
ORDER BY source_repo, source_number, target_repo, target_number
"""


class Getter(Protocol):
    """The part of GitHubClient that the export needs."""

    def get(self, url: str, params: dict | None = None) -> dict: ...


@dataclass(frozen=True)
class ExportReport:
    """Counts for one export."""

    refs_total: int
    refs_in_list: int
    written: int
    from_database: int
    api_lookups: int
    skipped: dict[str, int]


def item_url(repo: str, number: int, source_type: str | None = None) -> str:
    """The web URL of an issue or a pull request."""
    kind = "pull" if source_type and "pull" in source_type.lower() else "issues"
    return f"https://github.com/{repo}/{kind}/{number}"


def _from_database(
    conn: sqlite3.Connection, repo: str, number: int
) -> tuple[str, str] | None:
    row = conn.execute(
        "SELECT title, body FROM issues WHERE repo = ? AND number = ?",
        (repo, number),
    ).fetchone()
    if row is None:
        return None
    return row[0] or "", row[1] or ""


def _from_api(client: Getter, repo: str, number: int) -> tuple[str, str] | None:
    try:
        page = client.get(f"/repos/{repo}/issues/{number}")
    except httpx.HTTPStatusError as error:
        if error.response.status_code in UNAVAILABLE:
            return None
        raise
    data = page["data"]
    return data.get("title") or "", data.get("body") or ""


def export_pairs(
    conn: sqlite3.Connection,
    client: Getter,
    repos: Collection[str],
    out_path: str | Path,
    on_progress: Callable[[int, int], None] | None = None,
) -> ExportReport:
    """Write the in-list pairs to a JSONL file. Return the counts."""
    rows = conn.execute(_REFS).fetchall()
    in_list = [row for row in rows if row[0] in repos and row[3] in repos]
    skipped: Counter[str] = Counter()
    from_database = 0
    api_lookups = 0
    lines: list[str] = []

    for index, row in enumerate(in_list, start=1):
        source_repo, source_number, source_type, target_repo, target_number, closes = row
        if on_progress:
            on_progress(index, len(in_list))

        target = _from_database(conn, target_repo, target_number)
        if target is None:
            skipped["target_not_in_database"] += 1
            continue
        source = _from_database(conn, source_repo, source_number)
        if source is not None:
            from_database += 1
        else:
            api_lookups += 1
            source = _from_api(client, source_repo, source_number)
            if source is None:
                skipped["source_unavailable"] += 1
                continue
        if not source[0].strip() or not target[0].strip():
            skipped["empty_title"] += 1
            continue

        record = {
            "source_repo": source_repo,
            "source_url": item_url(source_repo, source_number, source_type),
            "source_title": source[0],
            "source_body": source[1],
            "target_repo": target_repo,
            "target_url": item_url(target_repo, target_number),
            "target_title": target[0],
            "target_body": target[1],
            "source_type": source_type,
            "will_close_target": bool(closes),
        }
        lines.append(json.dumps(record, ensure_ascii=False))

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name(out.name + ".tmp")
    temporary.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    os.replace(temporary, out)
    return ExportReport(
        refs_total=len(rows),
        refs_in_list=len(in_list),
        written=len(lines),
        from_database=from_database,
        api_lookups=api_lookups,
        skipped=dict(skipped),
    )