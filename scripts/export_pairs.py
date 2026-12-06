"""Export in-list cross-reference pairs to JSONL.

Example:
    uv run python scripts/export_pairs.py --out data/pairs.jsonl
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from crosstrace.db import connect
from crosstrace.export import export_pairs
from crosstrace.github import GitHubClient
from crosstrace.package_map import load_package_repos


def show_progress(index: int, total: int) -> None:
    if index % 25 == 0 or index == total:
        print(f"  {index}/{total}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="data/crosstrace.sqlite")
    parser.add_argument("--projects", default="projects.toml")
    parser.add_argument("--out", default="data/pairs.jsonl")
    args = parser.parse_args()

    repos = set(load_package_repos(args.projects).values())
    conn = connect(Path(args.db))
    # Copy the client line from scripts/mine.py if it is different.
    client = GitHubClient(token=os.environ.get("GITHUB_TOKEN"))

    report = export_pairs(conn, client, repos, args.out, on_progress=show_progress)
    print(f"cross references in the database: {report.refs_total}")
    print(f"between projects in the list:     {report.refs_in_list}")
    print(f"pairs written:                    {report.written}")
    print(f"  source text from the database:  {report.from_database}")
    print(f"  source lookups with GitHub:     {report.api_lookups}")
    for reason, count in sorted(report.skipped.items()):
        print(f"skipped, {reason}: {count}")
    print(f"saved: {args.out}")


if __name__ == "__main__":
    main()