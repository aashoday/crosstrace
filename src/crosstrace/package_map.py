"""Build the package-to-repository mapping from projects.toml.

The package name is the part of the repository name after the slash.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

from crosstrace.traceback_parser import canonical_name


def load_package_repos(path: str | Path = "projects.toml") -> dict[str, str]:
    """Return a map from package name to repository."""
    with Path(path).open("rb") as f:
        data = tomllib.load(f)
    mapping: dict[str, str] = {}
    for project in data.get("project", []):
        repo = str(project.get("repo", ""))
        owner, _, name = repo.partition("/")
        if not owner or not name or "/" in name:
            raise ValueError(f"bad repository name: {repo!r}")
        package = canonical_name(name)
        if package in mapping:
            raise ValueError(f"two repositories give the package {package}")
        mapping[package] = repo
    if not mapping:
        raise ValueError("no projects found")
    return mapping