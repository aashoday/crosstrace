"""Dense retriever with time and package filters.

Step 1: time rule and same-repository rule.
Step 2: keep the candidates of the repositories in the query traceback.
        If this leaves nothing, use all eligible candidates (fallback).
Step 3: rank by embedding score. Return the top K.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from crosstrace.baselines.embedding import EmbeddingIndex
from crosstrace.baselines.frame_rule import DEFAULT_PACKAGE_REPOS
from crosstrace.benchmark import Candidate, Query, eligible
from crosstrace.traceback_parser import parse_tracebacks


@dataclass(frozen=True)
class Retrieval:
    """The result for one query."""

    ranked: tuple[tuple[str, float], ...]
    used_package_filter: bool

    @property
    def ids(self) -> list[str]:
        return [candidate_id for candidate_id, _ in self.ranked]


class DenseRetriever:
    """Embedding search with a package filter."""

    def __init__(
        self,
        index: EmbeddingIndex,
        package_repos: Mapping[str, str] | None = None,
        use_package_filter: bool = True,
        top_k: int = 100,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        self._index = index
        self._package_repos = dict(package_repos or DEFAULT_PACKAGE_REPOS)
        self._use_filter = use_package_filter
        self._top_k = top_k
        self._by_repo: dict[str, list[Candidate]] = defaultdict(list)
        for candidate in index.pool:
            self._by_repo[candidate.repo].append(candidate)

    def _frame_repos(self, query: Query) -> list[str]:
        parsed = parse_tracebacks(f"{query.title}\n{query.body}")
        repos: list[str] = []
        for traceback in parsed:
            for package in traceback.packages:
                repo = self._package_repos.get(package)
                if repo and repo != query.repo and repo not in repos:
                    repos.append(repo)
        return repos

    def _filtered(
        self, query: Query, exclude_same_repo: bool
    ) -> tuple[list[Candidate], bool]:
        allowed = eligible(query, self._index.pool, exclude_same_repo)
        if not self._use_filter:
            return allowed, False
        repos = set(self._frame_repos(query))
        kept = [c for c in allowed if c.repo in repos]
        if kept:
            return kept, True
        return allowed, False

    def retrieve_many(
        self, queries: Sequence[Query], exclude_same_repo: bool = True
    ) -> dict[str, Retrieval]:
        """Retrieve for all queries. Queries are encoded in one batch."""
        if not queries:
            return {}
        vectors = self._index.embed_queries(queries)
        result: dict[str, Retrieval] = {}
        for query, vector in zip(queries, vectors, strict=True):
            pool, used = self._filtered(query, exclude_same_repo)
            ranked = self._index.rank_pool(
                query, vector, pool, exclude_same_repo, self._top_k
            )
            result[query.id] = Retrieval(tuple(ranked), used)
        return result


def retrieval_recall(
    results: Mapping[str, Retrieval],
    queries: Iterable[Query],
) -> float:
    """Share of gold answers that are in the retrieved list.

    This is the upper limit for any reranker that reads this list.
    """
    found = 0
    total = 0
    for query in queries:
        ids = set(results[query.id].ids) if query.id in results else set()
        total += len(query.gold)
        found += len(query.gold & ids)
    if total == 0:
        raise ValueError("no gold answers")
    return found / total


def rank_queries(
    retriever: DenseRetriever,
    queries: Iterable[Query],
    exclude_same_repo: bool = True,
) -> dict[str, list[str]]:
    """Return the run: query ID to ranked candidate IDs."""
    results = retriever.retrieve_many(list(queries), exclude_same_repo)
    return {query_id: item.ids for query_id, item in results.items()}