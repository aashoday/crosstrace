from datetime import UTC, datetime

import numpy as np
import pytest

from crosstrace.baselines.embedding import EmbeddingIndex
from crosstrace.benchmark import Candidate, Query
from crosstrace.evaluation import SYSTEMS
from crosstrace.retriever import DenseRetriever, rank_queries, retrieval_recall

VOCAB = ("apple", "banana", "cherry")


class FakeEncoder:
    name = "fake"

    def encode(self, texts):
        rows = [[float(t.lower().split().count(w)) for w in VOCAB] for t in texts]
        return np.array(rows, dtype=np.float32)


TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/env/site-packages/numpy/mod.py", line 5, in f\n'
    "ValueError: bad value"
)


def day(n):
    return datetime(2024, 1, n, tzinfo=UTC)


def cand(id_, title, repo="numpy/numpy", d=1):
    return Candidate(
        id=id_, repo=repo, kind="issue", title=title, body="", date=day(d)
    )


def query(title, body="", repo="scipy/scipy", d=10, gold=(), id_="q"):
    return Query(
        id=id_,
        repo=repo,
        title=title,
        body=body,
        date=day(d),
        gold=frozenset(gold),
    )


def make(pool, **kwargs):
    return DenseRetriever(EmbeddingIndex(pool, FakeEncoder()), **kwargs)


def test_package_filter_keeps_only_frame_repos():
    pool = [
        cand("np1", "cherry", repo="numpy/numpy"),
        cand("pd1", "apple", repo="pandas-dev/pandas"),
    ]
    q = query("apple", body=TRACEBACK)
    result = make(pool).retrieve_many([q])["q"]
    assert result.ids == ["np1"]
    assert result.used_package_filter


def test_filter_can_be_turned_off():
    pool = [
        cand("np1", "cherry", repo="numpy/numpy"),
        cand("pd1", "apple", repo="pandas-dev/pandas"),
    ]
    q = query("apple", body=TRACEBACK)
    result = make(pool, use_package_filter=False).retrieve_many([q])["q"]
    assert result.ids == ["pd1", "np1"]
    assert not result.used_package_filter


def test_fallback_without_traceback():
    pool = [cand("np1", "apple"), cand("pd1", "apple", repo="pandas-dev/pandas")]
    result = make(pool).retrieve_many([query("apple")])["q"]
    assert set(result.ids) == {"np1", "pd1"}
    assert not result.used_package_filter


def test_fallback_when_filter_leaves_nothing():
    pool = [cand("pd1", "apple", repo="pandas-dev/pandas")]
    q = query("apple", body=TRACEBACK)
    result = make(pool).retrieve_many([q])["q"]
    assert result.ids == ["pd1"]
    assert not result.used_package_filter


def test_time_rule_still_applies_after_filter():
    pool = [cand("old", "apple", d=2), cand("new", "apple", d=20)]
    q = query("apple", body=TRACEBACK, d=10)
    assert make(pool).retrieve_many([q])["q"].ids == ["old"]


def test_same_repo_is_never_used():
    pool = [cand("own", "apple", repo="scipy/scipy"), cand("np1", "apple")]
    assert make(pool).retrieve_many([query("apple")])["q"].ids == ["np1"]


def test_top_k_cuts_the_list():
    pool = [cand(f"d{n}", "apple") for n in range(5)]
    result = make(pool, top_k=2).retrieve_many([query("apple")])["q"]
    assert len(result.ids) == 2


def test_retrieval_recall():
    pool = [cand("good", "apple"), cand("bad", "cherry")]
    queries = [
        query("apple", gold={"good"}, id_="q1"),
        query("apple", gold={"missing"}, id_="q2"),
    ]
    results = make(pool).retrieve_many(queries)
    assert retrieval_recall(results, queries) == pytest.approx(0.5)


def test_retrieval_recall_needs_gold():
    with pytest.raises(ValueError):
        retrieval_recall({}, [query("apple")])


def test_rank_queries_gives_the_run_format():
    pool = [cand("good", "apple"), cand("bad", "cherry")]
    run = rank_queries(make(pool), [query("apple", gold={"good"})])
    assert run == {"q": ["good", "bad"]}


def test_bad_top_k():
    with pytest.raises(ValueError):
        make([cand("a", "apple")], top_k=0)


def test_system_is_in_the_runner_registry():
    assert "dense" in SYSTEMS