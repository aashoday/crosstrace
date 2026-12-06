import json
import sqlite3

import httpx
import pytest

from crosstrace.autoannotate.ingest import read_pairs
from crosstrace.db import SCHEMA
from crosstrace.export import export_pairs, item_url

REPOS = {"scipy/scipy", "numpy/numpy"}


class FakeClient:
    def __init__(self, items=None, status=None):
        self.items = items or {}
        self.status = status or {}
        self.calls = []

    def get(self, url, params=None):
        self.calls.append(url)
        if url in self.status:
            request = httpx.Request("GET", url)
            response = httpx.Response(self.status[url], request=request)
            raise httpx.HTTPStatusError("error", request=request, response=response)
        return {"data": self.items[url]}


def make_db():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    return conn


def add_issue(conn, repo, number, title="Title", body="Body"):
    conn.execute(
        "INSERT INTO issues (repo, number, title, body) VALUES (?, ?, ?, ?)",
        (repo, number, title, body),
    )


def add_ref(conn, source, s_num, target, t_num, kind="Issue", closes=0):
    conn.execute(
        "INSERT INTO cross_refs (source_repo, source_number, source_type, "
        "target_repo, target_number, will_close_target) VALUES (?, ?, ?, ?, ?, ?)",
        (source, s_num, kind, target, t_num, closes),
    )


def run(conn, client, tmp_path, **kwargs):
    out = tmp_path / "pairs.jsonl"
    report = export_pairs(conn, client, REPOS, out, **kwargs)
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    return report, rows


def test_item_url():
    assert item_url("numpy/numpy", 5) == "https://github.com/numpy/numpy/issues/5"
    url = item_url("scipy/scipy", 7, "PullRequest")
    assert url == "https://github.com/scipy/scipy/pull/7"


def test_source_from_database_needs_no_api_call(tmp_path):
    conn = make_db()
    add_issue(conn, "scipy/scipy", 1, "Source title", "Source body")
    add_issue(conn, "numpy/numpy", 2, "Target title", "Target body")
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2, closes=1)
    client = FakeClient()
    report, rows = run(conn, client, tmp_path)
    assert client.calls == []
    assert (report.written, report.from_database, report.api_lookups) == (1, 1, 0)
    row = rows[0]
    assert row["source_url"] == "https://github.com/scipy/scipy/issues/1"
    assert row["target_url"] == "https://github.com/numpy/numpy/issues/2"
    assert row["source_title"] == "Source title"
    assert row["target_body"] == "Target body"
    assert row["will_close_target"] is True


def test_source_pr_comes_from_the_api(tmp_path):
    conn = make_db()
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 9, "numpy/numpy", 2, kind="PullRequest")
    client = FakeClient({"/repos/scipy/scipy/issues/9": {"title": "PR", "body": None}})
    report, rows = run(conn, client, tmp_path)
    assert client.calls == ["/repos/scipy/scipy/issues/9"]
    assert report.api_lookups == 1
    assert rows[0]["source_url"] == "https://github.com/scipy/scipy/pull/9"
    assert rows[0]["source_title"] == "PR"
    assert rows[0]["source_body"] == ""


def test_source_outside_the_list_is_not_exported(tmp_path):
    conn = make_db()
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "other/project", 1, "numpy/numpy", 2)
    client = FakeClient()
    report, rows = run(conn, client, tmp_path)
    assert (report.refs_total, report.refs_in_list, report.written) == (1, 0, 0)
    assert rows == []
    assert client.calls == []


@pytest.mark.parametrize("status", [404, 410, 451])
def test_unavailable_source_is_skipped_and_counted(tmp_path, status):
    conn = make_db()
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 9, "numpy/numpy", 2)
    client = FakeClient(status={"/repos/scipy/scipy/issues/9": status})
    report, rows = run(conn, client, tmp_path)
    assert rows == []
    assert report.skipped == {"source_unavailable": 1}


def test_other_http_error_stops_the_run(tmp_path):
    conn = make_db()
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 9, "numpy/numpy", 2)
    client = FakeClient(status={"/repos/scipy/scipy/issues/9": 500})
    with pytest.raises(httpx.HTTPStatusError):
        run(conn, client, tmp_path)


def test_target_missing_from_database_is_skipped(tmp_path):
    conn = make_db()
    add_issue(conn, "scipy/scipy", 1)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2)
    report, rows = run(conn, FakeClient(), tmp_path)
    assert rows == []
    assert report.skipped == {"target_not_in_database": 1}


def test_empty_title_is_skipped(tmp_path):
    conn = make_db()
    add_issue(conn, "scipy/scipy", 1, title="  ")
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2)
    report, rows = run(conn, FakeClient(), tmp_path)
    assert rows == []
    assert report.skipped == {"empty_title": 1}


def test_output_is_ordered_and_stable(tmp_path):
    conn = make_db()
    add_issue(conn, "numpy/numpy", 2)
    add_issue(conn, "numpy/numpy", 3)
    add_issue(conn, "scipy/scipy", 1)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 3)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2)
    _, first = run(conn, FakeClient(), tmp_path)
    assert [r["target_url"][-1] for r in first] == ["2", "3"]
    _, second = run(conn, FakeClient(), tmp_path)
    assert first == second
    assert not list(tmp_path.glob("*.tmp"))


def test_output_can_be_read_by_the_annotator(tmp_path):
    conn = make_db()
    add_issue(conn, "scipy/scipy", 1, body=None)
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2)
    run(conn, FakeClient(), tmp_path)
    pairs, problems = read_pairs(tmp_path / "pairs.jsonl")
    assert len(pairs) == 1
    assert problems == []


def test_progress_callback(tmp_path):
    conn = make_db()
    add_issue(conn, "scipy/scipy", 1)
    add_issue(conn, "numpy/numpy", 2)
    add_ref(conn, "scipy/scipy", 1, "numpy/numpy", 2)
    seen = []
    run(conn, FakeClient(), tmp_path, on_progress=lambda i, n: seen.append((i, n)))
    assert seen == [(1, 1)]