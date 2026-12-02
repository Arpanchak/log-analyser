import sqlite3
from contextlib import closing

import pytest

from core import config, kb
from core.errors import AppError


def test_signature_prefers_pytest_E_lines_and_error_lines():
    assert kb.signature_of("noise\nE   AssertionError: boom\nE   more") == "AssertionError: boom | more"
    assert "connection refused" in kb.signature_of("info\nERROR: connection refused\nend")
    assert kb.signature_of("one\ntwo") == "one | two"


def test_normalize_strips_volatile_parts():
    a = "2026-01-02T03:04:05Z pod abc-0 10.0.0.5:8080 failed after 120 s id 0xdeadbeef"
    b = "2027-05-06T07:08:09Z pod abc-0 10.9.9.9:9090 failed after 5 s id 0x1234abcd"
    assert kb.normalize(a) == kb.normalize(b)


def test_similarity_bounds():
    assert kb.similarity("same text here", "same text here") == 1.0
    assert kb.similarity("", "x y z") == 0.0
    assert kb.similarity("a", "b") == 0.0               # too few tokens
    assert 0 < kb.similarity("osd slow ops alert not firing", "osd slow ops alert did not fire") < 1


def test_record_search_and_status_precedence():
    first = kb.record("p", "TimeoutError waiting for pods ready", "pods never ready", "env_infra", "check registry")
    assert first["status"] == "suggested"
    hits = kb.search("p", "TimeoutError waiting for pods ready 120s")
    assert hits and hits[0]["id"] == first["id"] and hits[0]["score"] >= 0.8
    assert kb.search("other-project", "TimeoutError waiting for pods ready") == []

    verified = kb.record("p", "TimeoutError waiting for pods ready", "pods never ready", "env_infra",
                         "patched", "verified", "a.py", [["old", "new"]])
    assert verified["id"] == first["id"] and verified["status"] == "verified"
    downgraded = kb.record("p", "TimeoutError waiting for pods ready", "x", status="open_issue")
    assert downgraded["status"] == "verified"           # a lower-ranked status never overwrites


def test_reusable_requires_verified_patch_and_threshold():
    base = {"status": "verified", "patch_blocks": [["a", "b"]], "patch_file": "f.py", "score": 0.9}
    assert kb.reusable([base]) is base
    assert kb.reusable([{**base, "status": "suggested"}]) is None
    assert kb.reusable([{**base, "patch_blocks": []}]) is None
    assert kb.reusable([{**base, "score": config.KB_MATCH_THRESHOLD - 0.1}]) is None


def test_touch_list_delete_and_validation():
    e = kb.record("p", "disk full on node", "disk full")
    kb.touch(e["id"], "p")
    assert kb.list_entries("p")[0]["hits"] == 1
    assert kb.list_entries()[0]["id"] == e["id"]
    kb.delete(e["id"], "p")
    assert kb.list_entries() == []
    with pytest.raises(AppError):
        kb.delete(e["id"], "p")
    with pytest.raises(AppError):
        kb.record("p", "", "x")
    with pytest.raises(ValueError):
        kb.record("p", "sig text", "x", status="bogus")


# ── Stage A: indexed retrieval, migration, pruning ───────────────────

def _fill(project, n, prefix="widget"):
    for i in range(n):
        kb.record(project, f"{prefix}{i} handler raised unique{i} failure in module{i}", f"problem {i}")


def test_fts_path_finds_the_same_hits_as_the_full_scan(monkeypatch):
    _fill("p", 12)
    kb.record("p", "TimeoutError waiting for pods ready in namespace", "pods never ready", "env_infra")
    query = "TimeoutError waiting for pods ready in namespace 120s"
    full = kb.search("p", query)
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)                    # force hash + BM25 candidates
    indexed = kb.search("p", query)
    assert [e["id"] for e in indexed] == [e["id"] for e in full] and indexed[0]["problem"] == "pods never ready"
    assert kb.search("p", "completely different words here nothing alike") == []
    assert kb.search("p", "12345 67890") == []                    # no tokens: nothing to query


def test_fts_path_scans_only_a_bounded_candidate_set(monkeypatch):
    _fill("p", 30)
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)
    monkeypatch.setattr(kb, "FTS_CANDIDATES", 5)
    with closing(kb._conn("p")) as conn:
        rows = kb._candidates(conn, "p", "widget3 handler raised unique3 failure in module3")
    assert 1 <= len(rows) <= 5


def test_record_dedups_through_the_indexed_path(monkeypatch):
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)
    first = kb.record("p", "disk full on node a", "disk full")
    again = kb.record("p", "disk full on node a", "disk full", status="verified")
    assert again["id"] == first["id"] and len(kb.list_entries("p")) == 1


def test_delete_keeps_the_index_in_step(monkeypatch):
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)
    e = kb.record("p", "disk full on node a", "disk full")
    kb.record("p", "something else entirely wrong", "other")
    kb.delete(e["id"], "p")
    assert kb.search("p", "disk full on node a") == []


def test_old_database_is_migrated_and_indexed(monkeypatch):
    path = kb._db_path("p")
    with closing(sqlite3.connect(path)) as conn:                  # a DB written before Stage A
        conn.execute(kb._SCHEMA)
        conn.execute("INSERT INTO kb (project, signature, norm, problem, status) VALUES "
                     "('p', 'disk full on node a', ?, 'disk full', 'suggested')", (kb.normalize("disk full on node a"),))
        conn.commit()
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)
    assert kb.search("p", "disk full on node a")[0]["problem"] == "disk full"
    again = kb.record("p", "disk full on node a", "disk full")    # exact-hash dedup works on migrated rows
    assert len(kb.list_entries("p")) == 1 and again["status"] == "suggested"
    assert "norm_hash" not in kb.list_entries("p")[0]


def test_works_without_fts5(monkeypatch):
    monkeypatch.setattr(kb, "FTS_MIN_ROWS", 0)
    real_connect = sqlite3.connect

    class NoFts(sqlite3.Connection):
        def execute(self, sql, *args):
            if "fts5" in sql:
                raise sqlite3.OperationalError("no such module: fts5")
            return super().execute(sql, *args)

    monkeypatch.setattr(sqlite3, "connect", lambda *a, **k: real_connect(*a, factory=NoFts, **k))
    e = kb.record("p", "disk full on node a", "disk full")
    assert kb.search("p", "disk full on node a")[0]["id"] == e["id"]
    kb.delete(e["id"], "p")
    assert kb.list_entries("p") == []


def test_prune_drops_least_valuable_first(monkeypatch):
    monkeypatch.setattr(config, "KB_MAX_ENTRIES", 3)
    kb.record("p", "alpha one failure text", "keep verified", status="verified")
    issue = kb.record("p", "bravo two failure text", "open issue", status="open_issue")
    kb.record("p", "charlie three failure text", "suggested", status="suggested")
    newest = kb.record("p", "delta four failure text", "newest", status="open_issue")
    kept = {e["problem"] for e in kb.list_entries("p")}
    assert len(kept) == 3 and "keep verified" in kept and "newest" in kept and "open issue" not in kept
    assert issue["id"] not in {e["id"] for e in kb.list_entries("p")} and newest["id"]


def _old_db(project="p", rows=3):
    """A database written before Stage A: no norm_hash column, no FTS table."""
    with closing(sqlite3.connect(kb._db_path(project))) as conn:
        conn.execute(kb._SCHEMA)
        for i in range(rows):
            conn.execute("INSERT INTO kb (project, signature, norm, problem, status) VALUES (?, ?, ?, ?, 'suggested')",
                         (project, f"disk full on node{i}", kb.normalize(f"disk full on node{i}"), f"p{i}"))
        conn.commit()


def _open_concurrently(n=8):
    import threading
    barrier, errors = threading.Barrier(n), []

    def worker():
        try:
            barrier.wait()
            kb.search("p", "disk full on node1")
        except Exception as exc:                      # noqa: BLE001 - the test reports whatever escaped
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker) for _ in range(n)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    return errors


def test_parallel_requests_can_open_an_old_database(monkeypatch):
    """The UI analyses 5 failures at once; they all hit the migration together."""
    _old_db()
    assert _open_concurrently() == []
    with closing(kb._conn("p")) as conn:
        assert kb._up_to_date(conn)
    assert len(kb.list_entries("p")) == 3


def test_current_database_does_not_take_the_migration_lock():
    kb.record("p", "disk full on node a", "disk full")
    blocker = sqlite3.connect(kb._db_path("p"), timeout=0.1)
    blocker.execute("BEGIN IMMEDIATE")                # another writer holds the lock
    try:
        assert kb.search("p", "disk full on node a")  # read-only open must not wait for it
    finally:
        blocker.rollback()
        blocker.close()


def test_failed_migration_is_rolled_back(monkeypatch):
    _old_db()
    with monkeypatch.context() as m:
        m.setattr(kb, "_migrate", lambda conn: (_ for _ in ()).throw(sqlite3.OperationalError("boom")))
        with pytest.raises(sqlite3.OperationalError, match="boom"):
            kb.search("p", "disk full on node1")
    assert kb.search("p", "disk full on node1")       # a later request migrates cleanly
