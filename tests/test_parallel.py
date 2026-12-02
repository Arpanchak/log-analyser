"""Parallel run analysis: concurrency, isolation of failures, no lost run updates, MCP tool."""
import json
import threading
import time

import pytest

import mcp_server
from core import config, llm, service, store
from core.errors import LLMError
from tests.conftest import cls

N = 6
LOG = "\n".join(f"tests/test_a.py::test_{i} FAILED" for i in range(N)) + "\n" + \
      "\n".join(f"FAILED tests/test_a.py::test_{i} - assert {i} == 99" for i in range(N)) + \
      f"\n=================== {N} failed in 0.1s ======================\n"


@pytest.fixture
def run(project):
    return service.submit_log("shop", LOG, "ci.log")


def _slow_llm(monkeypatch, delay=0.2, fail_on=None):
    """llm.chat that sleeps and records the peak number of simultaneous calls."""
    state = {"now": 0, "peak": 0, "calls": 0}
    lock = threading.Lock()

    def chat(messages, max_tokens=None, temperature=0.2):
        with lock:
            state["now"] += 1
            state["calls"] += 1
            state["peak"] = max(state["peak"], state["now"])
            n = state["calls"]
        time.sleep(delay)
        with lock:
            state["now"] -= 1
        if fail_on and fail_on in messages[-1]["content"]:
            raise LLMError("backend down")
        return {"content": json.dumps(cls(error_signature=f"sig {n}")), "prompt_tokens": 1,
                "completion_tokens": 1, "elapsed_s": delay}

    monkeypatch.setattr(llm, "chat", chat)
    return state


def test_failed_tests_are_analysed_concurrently(monkeypatch, run):
    state = _slow_llm(monkeypatch)
    started = time.perf_counter()
    out = service.analyse_run(run["id"], workers=3)
    elapsed = time.perf_counter() - started
    assert out["total_failed"] == N and out["analysed"] == N and out["errors"] == []
    assert out["workers"] == 3 and 2 <= state["peak"] <= 3
    assert elapsed < N * 0.2 * 0.8            # clearly faster than sequential


def test_every_case_is_linked_to_the_run_without_lost_updates(monkeypatch, run):
    _slow_llm(monkeypatch, delay=0.05)
    out = service.analyse_run(run["id"], workers=N)
    stored = store.load("runs", run["id"])
    linked = {t["id"]: t["case_id"] for t in stored["tests"] if t.get("case_id")}
    assert len(linked) == N
    assert {r["test_id"]: r["case_id"] for r in out["results"]} == linked


def test_results_keep_test_order(monkeypatch, run):
    _slow_llm(monkeypatch, delay=0.01)
    out = service.analyse_run(run["id"], workers=N)
    expected = [t["id"] for t in store.load("runs", run["id"])["tests"] if t["status"] == "failed"]
    assert [r["test_id"] for r in out["results"]] == expected


def test_one_failure_does_not_abort_the_others(monkeypatch, run):
    _slow_llm(monkeypatch, delay=0.01, fail_on="test_3")
    out = service.analyse_run(run["id"], workers=3)
    assert out["analysed"] == N - 1
    assert len(out["errors"]) == 1 and "backend down" in out["errors"][0]["error"]
    assert out["errors"][0]["test_id"].endswith("test_3")


def test_second_call_reuses_cases_without_the_llm(monkeypatch, run):
    state = _slow_llm(monkeypatch, delay=0.01)
    service.analyse_run(run["id"])
    calls = state["calls"]
    again = service.analyse_run(run["id"])
    assert again["analysed"] == N and state["calls"] == calls


def test_workers_are_clamped(monkeypatch, run):
    _slow_llm(monkeypatch, delay=0.01)
    monkeypatch.setattr(config, "ANALYSE_WORKERS", 2)
    assert service.analyse_run(run["id"])["workers"] == 2         # config default
    assert service.analyse_run(run["id"], workers=99)["workers"] == N   # capped by test count
    assert service.analyse_run(run["id"], workers=-4)["workers"] == 2   # non-positive -> default


def test_run_without_failures(monkeypatch, project):
    _slow_llm(monkeypatch)
    ok = service.submit_log("shop", "tests/test_a.py::test_ok PASSED\n", "ok.log")
    out = service.analyse_run(ok["id"])
    assert out["total_failed"] == 0 and out["results"] == [] and out["workers"] == 1


def test_unknown_run_raises(project):
    with pytest.raises(Exception, match="not found"):
        service.analyse_run("0123456789")


def test_mcp_tool_uses_parallel_analysis(monkeypatch, run):
    state = _slow_llm(monkeypatch, delay=0.05)
    out = mcp_server.analyse_all_failures(run["id"], 4)
    assert out["analysed"] == N and out["workers"] == 4 and state["peak"] >= 2
    assert "error" in mcp_server.analyse_all_failures("0123456789")


def test_store_lock_is_exclusive_and_stale_locks_are_removed(project):
    run_id = "0123456789"
    store.save("runs", {"id": run_id, "n": 0})
    lock = store._dir("runs") / f"{run_id}.lock"

    def bump(obj):
        obj["n"] += 1

    threads = [threading.Thread(target=lambda: store.update("runs", run_id, bump)) for _ in range(10)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert store.load("runs", run_id)["n"] == 10 and not lock.exists()

    lock.write_text("")                                    # crashed holder
    old = time.time() - store._LOCK_STALE_S - 5
    import os
    os.utime(lock, (old, old))
    store.update("runs", run_id, bump)
    assert store.load("runs", run_id)["n"] == 11 and not lock.exists()


def test_save_retries_when_windows_holds_the_target(monkeypatch, project):
    from pathlib import Path
    real, seen = Path.replace, {"n": 0}

    def flaky(self, target):
        seen["n"] += 1
        if seen["n"] < 3:
            raise PermissionError("in use")
        return real(self, target)

    monkeypatch.setattr(Path, "replace", flaky)
    store.save("runs", {"id": "0123456789"})
    assert seen["n"] == 3 and store.load("runs", "0123456789")["id"] == "0123456789"

    monkeypatch.setattr(Path, "replace", lambda self, target: (_ for _ in ()).throw(PermissionError("locked")))
    monkeypatch.setattr(time, "sleep", lambda s: None)
    with pytest.raises(PermissionError):
        store.save("runs", {"id": "0123456789"})


def test_lock_gives_up_after_the_deadline(monkeypatch, project):
    lock = store._dir("runs") / "0123456789.lock"
    lock.write_text("")
    monkeypatch.setattr(store, "_LOCK_STALE_S", 0)           # deadline = now; the holder is "fresh" only briefly
    real_open = store.os.open

    def denied(path, flags):
        raise PermissionError("denied")

    monkeypatch.setattr(store.os, "open", denied)
    with pytest.raises(PermissionError):
        with store.locked("runs", "0123456789"):
            pass
    monkeypatch.setattr(store.os, "open", real_open)
