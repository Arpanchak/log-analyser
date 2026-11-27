"""Rerun through GitHub Actions: start_ci_rerun / poll_ci_rerun / PR from the verified branch."""
from datetime import datetime, timedelta, timezone

import pytest

import app as app_module
from core import config, github, projects, service, store
from core.errors import AppError, GitHubError
from tests.conftest import PYTEST_FAIL, PYTEST_PASS, cls, fake_llm

OLD = "    return s * (1 - d) * (1 - d)"
PATCH_REPLY = f"<<<OLD\n{OLD}\n|||\n    return s * (1 - d)\n>>>NEW"
TEST_ID = "tests/test_a.py::test_boom"
FAILING = f"{TEST_ID} FAILED\n=== FAILURES ===\n___ test_boom ___\nE assert 0 == 1\n"


class FakeGitHub:
    """Replaces the network-facing github functions used by the CI rerun."""

    def __init__(self, monkeypatch):
        self.pushed, self.dispatched, self.deleted, self.opened = [], [], [], []
        self.run = None                       # what find_run returns
        self.log = PYTEST_PASS                # what download_artifact returns (or an exception)
        self.dispatch_error = None

        def push_branch(repo, file_path, new_content, msg):
            self.pushed.append((repo, file_path, msg))
            return {"dry_run": False, "branch": "log-analyser/fix-1"}

        def dispatch_workflow(repo, workflow, ref, inputs=None):
            if self.dispatch_error:
                raise self.dispatch_error
            self.dispatched.append((repo, workflow, ref, inputs))
            return {"dry_run": False}

        def download_artifact(repo, run_id, name):
            if isinstance(self.log, Exception):
                raise self.log
            return self.log

        monkeypatch.setattr(github, "push_branch", push_branch)
        monkeypatch.setattr(github, "dispatch_workflow", dispatch_workflow)
        monkeypatch.setattr(github, "find_run", lambda repo, wf, branch: self.run)
        monkeypatch.setattr(github, "download_artifact", download_artifact)
        monkeypatch.setattr(github, "delete_branch", lambda repo, branch: self.deleted.append(branch) or True)
        monkeypatch.setattr(github, "open_pull_request",
                            lambda repo, branch, title, body: self.opened.append(branch) or
                            {"dry_run": False, "url": "https://x/pr/1", "number": 1, "branch": branch})


@pytest.fixture
def ci_case(isolated, monkeypatch):
    """A patched case on a project with a CI workflow, GitHub 'live' (faked)."""
    monkeypatch.setattr(config, "GITHUB_DRY_RUN", False)
    monkeypatch.setattr(config, "GITHUB_TOKEN", "tok")
    projects.add("shop", "shop", "auto", "owner/shop", "", "rerun.yml")
    fake_llm(monkeypatch, [cls(), PATCH_REPLY, cls(summary="second look"), PATCH_REPLY, cls(summary="third")])
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    case = service.generate_patch(case["id"])
    return case["id"], FakeGitHub(monkeypatch)


def _expire(case_id):
    case = store.load("cases", case_id)
    case["rerun"]["started"] = (datetime.now(timezone.utc) - timedelta(seconds=config.CI_TIMEOUT_S + 5)).isoformat()
    store.save("cases", case)


def test_project_ci_fields_validated_and_defaulted(isolated):
    p = projects.add("shop", "shop")
    assert p["ci_workflow"] == "" and p["ci_artifact"] == "rerun-log"
    p = projects.add("shop", "shop", "auto", "", "", "rerun.yml", "my-log")
    assert p["ci_workflow"] == "rerun.yml" and p["ci_artifact"] == "my-log"
    with pytest.raises(AppError, match="ci_workflow"):
        projects.add("shop", "shop", ci_workflow="../evil.sh")
    with pytest.raises(AppError, match="ci_artifact"):
        projects.add("shop", "shop", ci_artifact="a/b")


def test_capability_requires_workflow_and_github(project, monkeypatch):
    fake_llm(monkeypatch, [cls(), PATCH_REPLY])
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    case = service.generate_patch(case["id"])
    assert case["capabilities"]["can_ci_rerun"] is False          # project has no ci_workflow
    projects.add("shop", "shop", "auto", "owner/shop", "", "rerun.yml")
    assert service.get_case(case["id"])["capabilities"]["can_ci_rerun"] is True   # dry-run counts as configured


def test_start_requires_approval_patch_and_capability(project, monkeypatch):
    fake_llm(monkeypatch, [cls(), PATCH_REPLY])
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    with pytest.raises(AppError, match="approval"):
        service.start_ci_rerun(case["id"], False)
    with pytest.raises(AppError, match="approval"):
        service.start_ci_rerun(case["id"], "yes")
    with pytest.raises(AppError, match="Generate a patch"):
        service.start_ci_rerun(case["id"], True)
    service.generate_patch(case["id"])
    with pytest.raises(AppError, match="not available"):                 # no ci_workflow on the project
        service.start_ci_rerun(case["id"], True)


def test_dry_run_pushes_nothing_and_keeps_upload_path(project, monkeypatch):
    projects.add("shop", "shop", "auto", "owner/shop", "", "rerun.yml")
    fake_llm(monkeypatch, [cls(), PATCH_REPLY])
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    service.generate_patch(case["id"])
    monkeypatch.setattr(github, "dispatch_workflow", lambda *a, **k: pytest.fail("dispatched in dry run"))
    out = service.start_ci_rerun(case["id"], True)
    assert out["rerun"]["status"] == "pending" and out["rerun"]["dry_run"] is True and "Dry run" in out["rerun"]["note"]
    assert service.submit_rerun(case["id"], PYTEST_PASS)["rerun"]["status"] == "passed"   # upload still works


def test_start_pushes_branch_dispatches_and_blocks_other_actions(ci_case):
    cid, gh = ci_case
    out = service.start_ci_rerun(cid, True)
    assert out["rerun"]["status"] == "running" and out["ci"]["branch"] == "log-analyser/fix-1"
    assert gh.pushed[0][:2] == ("owner/shop", "shop/pricing.py")
    assert gh.dispatched == [("owner/shop", "rerun.yml", "log-analyser/fix-1",
                              {"test_id": TEST_ID, "case_id": cid})]
    assert out["capabilities"]["can_ci_rerun"] is False
    with pytest.raises(AppError, match="not available"):
        service.start_ci_rerun(cid, True)
    with pytest.raises(AppError, match="in progress"):
        service.submit_rerun(cid, PYTEST_PASS)
    with pytest.raises(AppError, match="in progress"):
        service.generate_patch(cid)


def test_dispatch_failure_removes_branch_and_raises(ci_case):
    cid, gh = ci_case
    gh.dispatch_error = GitHubError("GitHub API 404: no workflow")
    with pytest.raises(GitHubError, match="404"):
        service.start_ci_rerun(cid, True)
    assert gh.deleted == ["log-analyser/fix-1"]
    assert store.load("cases", cid).get("rerun") is None


def test_poll_without_running_rerun_is_a_noop(ci_case):
    cid, _ = ci_case
    assert service.poll_ci_rerun(cid)["rerun"] is None


def test_poll_waits_while_run_is_missing_or_in_progress(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    assert service.poll_ci_rerun(cid)["rerun"]["status"] == "running"      # run not visible yet
    gh.run = {"id": 7, "status": "in_progress", "conclusion": "", "url": "https://github.com/o/r/actions/runs/7"}
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "running" and out["ci"]["run_url"].endswith("/runs/7")


def test_poll_passed_verifies_kb_and_pr_comes_from_the_branch(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    gh.run = {"id": 7, "status": "completed", "conclusion": "success", "url": "https://github.com/o/r/actions/runs/7"}
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "passed" and out["rerun"]["attempts"] == 1
    assert service.kb_list("shop")[0]["status"] == "verified"
    assert gh.deleted == []                                             # the branch is kept for the PR
    service.draft_pr(cid)
    result = service.create_pr(cid, True)
    assert gh.opened == ["log-analyser/fix-1"] and result["published"]["number"] == 1


def test_poll_failed_deletes_branch_and_reanalyses(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    gh.run, gh.log = {"id": 7, "status": "completed", "conclusion": "failure", "url": ""}, FAILING
    out = service.poll_ci_rerun(cid)
    assert out["rerun"] == {"status": "failed", "attempts": 1, "exhausted": False}
    assert gh.deleted == ["log-analyser/fix-1"] and "ci" not in out and "patch" not in out
    assert out["classification"]["summary"] == "second look"


def test_unreadable_artifact_abandons_run_and_allows_upload(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    gh.run, gh.log = {"id": 7, "status": "completed", "conclusion": "cancelled", "url": ""}, GitHubError("no artifact")
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "pending" and "cancelled" in out["rerun"]["note"]
    assert gh.deleted == ["log-analyser/fix-1"]
    assert service.submit_rerun(cid, PYTEST_PASS)["rerun"]["status"] == "passed"


def test_log_without_the_test_abandons_run(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    gh.run = {"id": 7, "status": "completed", "conclusion": "success", "url": ""}
    gh.log = "tests/other.py::t1 PASSED\ntests/other.py::t2 PASSED\n"
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "pending" and "could not be used" in out["rerun"]["note"]
    assert gh.deleted == ["log-analyser/fix-1"]


def test_run_that_never_finishes_times_out(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    _expire(cid)
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "pending" and "abandoned" in out["rerun"]["note"]
    assert gh.deleted == ["log-analyser/fix-1"]


def test_ci_starts_are_capped(ci_case):
    cid, gh = ci_case
    for _ in range(service.MAX_CI_STARTS):
        service.start_ci_rerun(cid, True)
        _expire(cid)
        service.poll_ci_rerun(cid)
    with pytest.raises(AppError, match="not available"):
        service.start_ci_rerun(cid, True)


def test_regenerating_patch_drops_the_old_branch(ci_case, monkeypatch):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    _expire(cid)
    service.poll_ci_rerun(cid)                                           # abandoned -> pending, branch deleted
    service.start_ci_rerun(cid, True)
    case = store.load("cases", cid)
    case["rerun"]["status"] = "pending"                                  # as if the run ended another way
    store.save("cases", case)
    fake_llm(monkeypatch, [PATCH_REPLY])
    service.generate_patch(cid)
    assert gh.deleted.count("log-analyser/fix-1") == 2 and "ci" not in store.load("cases", cid)


def test_pr_without_ci_branch_uses_full_create(project, monkeypatch):
    fake_llm(monkeypatch, [cls(), PATCH_REPLY])
    run = service.submit_log("shop", PYTEST_FAIL, "ci.log")
    case = service.analyse_failure(run["id"], TEST_ID)
    service.generate_patch(case["id"])
    service.submit_rerun(case["id"], PYTEST_PASS)
    service.draft_pr(case["id"])
    assert service.create_pr(case["id"], True)["published"]["dry_run"] is True


def test_http_endpoints(ci_case):
    cid, gh = ci_case
    app_module.app.config["TESTING"] = True
    client = app_module.app.test_client()
    assert client.post(f"/api/case/{cid}/ci-rerun", json={"approved": "yes"}).status_code == 400
    started = client.post(f"/api/case/{cid}/ci-rerun", json={"approved": True}).get_json()
    assert started["rerun"]["status"] == "running"
    gh.run = {"id": 7, "status": "completed", "conclusion": "success", "url": ""}
    assert client.get(f"/api/case/{cid}/ci-rerun").get_json()["rerun"]["status"] == "passed"
    r = client.post("/api/projects", json={"name": "other", "path": "shop", "ci_workflow": "w.yml", "ci_artifact": "a"})
    assert r.get_json()["ci_workflow"] == "w.yml"


def test_mcp_tools(ci_case):
    import mcp_server
    cid, gh = ci_case
    assert "error" in mcp_server.start_ci_rerun(cid)                       # approval defaults to False
    assert mcp_server.start_ci_rerun(cid, True)["rerun"]["status"] == "running"
    gh.run = {"id": 7, "status": "completed", "conclusion": "success", "url": ""}
    assert mcp_server.check_ci_rerun(cid)["rerun"]["status"] == "passed"


# ── logs that arrive from a fix branch are recognised as reruns ──────

FIX_BRANCH = "log-analyser/fix-1"


def _stray(branch=FIX_BRANCH, source="github_actions", log=FAILING):
    return service.submit_log("shop", log, "pytest-output.log", source, {"branch": branch, "run_number": "9"})


def test_log_from_a_fix_branch_is_tagged_as_rerun_and_linked(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    run = _stray()
    assert run["origin"] == "ci_rerun" and run["rerun_of"] == cid
    listed = next(r for r in service.list_runs("shop") if r["id"] == run["id"])
    assert listed["origin"] == "ci_rerun" and listed["rerun_of"] == cid
    with pytest.raises(AppError, match=f"CI rerun of case {cid}"):
        service.analyse_failure(run["id"], TEST_ID)


def test_link_survives_branch_deletion(ci_case):
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    gh.run, gh.log = {"id": 7, "status": "completed", "conclusion": "failure", "url": ""}, FAILING
    service.poll_ci_rerun(cid)                                           # failed -> branch deleted, case keeps it
    assert _stray()["rerun_of"] == cid


def test_unknown_fix_branch_is_still_a_rerun_but_unlinked(project):
    run = _stray("log-analyser/fix-999")
    assert run["origin"] == "ci_rerun" and run["rerun_of"] == ""
    with pytest.raises(AppError, match="not a new failure"):
        service.analyse_failure(run["id"], TEST_ID)


def test_normal_ci_and_uploaded_logs_are_not_reruns(project, monkeypatch):
    assert _stray("main")["origin"] == "ci"
    assert _stray("feature/x")["origin"] == "ci"
    assert _stray(FIX_BRANCH, source="upload")["origin"] == "upload"      # a person's upload is never blocked
    fake_llm(monkeypatch, [cls()])
    run = _stray(FIX_BRANCH, source="upload")
    assert service.analyse_failure(run["id"], TEST_ID)["classification"]


def test_run_link_survives_a_failed_rerun(ci_case):
    """After a failed/abandoned run the branch is gone but the case still points at the GitHub run."""
    cid, gh = ci_case
    service.start_ci_rerun(cid, True)
    url = "https://github.com/owner/shop/actions/runs/77"
    gh.run, gh.log = {"id": 77, "status": "completed", "conclusion": "failure", "url": url}, FAILING
    out = service.poll_ci_rerun(cid)
    assert out["rerun"]["status"] == "failed" and "ci" not in out and out["ci_last_run"] == url
