"""Minimal GitHub REST client: search issues, create issue, create PR (branch + commit), and
run a workflow on a fix branch (dispatch, find the run, download its log artifact).

Every call takes the target `repo` (owner/name) so each project can publish to its own repository.
"""
import base64
import io
import re
import time
import zipfile

import httpx

from core import config
from core.errors import GitHubError

_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")
_OWN_BRANCH_RE = re.compile(r"^log-analyser/[\w.-]+$")      # only branches created by this tool
MAX_ARTIFACT_BYTES = 50 * 1024 * 1024


def configured(repo: str = "") -> bool:
    return bool(repo and (config.GITHUB_TOKEN or config.GITHUB_DRY_RUN))


def _client() -> httpx.Client:
    if not config.GITHUB_TOKEN:
        raise GitHubError("GITHUB_TOKEN is not set.")
    return httpx.Client(
        base_url=config.GITHUB_API, timeout=30,
        headers={"Authorization": f"Bearer {config.GITHUB_TOKEN}",
                 "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28"})


def _check(resp: httpx.Response) -> dict:
    if resp.status_code >= 400:
        raise GitHubError(f"GitHub API {resp.status_code}: {resp.text[:300]}")
    return resp.json() if resp.content else {}


def _require_repo(repo: str) -> str:
    if not _REPO_RE.match(repo or ""):
        raise GitHubError("No GitHub repository configured for this project (expected owner/name).")
    return repo


def search_issues(repo: str, signature: str, limit: int = 5) -> list[dict]:
    """Existing issues matching the error signature (duplicate check). [] when unavailable."""
    if not signature or not config.GITHUB_TOKEN or not _REPO_RE.match(repo or ""):
        return []
    query = f'repo:{repo} is:issue "{signature[:120]}"'
    try:
        with _client() as client:
            data = _check(client.get("/search/issues", params={"q": query, "per_page": limit}))
    except (GitHubError, httpx.HTTPError):
        return []
    return [{"number": i["number"], "title": i["title"], "state": i["state"], "url": i["html_url"]}
            for i in data.get("items", [])]


def create_issue(repo: str, title: str, body: str, labels: list[str] | None = None) -> dict:
    repo = _require_repo(repo)
    if config.GITHUB_DRY_RUN:
        return {"dry_run": True, "url": f"https://github.com/{repo}/issues/0", "number": 0}
    with _client() as client:
        data = _check(client.post(f"/repos/{repo}/issues",
                                  json={"title": title, "body": body, "labels": labels or []}))
    return {"dry_run": False, "url": data["html_url"], "number": data["number"]}


def push_branch(repo: str, file_path: str, new_content: str, commit_message: str) -> dict:
    """Create a fix branch from the default branch with one file changed. Returns {dry_run, branch}."""
    repo = _require_repo(repo)
    branch = f"log-analyser/fix-{int(time.time())}"
    if config.GITHUB_DRY_RUN:
        return {"dry_run": True, "branch": branch}
    # Normalise path: use forward slashes, then strip any leading slash/backslash
    # (GitHub Contents API requires a clean relative path, e.g. "src/Foo.java")
    file_path = file_path.replace("\\", "/").strip("/")
    with _client() as client:
        base = _check(client.get(f"/repos/{repo}"))["default_branch"]
        ref = _check(client.get(f"/repos/{repo}/git/ref/heads/{base}"))
        _check(client.post(f"/repos/{repo}/git/refs",
                           json={"ref": f"refs/heads/{branch}", "sha": ref["object"]["sha"]}))
        # Fetch existing file sha — if the file doesn't exist yet (404) create it without sha
        existing = client.get(f"/repos/{repo}/contents/{file_path}", params={"ref": branch})
        put_body: dict = {
            "message": commit_message, "branch": branch,
            "content": base64.b64encode(new_content.encode("utf-8")).decode("ascii")}
        if existing.status_code == 200:
            put_body["sha"] = existing.json()["sha"]
        elif existing.status_code != 404:
            # Any status other than 200 (found) or 404 (new file) is a real error
            raise GitHubError(f"GitHub API {existing.status_code}: {existing.text[:300]}")
        _check(client.put(f"/repos/{repo}/contents/{file_path}", json=put_body))
    return {"dry_run": False, "branch": branch}


def open_pull_request(repo: str, branch: str, title: str, body: str) -> dict:
    """Open a pull request from an existing branch into the default branch."""
    repo = _require_repo(repo)
    if config.GITHUB_DRY_RUN:
        return {"dry_run": True, "url": f"https://github.com/{repo}/pull/0", "number": 0, "branch": branch}
    with _client() as client:
        base = _check(client.get(f"/repos/{repo}"))["default_branch"]
        pr = _check(client.post(f"/repos/{repo}/pulls",
                                json={"title": title, "body": body, "head": branch, "base": base}))
    return {"dry_run": False, "url": pr["html_url"], "number": pr["number"], "branch": branch}


def create_pull_request(repo: str, title: str, body: str, file_path: str, new_content: str,
                        commit_message: str) -> dict:
    pushed = push_branch(repo, file_path, new_content, commit_message)
    return open_pull_request(repo, pushed["branch"], title, body)


# ── workflow rerun on a fix branch ───────────────────────────────────

def dispatch_workflow(repo: str, workflow: str, ref: str, inputs: dict | None = None) -> dict:
    """Trigger a `workflow_dispatch` workflow (file name, e.g. rerun.yml) on branch *ref*."""
    repo = _require_repo(repo)
    if config.GITHUB_DRY_RUN:
        return {"dry_run": True}
    with _client() as client:
        _check(client.post(f"/repos/{repo}/actions/workflows/{workflow}/dispatches",
                           json={"ref": ref, "inputs": inputs or {}}))
    return {"dry_run": False}


def find_run(repo: str, workflow: str, branch: str) -> dict | None:
    """Latest dispatched run of *workflow* on *branch*: {id, status, conclusion, url}, or None yet."""
    repo = _require_repo(repo)
    with _client() as client:
        data = _check(client.get(f"/repos/{repo}/actions/workflows/{workflow}/runs",
                                 params={"branch": branch, "event": "workflow_dispatch", "per_page": 1}))
    runs = data.get("workflow_runs") or []
    if not runs:
        return None
    r = runs[0]
    return {"id": r["id"], "status": r["status"], "conclusion": r.get("conclusion") or "",
            "url": r.get("html_url", "")}


def download_artifact(repo: str, run_id: int, name: str) -> str:
    """Text of the first file inside the run's artifact *name* (the workflow uploads one log file)."""
    repo = _require_repo(repo)
    with _client() as client:
        listing = _check(client.get(f"/repos/{repo}/actions/runs/{run_id}/artifacts"))
        art = next((a for a in listing.get("artifacts", []) if a["name"] == name and not a.get("expired")), None)
        if art is None:
            raise GitHubError(f"The run produced no artifact named '{name}'.")
        if art.get("size_in_bytes", 0) > MAX_ARTIFACT_BYTES:
            raise GitHubError("The log artifact is too large.")
        resp = client.get(art["archive_download_url"], follow_redirects=True)
        if resp.status_code >= 400:
            raise GitHubError(f"GitHub API {resp.status_code}: {resp.text[:300]}")
    try:
        with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
            members = sorted(i.filename for i in zf.infolist() if not i.is_dir())
            if not members:
                raise GitHubError("The log artifact is empty.")
            raw = zf.read(members[0])
    except zipfile.BadZipFile as exc:
        raise GitHubError("The log artifact is not a valid zip file.") from exc
    return raw.decode("utf-8", errors="replace")[:config.MAX_LOG_CHARS]


def delete_branch(repo: str, branch: str) -> bool:
    """Best-effort removal of a branch this tool created. Never raises; True if it was deleted."""
    if config.GITHUB_DRY_RUN or not _OWN_BRANCH_RE.match(branch or "") or not _REPO_RE.match(repo or ""):
        return False
    try:
        with _client() as client:
            return client.delete(f"/repos/{repo}/git/refs/heads/{branch}").status_code == 204
    except (GitHubError, httpx.HTTPError):
        return False
