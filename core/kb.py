"""Knowledge base: a short problem statement + fix per project, matched without any LLM call.

Matching uses a normalized error signature (timestamps, ids, addresses and numbers removed) and
Jaccard token similarity. Only entries with status "verified" and a stored patch are replayed
automatically; every other match is passed to the LLM as a hint.

Scaling: small knowledge bases are scanned in full (exact). Above FTS_MIN_ROWS entries, an indexed
exact-signature hash plus an SQLite FTS5 (BM25) lookup pick at most FTS_CANDIDATES rows, and only
those are re-ranked with the Jaccard score. If SQLite has no FTS5 the full scan is used. The number
of entries per project is capped (KB_MAX_ENTRIES); the least useful ones are pruned first.

Each project gets its own SQLite file at DATA_DIR/<project>/knowledge.db so that knowledge is
fully isolated: a corrupt or heavily-populated DB for one project does not affect any other, and
backups / exports can be done per-project.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from core import config
from core.errors import AppError
from core.extract import ERROR_RE

STATUSES = ("verified", "suggested", "open_issue")
_RANK = {"verified": 3, "suggested": 2, "open_issue": 1}
FTS_MIN_ROWS = 200       # at or below this many entries a full scan is cheap and exact
FTS_CANDIDATES = 50      # rows handed to the Jaccard re-ranker once FTS is used

_SCHEMA = """CREATE TABLE IF NOT EXISTS kb (
    id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL, signature TEXT NOT NULL,
    norm TEXT NOT NULL, problem TEXT NOT NULL, category TEXT DEFAULT '', fix_text TEXT DEFAULT '',
    patch_file TEXT DEFAULT '', patch_blocks TEXT DEFAULT '', status TEXT NOT NULL,
    link TEXT DEFAULT '', hits INTEGER DEFAULT 0, created TEXT, updated TEXT)"""


def _db_path(project: str) -> Path:
    """Return the path to the SQLite file for *project*.

    Projects get their own subdirectory under DATA_DIR so the KB file is co-located with any
    other per-project data we may add later.  An empty/missing project name falls back to the
    legacy shared location so that existing entries are still accessible during migration.
    """
    if project:
        d = config.DATA_DIR / project
        d.mkdir(parents=True, exist_ok=True)
        return d / "knowledge.db"
    # Legacy fallback (no project name): use the shared file.
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    return config.DATA_DIR / "knowledge.db"


def _hash(norm: str) -> str:
    return hashlib.sha1(norm.encode("utf-8")).hexdigest()


def _fts_text(norm: str) -> str:
    return " ".join(sorted(_tokens(norm)))


def _has_fts(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'kb_fts'").fetchone() is not None


def _fts_put(conn: sqlite3.Connection, entry_id: int, norm: str) -> None:
    conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (entry_id,))
    conn.execute("INSERT INTO kb_fts(rowid, toks) VALUES (?, ?)", (entry_id, _fts_text(norm)))


def _up_to_date(conn: sqlite3.Connection) -> bool:
    """True when the schema needs no migration (checked without taking a write lock)."""
    if "norm_hash" not in {r[1] for r in conn.execute("PRAGMA table_info(kb)")} or not _has_fts(conn):
        return False
    if conn.execute("SELECT 1 FROM kb WHERE norm_hash IS NULL OR norm_hash = '' LIMIT 1").fetchone():
        return False
    return (conn.execute("SELECT COUNT(*) FROM kb_fts").fetchone()[0]
            == conn.execute("SELECT COUNT(*) FROM kb").fetchone()[0])


def _migrate(conn: sqlite3.Connection) -> None:
    if "norm_hash" not in {r[1] for r in conn.execute("PRAGMA table_info(kb)")}:
        conn.execute("ALTER TABLE kb ADD COLUMN norm_hash TEXT DEFAULT ''")
    conn.execute("CREATE INDEX IF NOT EXISTS kb_norm_hash ON kb(norm_hash)")
    for row in conn.execute("SELECT id, norm FROM kb WHERE norm_hash IS NULL OR norm_hash = ''").fetchall():
        conn.execute("UPDATE kb SET norm_hash = ? WHERE id = ?", (_hash(row["norm"]), row["id"]))
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS kb_fts USING fts5(toks)")
    except sqlite3.OperationalError:
        return                                   # no FTS5 in this SQLite build: full scan is used
    if conn.execute("SELECT COUNT(*) FROM kb_fts").fetchone()[0] != conn.execute("SELECT COUNT(*) FROM kb").fetchone()[0]:
        conn.execute("DELETE FROM kb_fts")
        for row in conn.execute("SELECT id, norm FROM kb").fetchall():
            _fts_put(conn, row["id"], row["norm"])


def _init(conn: sqlite3.Connection) -> None:
    """Create / migrate the schema: norm_hash column + index, FTS5 table kept in step with kb.

    The web UI analyses several failures in parallel, so many connections can open an old database
    at once. The migration therefore runs inside BEGIN IMMEDIATE (one writer at a time) and checks
    again once it holds the lock; an up-to-date database never takes the lock.
    """
    conn.execute(_SCHEMA)
    if _up_to_date(conn):
        return
    conn.execute("BEGIN IMMEDIATE")
    try:
        _migrate(conn)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _conn(project: str = "") -> sqlite3.Connection:
    conn = sqlite3.connect(_db_path(project), timeout=10)
    conn.row_factory = sqlite3.Row
    _init(conn)
    return conn


def _candidates(conn: sqlite3.Connection, project: str, signature: str) -> list[sqlite3.Row]:
    """Rows worth scoring against *signature*: everything for a small KB, else hash + BM25 picks."""
    total = conn.execute("SELECT COUNT(*) FROM kb WHERE project = ?", (project,)).fetchone()[0]
    if total <= FTS_MIN_ROWS or not _has_fts(conn):
        return conn.execute("SELECT * FROM kb WHERE project = ?", (project,)).fetchall()
    norm = normalize(signature)
    ids = {r[0] for r in conn.execute(
        "SELECT id FROM kb WHERE project = ? AND norm_hash = ?", (project, _hash(norm)))}
    query = " OR ".join(f'"{t}"' for t in sorted(_tokens(norm)))
    if query:
        ids |= {r[0] for r in conn.execute(
            "SELECT kb.id FROM kb_fts JOIN kb ON kb.id = kb_fts.rowid "
            "WHERE kb_fts MATCH ? AND kb.project = ? ORDER BY bm25(kb_fts) LIMIT ?",
            (query, project, FTS_CANDIDATES))}
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    return conn.execute(f"SELECT * FROM kb WHERE id IN ({marks})", list(ids)).fetchall()


def _remove(conn: sqlite3.Connection, entry_id: int) -> int:
    cur = conn.execute("DELETE FROM kb WHERE id = ?", (entry_id,))
    if _has_fts(conn):
        conn.execute("DELETE FROM kb_fts WHERE rowid = ?", (entry_id,))
    return cur.rowcount


def _prune(conn: sqlite3.Connection, project: str, keep_id: int) -> None:
    """Keep at most KB_MAX_ENTRIES per project: drop open_issue, then suggested, then the
    least-used / oldest entries first. The entry just written is never pruned."""
    over = conn.execute("SELECT COUNT(*) FROM kb WHERE project = ?", (project,)).fetchone()[0] - config.KB_MAX_ENTRIES
    if over <= 0:
        return
    victims = conn.execute(
        "SELECT id FROM kb WHERE project = ? AND id != ? ORDER BY CASE status WHEN 'verified' THEN 3 "
        "WHEN 'suggested' THEN 2 ELSE 1 END, hits, updated LIMIT ?", (project, keep_id, over)).fetchall()
    for row in victims:
        _remove(conn, row["id"])


def _public(row: sqlite3.Row) -> dict:
    data = dict(row)
    data.pop("norm", None)
    data.pop("norm_hash", None)
    data["patch_blocks"] = json.loads(data["patch_blocks"]) if data.get("patch_blocks") else []
    return data


def signature_of(log: str) -> str:
    """Short, stable description of the error taken from a failure log."""
    lines = [l.strip() for l in (log or "").splitlines() if l.strip()]
    e_lines = [l[1:].strip() for l in lines if re.match(r"^E\s", l)]
    if e_lines:
        chosen = e_lines[:3]
    else:
        hits = [l for l in lines if ERROR_RE.search(l)]
        chosen = list(dict.fromkeys(hits[:2] + hits[-1:])) if hits else lines[-3:]
    return " | ".join(chosen)[:400]


def normalize(text: str) -> str:
    t = (text or "").lower()
    t = re.sub(r"\b\d{4}-\d{2}-\d{2}[t ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?z?", " ", t)
    t = re.sub(r"\b\d{1,2}:\d{2}:\d{2}(?:[.,]\d+)?\b", " ", t)
    t = re.sub(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", " ", t)
    t = re.sub(r"\b0x[0-9a-f]+\b", " ", t)
    t = re.sub(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", " ", t)
    t = re.sub(r"\b[0-9a-f]{12,}\b", " ", t)
    t = re.sub(r"\d+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _tokens(norm: str) -> set[str]:
    return set(re.findall(r"[a-z_]{2,}", norm))


def similarity(a: str, b: str) -> float:
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = _tokens(na), _tokens(nb)
    if len(ta) < 2 or len(tb) < 2:
        return 0.0
    return round(len(ta & tb) / len(ta | tb), 3)


def search(project: str, signature: str, limit: int = 3, min_score: float = 0.4) -> list[dict]:
    with closing(_conn(project)) as conn:
        rows = _candidates(conn, project, signature)
    scored = []
    for row in rows:
        score = similarity(signature, row["signature"])
        if score >= min_score:
            entry = _public(row)
            entry["score"] = score
            scored.append(entry)
    scored.sort(key=lambda e: (e["score"], _RANK[e["status"]]), reverse=True)
    return scored[:limit]


def reusable(hints: list[dict]) -> dict | None:
    """First hint that can be replayed without the LLM (verified, has a patch, similar enough)."""
    for hint in hints:
        if (hint["status"] == "verified" and hint["patch_blocks"] and hint["patch_file"]
                and hint["score"] >= config.KB_MATCH_THRESHOLD):
            return hint
    return None


def record(project: str, signature: str, problem: str, category: str = "", fix_text: str = "",
           status: str = "suggested", patch_file: str = "", patch_blocks: list | None = None,
           link: str = "") -> dict:
    if status not in STATUSES:
        raise ValueError(f"unknown KB status: {status}")
    if not (signature or "").strip() or not (problem or "").strip():
        raise AppError("A knowledge-base entry needs a problem statement and an error signature.")
    from core import store
    now = store.now()
    blocks = json.dumps(patch_blocks or [])
    with closing(_conn(project)) as conn:
        existing = _candidates(conn, project, signature)
        match = next((r for r in existing if similarity(signature, r["signature"]) >= 0.95), None)
        if match:
            if _RANK[status] >= _RANK[match["status"]]:
                conn.execute(
                    "UPDATE kb SET problem=?, category=?, fix_text=?, patch_file=?, patch_blocks=?, "
                    "status=?, link=?, updated=? WHERE id=?",
                    (problem[:200], category, fix_text, patch_file, blocks, status, link or match["link"], now, match["id"]))
            entry_id = match["id"]
        else:
            norm = normalize(signature)
            cur = conn.execute(
                "INSERT INTO kb (project, signature, norm, norm_hash, problem, category, fix_text, "
                "patch_file, patch_blocks, status, link, created, updated) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (project, signature, norm, _hash(norm), problem[:200], category, fix_text,
                 patch_file, blocks, status, link, now, now))
            entry_id = cur.lastrowid
            if _has_fts(conn):
                _fts_put(conn, entry_id, norm)
            _prune(conn, project, entry_id)
        conn.commit()
        return _public(conn.execute("SELECT * FROM kb WHERE id = ?", (entry_id,)).fetchone())


def touch(entry_id: int, project: str = "") -> None:
    with closing(_conn(project)) as conn:
        conn.execute("UPDATE kb SET hits = hits + 1 WHERE id = ?", (entry_id,))
        conn.commit()


def list_entries(project: str = "") -> list[dict]:
    """Return KB entries.

    With a project name: query only that project's DB.
    Without a project name: union all per-project DBs found under DATA_DIR plus the
    legacy shared file (if present), so callers never miss entries regardless of layout.
    """
    if project:
        with closing(_conn(project)) as conn:
            rows = conn.execute(
                "SELECT * FROM kb WHERE project = ? ORDER BY updated DESC", (project,)
            ).fetchall()
        return [_public(r) for r in rows]

    # No project filter: collect from every known per-project DB and the legacy shared file.
    all_entries: list[dict] = []
    seen_ids: set[tuple] = set()   # (project, signature) dedup across files

    db_paths: list[Path] = []
    # Legacy shared file
    legacy = config.DATA_DIR / "knowledge.db"
    if legacy.exists():
        db_paths.append(legacy)
    # Per-project subdirectories
    if config.DATA_DIR.is_dir():
        for sub in sorted(config.DATA_DIR.iterdir()):
            if sub.is_dir():
                p = sub / "knowledge.db"
                if p.exists() and p != legacy:
                    db_paths.append(p)

    for db_file in db_paths:
        with closing(sqlite3.connect(db_file, timeout=10)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM kb ORDER BY updated DESC").fetchall()
        for row in rows:
            key = (row["project"], row["signature"])
            if key not in seen_ids:
                seen_ids.add(key)
                all_entries.append(_public(row))

    all_entries.sort(key=lambda e: e.get("updated", ""), reverse=True)
    return all_entries


def delete(entry_id: int, project: str = "") -> None:
    with closing(_conn(project)) as conn:
        removed = _remove(conn, entry_id)
        conn.commit()
    if removed == 0:
        raise AppError(f"Knowledge-base entry {entry_id} not found.")
