import json
import sqlite3
import threading
import time
from typing import Any

from .config import DB_PATH

_lock = threading.Lock()


def _conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


_db = _conn()


def init() -> None:
    with _lock:
        _db.execute(
            """
            CREATE TABLE IF NOT EXISTS songs (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                filename TEXT NOT NULL,
                status TEXT NOT NULL,
                stage TEXT,
                error TEXT,
                duration REAL,
                analysis TEXT,
                stems TEXT,
                created_at REAL NOT NULL
            )
            """
        )
        # Migrações simples para bancos criados por versões anteriores
        cols = {r["name"] for r in _db.execute("PRAGMA table_info(songs)").fetchall()}
        if "takes" not in cols:
            _db.execute("ALTER TABLE songs ADD COLUMN takes TEXT")
        if "separate" not in cols:
            _db.execute("ALTER TABLE songs ADD COLUMN separate INTEGER NOT NULL DEFAULT 1")
        _db.commit()


def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    d = dict(r)
    d["analysis"] = json.loads(d["analysis"]) if d["analysis"] else None
    d["stems"] = json.loads(d["stems"]) if d["stems"] else []
    d["takes"] = json.loads(d["takes"]) if d.get("takes") else []
    d["separate"] = bool(d.get("separate", 1))
    return d


def create(song_id: str, title: str, filename: str, separate: bool = True) -> dict[str, Any]:
    with _lock:
        _db.execute(
            "INSERT INTO songs (id, title, filename, status, stage, separate, created_at)"
            " VALUES (?, ?, ?, 'queued', 'Na fila', ?, ?)",
            (song_id, title, filename, int(separate), time.time()),
        )
        _db.commit()
    return get(song_id)  # type: ignore[return-value]


def get(song_id: str) -> dict[str, Any] | None:
    with _lock:
        r = _db.execute("SELECT * FROM songs WHERE id = ?", (song_id,)).fetchone()
    return _row(r)


def list_all() -> list[dict[str, Any]]:
    with _lock:
        rows = _db.execute("SELECT * FROM songs ORDER BY created_at DESC").fetchall()
    return [_row(r) for r in rows]  # type: ignore[misc]


def pending_ids() -> list[str]:
    with _lock:
        rows = _db.execute(
            "SELECT id FROM songs WHERE status IN ('queued', 'processing') ORDER BY created_at"
        ).fetchall()
    return [r["id"] for r in rows]


def update(song_id: str, **fields: Any) -> None:
    if not fields:
        return
    for k in ("analysis", "stems", "takes"):
        if k in fields and fields[k] is not None:
            fields[k] = json.dumps(fields[k])
    cols = ", ".join(f"{k} = ?" for k in fields)
    with _lock:
        _db.execute(f"UPDATE songs SET {cols} WHERE id = ?", (*fields.values(), song_id))
        _db.commit()


def delete(song_id: str) -> None:
    with _lock:
        _db.execute("DELETE FROM songs WHERE id = ?", (song_id,))
        _db.commit()


def add_take(song_id: str, take: dict[str, Any]) -> None:
    """Adiciona a gravação à lista de takes e às faixas, de forma atômica."""
    with _lock:
        r = _db.execute("SELECT stems, takes FROM songs WHERE id = ?", (song_id,)).fetchone()
        stems = json.loads(r["stems"]) if r["stems"] else []
        takes = json.loads(r["takes"]) if r["takes"] else []
        stems.append(take["id"])
        takes.append(take)
        _db.execute("UPDATE songs SET stems = ?, takes = ? WHERE id = ?", (json.dumps(stems), json.dumps(takes), song_id))
        _db.commit()


def remove_take(song_id: str, take_id: str) -> bool:
    with _lock:
        r = _db.execute("SELECT stems, takes FROM songs WHERE id = ?", (song_id,)).fetchone()
        stems = [s for s in (json.loads(r["stems"]) if r["stems"] else []) if s != take_id]
        takes = json.loads(r["takes"]) if r["takes"] else []
        kept = [t for t in takes if t["id"] != take_id]
        if len(kept) == len(takes):
            return False
        _db.execute("UPDATE songs SET stems = ?, takes = ? WHERE id = ?", (json.dumps(stems), json.dumps(kept), song_id))
        _db.commit()
        return True
