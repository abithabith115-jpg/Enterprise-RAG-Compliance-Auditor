"""
backend/audit_logger.py — Tamper-Evident Audit Logger
SQLite-backed, append-only log of all queries, responses, and security checks.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

import aiosqlite

from backend.config import get_settings
from backend.models import AuditEntry

logger = logging.getLogger(__name__)
settings = get_settings()

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    entry_id    TEXT NOT NULL UNIQUE,
    session_id  TEXT NOT NULL,
    timestamp   TEXT NOT NULL,
    query       TEXT NOT NULL,
    workflow    TEXT NOT NULL,
    input_scan  TEXT NOT NULL,
    output_ver  TEXT,
    provider    TEXT,
    latency_ms  REAL,
    success     INTEGER DEFAULT 1,
    error_msg   TEXT,
    row_hash    TEXT NOT NULL
);
"""


def _compute_row_hash(data: dict) -> str:
    """SHA-256 of sorted JSON for tamper-evidence."""
    serialized = json.dumps(data, sort_keys=True, default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


class AuditLogger:
    def __init__(self):
        self._db_path = settings.audit_db_path
        self._initialized = False
        self._lock = asyncio.Lock()

    async def initialize(self) -> None:
        if self._initialized:
            return
        Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self._db_path) as db:
            await db.execute(CREATE_TABLE_SQL)
            await db.commit()
        self._initialized = True
        logger.info(f"Audit logger initialized: {self._db_path}")

    async def log(self, entry: AuditEntry) -> None:
        """Append an audit entry. Non-blocking."""
        await self.initialize()
        row_data = {
            "entry_id": entry.entry_id,
            "session_id": entry.session_id,
            "timestamp": entry.timestamp.isoformat(),
            "query": entry.query,
            "workflow": entry.workflow_mode,
            "input_scan": entry.input_scan.model_dump_json(),
            "output_ver": entry.output_verification.model_dump_json() if entry.output_verification else None,
            "provider": entry.provider_used,
            "latency_ms": entry.latency_ms,
            "success": 1 if entry.success else 0,
            "error_msg": entry.error_message,
        }
        row_hash = _compute_row_hash(row_data)

        async with self._lock:
            try:
                async with aiosqlite.connect(self._db_path) as db:
                    await db.execute(
                        """INSERT INTO audit_log
                        (entry_id, session_id, timestamp, query, workflow,
                         input_scan, output_ver, provider, latency_ms,
                         success, error_msg, row_hash)
                        VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            row_data["entry_id"], row_data["session_id"],
                            row_data["timestamp"], row_data["query"],
                            row_data["workflow"], row_data["input_scan"],
                            row_data["output_ver"], row_data["provider"],
                            row_data["latency_ms"], row_data["success"],
                            row_data["error_msg"], row_hash,
                        ),
                    )
                    await db.commit()
            except Exception as e:
                logger.error(f"Failed to write audit log: {e}")

    async def get_entries(
        self,
        limit: int = 100,
        offset: int = 0,
        session_id: Optional[str] = None,
    ) -> list[dict]:
        """Retrieve paginated audit entries."""
        await self.initialize()
        query = "SELECT * FROM audit_log"
        params: list = []
        if session_id:
            query += " WHERE session_id = ?"
            params.append(session_id)
        query += " ORDER BY timestamp DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute(query, params) as cursor:
                rows = await cursor.fetchall()
                return [dict(r) for r in rows]

    async def verify_integrity(self) -> dict[str, int]:
        """Check all rows for tampering. Returns {ok, tampered}."""
        await self.initialize()
        ok = tampered = 0
        async with aiosqlite.connect(self._db_path) as db:
            db.row_factory = aiosqlite.Row
            async with db.execute("SELECT * FROM audit_log") as cursor:
                async for row in cursor:
                    row_dict = dict(row)
                    stored_hash = row_dict.pop("row_hash")
                    row_dict.pop("id", None)
                    expected = _compute_row_hash(row_dict)
                    if expected == stored_hash:
                        ok += 1
                    else:
                        tampered += 1
                        logger.warning(f"Tampered entry detected: {row_dict.get('entry_id')}")
        return {"ok": ok, "tampered": tampered}


# ── Singleton ─────────────────────────────────────────────────
_audit_logger: Optional[AuditLogger] = None


def get_audit_logger() -> AuditLogger:
    global _audit_logger
    if _audit_logger is None:
        _audit_logger = AuditLogger()
    return _audit_logger
