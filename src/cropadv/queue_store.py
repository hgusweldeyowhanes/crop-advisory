"""Durable queue of uncertain scans. The phone uses IndexedDB; the server uses SQLite."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ReviewQueue:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute(
            """
            create table if not exists cases (
                id text primary key,
                created_at text not null,
                status text not null,
                payload text not null
            )
            """
        )
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def add(self, payload: dict, case_id: str | None = None) -> dict:
        case_id = case_id or f"case_{uuid4().hex[:12]}"
        existing = self._db.execute("select payload, status from cases where id = ?", (case_id,)).fetchone()
        if existing is not None:
            item = json.loads(existing["payload"])
            item["status"] = existing["status"]
            return item
        record = {
            "id": case_id,
            "created_at": payload.get("created_at") or utc_now(),
            "status": "pending",
            "label": payload.get("label"),
            "confidence": payload.get("confidence"),
            "reasons": payload.get("reasons") or [],
            "note": payload.get("note") or "",
            "lang": payload.get("lang") or "en",
            "quality": payload.get("quality") or {},
            "thumbnail": payload.get("thumbnail"),
        }
        self._db.execute(
            "insert or replace into cases (id, created_at, status, payload) values (?, ?, ?, ?)",
            (case_id, record["created_at"], "pending", json.dumps(record)),
        )
        self._db.commit()
        return record

    def list(self, status: str | None = None) -> list[dict]:
        if status:
            rows = self._db.execute(
                "select payload, status from cases where status = ? order by created_at",
                (status,),
            ).fetchall()
        else:
            rows = self._db.execute("select payload, status from cases order by created_at").fetchall()
        items = []
        for row in rows:
            item = json.loads(row["payload"])
            item["status"] = row["status"]
            items.append(item)
        return items

    def ack(self, case_id: str) -> dict | None:
        row = self._db.execute("select payload from cases where id = ?", (case_id,)).fetchone()
        if row is None:
            return None
        item = json.loads(row["payload"])
        item["status"] = "synced"
        self._db.execute("update cases set status = ?, payload = ? where id = ?", ("synced", json.dumps(item), case_id))
        self._db.commit()
        return item
