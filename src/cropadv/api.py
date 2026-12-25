"""HTTP inbox for scans the phone queues while offline, plus the static app."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from cropadv.queue_store import ReviewQueue
from cropadv.rag import Retriever
from cropadv.study import project_root

ROOT = project_root()
QUEUE_PATH = ROOT / "data" / "inbox.sqlite"


class CaseIn(BaseModel):
    id: str | None = Field(default=None, max_length=80)
    created_at: str | None = Field(default=None, max_length=40)
    label: str | None = Field(default=None, max_length=40)
    confidence: float | None = Field(default=None, ge=0, le=1)
    reasons: list[str] = Field(default_factory=list, max_length=12)
    note: str = Field(default="", max_length=500)
    lang: str = Field(default="en", max_length=8)
    quality: dict = Field(default_factory=dict)
    thumbnail: str | None = Field(default=None, max_length=300_000)

    @field_validator("reasons")
    @classmethod
    def short_reasons(cls, reasons: list[str]) -> list[str]:
        if any(len(reason) > 40 for reason in reasons):
            raise ValueError("reason is too long")
        return reasons


def build_app(queue_path: Path | None = None, web_dir: Path | None = None) -> FastAPI:
    path = queue_path or QUEUE_PATH
    web = web_dir or (ROOT / "web")
    queue = ReviewQueue(path)
    retriever = Retriever()
    app = FastAPI(title="Buna Guard", version="0.1.0")
    app.state.queue = queue

    @app.get("/v1/health")
    def health() -> dict:
        return {"ok": True, "service": "buna-guard"}

    @app.get("/v1/search")
    def search(q: str = "", limit: int = 5) -> dict:
        capped = max(1, min(limit, 20))
        return {"query": q, "hits": retriever.search(q, limit=capped)}

    @app.post("/v1/cases")
    def add_case(body: CaseIn) -> dict:
        record = queue.add(body.model_dump(), case_id=body.id)
        return record

    @app.get("/v1/cases")
    def list_cases(status: str | None = None) -> dict:
        return {"cases": queue.list(status=status)}

    @app.post("/v1/cases/{case_id}/ack")
    def ack_case(case_id: str) -> dict:
        item = queue.ack(case_id)
        if item is None:
            raise HTTPException(status_code=404, detail="unknown case")
        return item

    if web.exists():
        app.mount("/", StaticFiles(directory=web, html=True), name="web")
    return app
