"""HTTP inbox for scans the phone queues while offline, plus the static app."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from cropadv.queue_store import ReviewQueue
from cropadv.rag import Retriever
from cropadv.study import project_root

ROOT = project_root()
QUEUE_PATH = ROOT / "data" / "inbox.sqlite"


class CaseIn(BaseModel):
    id: str | None = None
    created_at: str | None = None
    label: str | None = None
    confidence: float | None = None
    reasons: list[str] = Field(default_factory=list)
    note: str = ""
    lang: str = "en"
    quality: dict = Field(default_factory=dict)
    thumbnail: str | None = None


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
    def search(q: str, limit: int = 5) -> dict:
        return {"query": q, "hits": retriever.search(q, limit=limit)}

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
