from __future__ import annotations

import json

import chromadb
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text

from agent import route_and_answer
from ingest import CHROMA_DIR, COLLECTION_NAME, DB_PATH, ensure_ingested

app = FastAPI(title="EMB Global Dual-Mode RAG Chatbot", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)


class ChatHistoryItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[ChatHistoryItem] = Field(default_factory=list)


@app.on_event("startup")
def startup() -> None:
    ensure_ingested()


def _docs_indexed() -> int:
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return int(collection.count())


def _orders_count() -> int:
    if not DB_PATH.exists():
        return 0
    engine = create_engine(f"sqlite:///{DB_PATH}", future=True)
    try:
        with engine.connect() as connection:
            return int(connection.execute(text("SELECT COUNT(*) FROM orders")).scalar_one())
    except Exception:
        return 0


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "docs_indexed": _docs_indexed(), "orders_count": _orders_count()}


@app.post("/chat")
async def chat(request: ChatRequest) -> StreamingResponse:
    async def event_stream():
        history = [item.model_dump() for item in request.history]
        async for event in route_and_answer(request.question, history):
            yield f"data: {json.dumps(event)}\n\n"
        yield f"data: {json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
