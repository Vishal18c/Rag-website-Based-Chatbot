from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    created_at: datetime


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    created_at: datetime
    index_path: str


class ChatRequest(BaseModel):
    doc_id: str = Field(..., description="The document id to chat against")
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(None, description="Override retrieval top-k")


class SourceChunk(BaseModel):
    page: int | None = None
    chunk_index: int | None = None
    text_preview: str


class ChatResponse(BaseModel):
    doc_id: str
    answer: str
    sources: list[SourceChunk] = []
    model: str

