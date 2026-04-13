from __future__ import annotations

import json
import os
import shutil
import threading
import uuid
import hashlib
from dataclasses import dataclass
from datetime import datetime, timezone

from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy

from rag_bot.settings import Settings


_lock = threading.Lock()


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _docs_meta_path(settings: Settings) -> str:
    return os.path.join(settings.index_root, "docs.json")


def _ensure_index_root(settings: Settings) -> None:
    os.makedirs(settings.index_root, exist_ok=True)


def list_document_infos(settings: Settings) -> list[dict]:
    _ensure_index_root(settings)
    meta_path = _docs_meta_path(settings)
    if not os.path.exists(meta_path):
        return []
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_document_infos(settings: Settings, infos: list[dict]) -> None:
    _ensure_index_root(settings)
    meta_path = _docs_meta_path(settings)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(infos, f, ensure_ascii=False, indent=2)


def create_doc_id() -> str:
    # Shorter than UUID4 string for cleaner API usage.
    return uuid.uuid4().hex


def index_dir_for_doc(settings: Settings, doc_id: str) -> str:
    return os.path.join(settings.index_root, "faiss", doc_id)


@dataclass(frozen=True)
class StoredDoc:
    doc_id: str
    filename: str
    created_at: datetime
    index_path: str
    file_hash: str | None = None
    source_path: str | None = None


def save_new_document_metadata(settings: Settings, stored: StoredDoc) -> None:
    with _lock:
        infos = list_document_infos(settings)
        infos = [i for i in infos if i.get("doc_id") != stored.doc_id]
        infos.append(
            {
                "doc_id": stored.doc_id,
                "filename": stored.filename,
                "created_at": stored.created_at.isoformat(),
                "index_path": stored.index_path,
                "file_hash": stored.file_hash,
                "source_path": stored.source_path,
            }
        )
        _write_document_infos(settings, infos)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def doc_id_from_hash(file_hash: str) -> str:
    # Stable doc id derived from content hash.
    return file_hash[:16]


def find_doc_by_file_hash(settings: Settings, file_hash: str) -> dict | None:
    infos = list_document_infos(settings)
    for info in infos:
        if info.get("file_hash") == file_hash:
            return info
    return None


def prune_indexes_to_papers(settings: Settings) -> tuple[int, int]:
    """
    Keep only metadata/index entries that correspond to current PDFs in papers_dir.
    Also removes unreferenced FAISS directories.
    Returns (kept_count, removed_count).
    """
    with _lock:
        infos = list_document_infos(settings)
        papers_dir_abs = os.path.abspath(settings.papers_dir)

        valid_infos: list[dict] = []
        removed_count = 0

        for info in infos:
            src = info.get("source_path") or ""
            fn = info.get("filename") or ""

            # Prefer source_path check when available.
            src_abs = os.path.abspath(src) if src else ""
            from_papers = bool(src_abs) and src_abs.startswith(papers_dir_abs + os.sep)
            source_exists = bool(src_abs) and os.path.exists(src_abs)

            # Backward compatibility for older entries with no source_path.
            fallback_file = os.path.join(settings.papers_dir, fn) if fn else ""
            fallback_exists = bool(fallback_file) and os.path.exists(fallback_file)

            is_url = src.startswith("http://") or src.startswith("https://")

            if (from_papers and source_exists) or fallback_exists or is_url:
                valid_infos.append(info)
            else:
                removed_count += 1

        _write_document_infos(settings, valid_infos)

        # Remove FAISS directories not referenced anymore.
        active_doc_ids = {i.get("doc_id") for i in valid_infos if i.get("doc_id")}
        faiss_root = os.path.join(settings.index_root, "faiss")
        if os.path.isdir(faiss_root):
            for name in os.listdir(faiss_root):
                dir_path = os.path.join(faiss_root, name)
                if not os.path.isdir(dir_path):
                    continue
                if name not in active_doc_ids:
                    shutil.rmtree(dir_path, ignore_errors=True)

        return len(valid_infos), removed_count


def get_document_metadata(settings: Settings, doc_id: str) -> dict | None:
    infos = list_document_infos(settings)
    for info in infos:
        if info.get("doc_id") == doc_id:
            return info
    return None


def build_faiss_index(
    settings: Settings,
    embeddings,
    documents,
    doc_id: str,
) -> str:
    """
    Build a FAISS vector store and persist it to disk.
    Returns index_path.
    """
    index_path = index_dir_for_doc(settings, doc_id)
    os.makedirs(index_path, exist_ok=True)

    texts = [d.page_content for d in documents]
    metadatas = [d.metadata for d in documents]

    vectorstore = FAISS.from_texts(
        texts=texts, 
        embedding=embeddings, 
        metadatas=metadatas,
        distance_strategy=DistanceStrategy.COSINE
    )
    vectorstore.save_local(index_path)
    return index_path


def load_faiss_index(settings: Settings, embeddings, doc_id: str) -> FAISS:
    info = get_document_metadata(settings, doc_id)
    if not info:
        raise FileNotFoundError(f"Document not found: {doc_id}")

    index_path = info["index_path"]
    # Some LangChain/FAISS load paths use pickle under the hood.
    return FAISS.load_local(
        index_path,
        embeddings,
        allow_dangerous_deserialization=settings.allow_dangerous_deserialization,
        distance_strategy=DistanceStrategy.COSINE
    )

