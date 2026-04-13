from __future__ import annotations

import os
from datetime import datetime, timezone

from rag_bot.index_store import (
    StoredDoc,
    build_faiss_index,
    doc_id_from_hash,
    find_doc_by_file_hash,
    prune_indexes_to_papers,
    sha256_bytes,
    save_new_document_metadata,
)
from rag_bot.pdf_utils import extract_text_from_pdf, split_into_documents
from rag_bot.rag import _get_embeddings
from rag_bot.settings import Settings
from rag_bot.web_utils import extract_text_from_url, split_website_into_documents


def ingest_papers_dir(settings: Settings) -> tuple[int, int]:
    """
    Ingest all PDFs in settings.papers_dir.
    Returns (indexed_count, skipped_count).
    """
    os.makedirs(settings.papers_dir, exist_ok=True)

    # Remove stale metadata/indexes first to keep only current papers.
    prune_indexes_to_papers(settings)

    indexed = 0
    skipped = 0

    # Create embeddings once (much faster than re-creating for each PDF).
    embeddings = _get_embeddings(settings)

    for name in sorted(os.listdir(settings.papers_dir)):
        if not name.lower().endswith(".pdf"):
            continue

        path = os.path.join(settings.papers_dir, name)
        try:
            with open(path, "rb") as f:
                pdf_bytes = f.read()
        except OSError:
            continue

        file_hash = sha256_bytes(pdf_bytes)
        if find_doc_by_file_hash(settings, file_hash):
            skipped += 1
            continue

        pages = extract_text_from_pdf(pdf_bytes)
        split_res = split_into_documents(pages, settings)
        if not split_res.documents:
            # Skip PDFs with no extractable text
            skipped += 1
            continue

        doc_id = doc_id_from_hash(file_hash)
        index_path = build_faiss_index(settings, embeddings, split_res.documents, doc_id)

        stored = StoredDoc(
            doc_id=doc_id,
            filename=name,
            created_at=datetime.now(timezone.utc),
            index_path=index_path,
            file_hash=file_hash,
            source_path=path,
        )
        save_new_document_metadata(settings, stored)
        indexed += 1

    return indexed, skipped


def ingest_url(settings: Settings, url: str) -> tuple[bool, str]:
    """
    Ingests a website URL:
     - Fetches and parses HTML
     - Splits into chunks
     - Stores in a local FAISS index
    Returns (success_boolean, status_message)
    """
    embeddings = _get_embeddings(settings)

    try:
        pages = extract_text_from_url(url)
    except Exception as e:
        return False, f"Failed to fetch {url}: {e}"

    documents = split_website_into_documents(pages, settings.chunk_size, settings.chunk_overlap)
    if not documents:
        return False, f"No readable text extracted from {url}"

    # Stable ID from hash
    file_hash = sha256_bytes(url.encode('utf-8'))
    doc_id = doc_id_from_hash(file_hash)

    index_path = build_faiss_index(settings, embeddings, documents, doc_id)

    stored = StoredDoc(
        doc_id=doc_id,
        filename=url, # Website URL handles as filename
        created_at=datetime.now(timezone.utc),
        index_path=index_path,
        file_hash=file_hash,
        source_path=url,
    )
    save_new_document_metadata(settings, stored)

    return True, f"Indexed {len(documents)} chunks from {url}"
