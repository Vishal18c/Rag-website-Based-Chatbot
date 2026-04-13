from __future__ import annotations

from dataclasses import dataclass

import fitz  # PyMuPDF

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_bot.settings import Settings


@dataclass(frozen=True)
class SplitResult:
    documents: list[Document]


def extract_text_from_pdf(pdf_bytes: bytes) -> list[tuple[int, str]]:
    """
    Returns a list of (page_index, page_text).
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: list[tuple[int, str]] = []
    for i in range(len(doc)):
        page = doc.load_page(i)
        text = page.get_text("text") or ""
        # Normalize whitespace a bit to improve chunking quality.
        text = " ".join(text.split())
        pages.append((i, text))
    return pages


def split_into_documents(pages: list[tuple[int, str]], settings: Settings) -> SplitResult:
    """
    Convert pages into chunked LangChain Documents with metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "(?<=\. )", "\n", " ", ""]
    )

    documents: list[Document] = []
    chunk_counter = 0

    # Split per page so we can preserve page-level metadata.
    for page_index, page_text in pages:
        if not page_text.strip():
            continue

        chunks = splitter.split_text(page_text)
        for chunk in chunks:
            documents.append(
                Document(
                    page_content=chunk,
                    metadata={"page": page_index, "chunk_index": chunk_counter},
                )
            )
            chunk_counter += 1

    return SplitResult(documents=documents)

