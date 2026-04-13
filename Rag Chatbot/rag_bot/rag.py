from __future__ import annotations

from functools import lru_cache
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_ollama import ChatOllama

from rag_bot.index_store import load_faiss_index
from rag_bot.schemas import ChatResponse
from rag_bot.settings import Settings


SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about provided document context.\n"
    "Use only the given context. If the answer is not present, say you don't know.\n"
    "Give a detailed but clear answer in points.\n"
    "When possible, include inline source tags like [S1], [S2] matching the provided source blocks."
)


def _get_embeddings(settings: Settings):
    return _cached_embeddings(settings.embedding_model)


def _get_llm(settings: Settings) -> ChatOllama:
    return _cached_llm(
        settings.ollama_base_url,
        settings.ollama_model,
        settings.ollama_keep_alive,
        settings.ollama_num_ctx,
        settings.ollama_num_predict,
    )


@lru_cache(maxsize=4)
def _cached_embeddings(model_name: str) -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=model_name)


@lru_cache(maxsize=8)
def _cached_llm(
    base_url: str,
    model: str,
    keep_alive: str,
    num_ctx: int,
    num_predict: int,
) -> ChatOllama:
    # keep_alive keeps the model loaded in memory (faster subsequent responses)
    return ChatOllama(
        model=model,
        base_url=base_url,
        temperature=0,
        keep_alive=keep_alive,
        num_ctx=num_ctx,
        num_predict=num_predict,
    )


@lru_cache(maxsize=64)
def _cached_vectorstore(
    index_root: str,
    doc_id: str,
    embedding_model: str,
    allow_dangerous_deserialization: bool,
) -> FAISS:
    embeddings = _cached_embeddings(embedding_model)
    s = Settings(
        index_root=index_root,
        embedding_model=embedding_model,
        allow_dangerous_deserialization=allow_dangerous_deserialization,
    )
    return load_faiss_index(s, embeddings, doc_id=doc_id)


def chat_with_document(
    settings: Settings,
    doc_id: str,
    question: str,
    top_k: Optional[int] = None,
) -> ChatResponse:
    vectorstore: FAISS = _cached_vectorstore(
        settings.index_root,
        doc_id,
        settings.embedding_model,
        settings.allow_dangerous_deserialization,
    )

    k = top_k if top_k is not None else settings.top_k
    results = vectorstore.similarity_search(question, k=k)

    context_blocks: list[str] = []
    sources: list[dict] = []
    total_chars = 0
    for i, doc in enumerate(results, start=1):
        page = doc.metadata.get("page")
        chunk_index = doc.metadata.get("chunk_index")
        preview = doc.page_content[:500].replace("\n", " ").strip()
        chunk_text = doc.page_content[:900]
        if total_chars + len(chunk_text) > settings.max_context_chars:
            remaining = settings.max_context_chars - total_chars
            if remaining > 0:
                context_blocks.append(f"[S{i}] Page {page}, Chunk {chunk_index}\n{chunk_text[:remaining]}")
                total_chars += remaining
            break
        context_blocks.append(f"[S{i}] Page {page}, Chunk {chunk_index}\n{chunk_text}")
        total_chars += len(chunk_text)
        sources.append({"page": page, "chunk_index": chunk_index, "text_preview": preview, "source_id": f"S{i}"})

    context = "\n\n".join(context_blocks)

    llm = _get_llm(settings)
    # Use LangChain message style so it works across model providers.
    system = SystemMessage(content=SYSTEM_PROMPT)
    human = HumanMessage(
        content=(
            f"Document context:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:"
        )
    )
    response = llm.invoke([system, human])
    answer = getattr(response, "content", "") or str(response)

    return ChatResponse(
        doc_id=doc_id,
        answer=answer.strip(),
        sources=sources,
        model=settings.ollama_model,
    )


def stream_answer_with_document(
    settings: Settings,
    doc_id: str,
    question: str,
    top_k: Optional[int] = None,
):
    """
    Yields answer text chunks as they are generated, plus returns sources at end.
    """
    vectorstore: FAISS = _cached_vectorstore(
        settings.index_root,
        doc_id,
        settings.embedding_model,
        settings.allow_dangerous_deserialization,
    )

    k = top_k if top_k is not None else settings.top_k
    results = vectorstore.similarity_search(question, k=k)

    context_blocks: list[str] = []
    sources: list[dict] = []
    total_chars = 0
    for i, doc in enumerate(results, start=1):
        page = doc.metadata.get("page")
        chunk_index = doc.metadata.get("chunk_index")
        preview = doc.page_content[:500].replace("\n", " ").strip()
        chunk_text = doc.page_content[:900]
        if total_chars + len(chunk_text) > settings.max_context_chars:
            remaining = settings.max_context_chars - total_chars
            if remaining > 0:
                context_blocks.append(f"[S{i}] Page {page}, Chunk {chunk_index}\n{chunk_text[:remaining]}")
                total_chars += remaining
            break
        context_blocks.append(f"[S{i}] Page {page}, Chunk {chunk_index}\n{chunk_text}")
        total_chars += len(chunk_text)
        sources.append({"page": page, "chunk_index": chunk_index, "text_preview": preview, "source_id": f"S{i}"})

    context = "\n\n".join(context_blocks)
    llm = _get_llm(settings)
    system = SystemMessage(content=SYSTEM_PROMPT)
    human = HumanMessage(
        content=(
            f"Document context:\n{context}\n\n"
            f"Question:\n{question}\n\n"
            f"Answer:"
        )
    )

    # Stream tokens/chunks as soon as possible
    for chunk in llm.stream([system, human]):
        text = getattr(chunk, "content", None)
        if text:
            yield text

    # Caller can separately call chat_with_document if they need sources;
    # we return sources by attaching as attribute for convenience.
    stream_answer_with_document.last_sources = sources  # type: ignore[attr-defined]

