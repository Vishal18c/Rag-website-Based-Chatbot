import streamlit as st

import os
import subprocess
import urllib.error
import urllib.request
import time

from rag_bot.index_store import get_document_metadata, list_document_infos
from rag_bot.ingest import ingest_papers_dir, ingest_url
from rag_bot.rag import chat_with_document, stream_answer_with_document
from rag_bot.settings import get_settings


st.set_page_config(page_title="RAG PDF Chatbot", layout="wide")
st.title("RAG Chatbot (PDF + FAISS + Local Models)")


settings = get_settings()

def ollama_reachable(base_url: str, timeout_s: float = 2.0) -> tuple[bool, str]:
    try:
        req = urllib.request.Request(f"{base_url.rstrip('/')}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            _ = resp.read(256)
        return True, "reachable"
    except urllib.error.URLError as e:
        return False, f"not reachable: {e}"
    except Exception as e:
        return False, f"not reachable: {e}"


def ollama_has_model(model: str) -> tuple[bool, str]:
    try:
        out = subprocess.check_output(["ollama", "list"], text=True, stderr=subprocess.STDOUT, timeout=3)
        # Output includes a header; just check if model name appears.
        return (model in out), "ok"
    except FileNotFoundError:
        return False, "ollama command not found"
    except subprocess.TimeoutExpired:
        return False, "ollama list timed out"
    except Exception as e:
        return False, str(e)


if "papers_ingested" not in st.session_state:
    with st.spinner("Loading papers folder (auto-index)..."):
        indexed_count, skipped_count = ingest_papers_dir(settings)
        st.session_state["papers_ingested"] = True
        if indexed_count:
            st.toast(f"Indexed {indexed_count} paper(s) from papers/ folder.")

with st.sidebar:
    st.header("Add Website")
    with st.form("add_website_form"):
        new_url = st.text_input("Website URL", placeholder="https://example.com")
        submit_url = st.form_submit_button("Ingest Website")
        if submit_url and new_url:
            with st.spinner(f"Ingesting {new_url}..."):
                success, msg = ingest_url(settings, new_url)
                if success:
                    st.success(msg)
                    time.sleep(1.5)
                    st.rerun()
                else:
                    st.error(msg)
                    
    st.divider()

    st.header("Settings")
    st.caption("Uses free local embeddings + Ollama for chat.")
    st.text_input("Embedding model", value=settings.embedding_model, disabled=True)
    st.text_input("Ollama base URL", value=settings.ollama_base_url, disabled=True)
    st.text_input("Ollama model", value=settings.ollama_model, disabled=True)
    st.number_input(
        "Top K (lower = faster)",
        min_value=1,
        max_value=8,
        value=settings.top_k,
        step=1,
        key="top_k",
    )

    ok, msg = ollama_reachable(settings.ollama_base_url)
    has_model, model_msg = ollama_has_model(settings.ollama_model)
    st.divider()
    st.header("Ollama status")
    st.caption(f"Server: **{'OK' if ok else 'NOT OK'}** ({msg})")
    st.caption(f"Model: **{'FOUND' if has_model else 'NOT FOUND'}** ({settings.ollama_model})")
    if not ok:
        st.code("ollama serve", language="bash")
    if ok and not has_model:
        st.code(f"ollama pull {settings.ollama_model}", language="bash")

    st.header("Uploaded documents")
    docs = list_document_infos(settings)
    if not docs:
        st.caption("No documents found. Put PDFs into the papers/ folder.")
    else:
        urls = [d for d in docs if (d.get("source_path") or "").startswith(("http://", "https://"))]
        pdfs = [d for d in docs if d not in urls]
        
        # Sort URLs by newest first, PDFs alphabetically (serial-wise)
        urls.sort(key=lambda x: x.get("created_at", ""), reverse=True)
        pdfs.sort(key=lambda x: x.get("filename", "").lower())
        
        sorted_sidebar = urls + pdfs
        for d in sorted_sidebar[:20]:
            st.caption(f"- {d['filename']}  (doc_id: {d['doc_id']})")


st.subheader("Select Document")
docs_now = list_document_infos(settings)

try:
    papers_files = set(
        n
        for n in os.listdir(settings.papers_dir)
        if n.lower().endswith(".pdf")
    )
except OSError:
    papers_files = set()

# Keep exactly one indexed entry per filename or URL (latest one).
best_doc_by_src = {}
for d in docs_now:
    # URL docs don't have a local pdf file
    src = d.get("source_path") or ""
    fn = d.get("filename") or "unknown.pdf"
    
    is_url = src.startswith("http://") or src.startswith("https://")
    key = src if is_url else fn

    if not is_url and key not in papers_files:
        continue

    current = best_doc_by_src.get(key)
    if not current:
        best_doc_by_src[key] = d
        continue

    if str(d.get("created_at", "")) > str(current.get("created_at", "")):
        best_doc_by_src[key] = d

doc_options = []
for key, d in best_doc_by_src.items():
    doc_id = d["doc_id"]
    fn = d.get("filename") or key
    src = d.get("source_path") or ""
    is_url = src.startswith("http://") or src.startswith("https://")
    created_at = d.get("created_at", "")
    label = f"{fn} ({doc_id[:8]})"
    doc_options.append({
        "label": label, 
        "doc_id": doc_id, 
        "filename": fn, 
        "is_url": is_url,
        "created_at": created_at
    })

# Group and sort
url_options = [o for o in doc_options if o["is_url"]]
pdf_options = [o for o in doc_options if not o["is_url"]]

# Newest URL first, Serial PDF order
url_options.sort(key=lambda x: x["created_at"], reverse=True)
pdf_options.sort(key=lambda x: x["filename"].lower())

doc_options = url_options + pdf_options
label_to_docid = {o["label"]: o["doc_id"] for o in doc_options}

selected_label = st.selectbox(
    "Document",
    options=[""] + [o["label"] for o in doc_options],
    index=0,
    help="Select a PDF from the papers/ folder or an ingested URL.",
)

active_doc_id = label_to_docid.get(selected_label, "")
previous_doc_id = st.session_state.get("active_doc_id", "")
st.session_state["active_doc_id"] = active_doc_id

if active_doc_id and active_doc_id != previous_doc_id:
    st.session_state["messages"] = []

if active_doc_id:
    meta = get_document_metadata(settings, active_doc_id)
    if meta:
        st.caption(f"Selected: **{meta['filename']}**")

st.divider()
st.subheader("Chat")

if "messages" not in st.session_state:
    st.session_state["messages"] = []

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

prompt = st.chat_input("Ask a question about the selected document…", disabled=not active_doc_id)
if not active_doc_id:
    st.info("Select a document to chat. Put PDFs into the `papers/` folder, or add a website URL from the sidebar.")

if prompt and active_doc_id:
    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                if not ok:
                    raise RuntimeError(
                        f"Ollama server is not reachable at {settings.ollama_base_url}. Start it with: ollama serve"
                    )
                if not has_model:
                    raise RuntimeError(
                        f"Ollama model '{settings.ollama_model}' is not installed. Install it with: ollama pull {settings.ollama_model}"
                    )

                placeholder = st.empty()
                answer_text = ""
                for piece in stream_answer_with_document(
                    settings,
                    doc_id=active_doc_id,
                    question=prompt,
                    top_k=int(st.session_state["top_k"]),
                ):
                    answer_text += piece
                    placeholder.markdown(answer_text)

                resp = None
                sources = getattr(stream_answer_with_document, "last_sources", [])
                if sources:
                    with st.expander("Extracted from (sources)", expanded=True):
                        for s in sources:
                            sid = s.get("source_id", "")
                            st.write(f"[{sid}] Page: {s.get('page')} | Chunk: {s.get('chunk_index')}")
                            st.write(s.get("text_preview", ""))
            except Exception as e:
                st.error(str(e))
                resp = None

    if "answer_text" in locals() and answer_text.strip():
        st.session_state["messages"].append({"role": "assistant", "content": answer_text.strip()})
    elif resp is not None:
        st.session_state["messages"].append({"role": "assistant", "content": resp.answer})

