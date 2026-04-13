# RAG Chatbot (FastAPI + PDF -> FAISS)

This project exposes a small FastAPI API that:
1. Uploads a PDF (`/upload`)
2. Extracts and splits text
3. Creates embeddings using a free local Sentence-Transformers model
4. Stores the vectors in FAISS (persisted on disk)
5. Lets you chat against a selected uploaded document (`/chat` by `doc_id`)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

This app does not use OpenAI paid APIs.

You need:
- A running Ollama server for the chat model (default `OLLAMA_MODEL=llama3:8b`)
- First-time download/caching of the embedding model from HuggingFace (default `EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2`)

## Run

### Streamlit (recommended)

Start Ollama first:

```bash
ollama serve
```

In another terminal:

```bash
streamlit run streamlit_app.py
```

Then open the URL Streamlit prints (usually `http://localhost:8501`).

Put your PDFs (papers) here before starting Streamlit:
- `papers/`

### FastAPI (optional)

```bash
uvicorn main:app --reload --port 8000
```

API:
- `GET /health`
- `GET /documents`
- `POST /upload` (multipart form with `file`)
- `POST /chat` (JSON: `doc_id`, `question`, optional `top_k`)

## Example `curl`

Upload:
```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@/path/to/file.pdf"
```

List:
```bash
curl "http://localhost:8000/documents"
```

Chat:
```bash
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "doc_id": "PUT_DOC_ID_HERE",
    "question": "What is this document about?"
  }'
```

