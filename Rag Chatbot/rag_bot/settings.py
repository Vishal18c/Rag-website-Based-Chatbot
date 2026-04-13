from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
        case_sensitive=False,
    )

    # Free/local embedding model (downloaded from HF once, then cached)
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Free/local LLM via Ollama
    ollama_base_url: str = "http://localhost:11434"
    # Smaller model => faster responses. You can change it in .env.
    ollama_model: str = "qwen2.5:1.5b"
    ollama_keep_alive: str = "10m"
    ollama_num_ctx: int = 2048
    ollama_num_predict: int = 256

    index_root: str = "./indexes"
    papers_dir: str = "./papers"

    chunk_size: int = 1000
    chunk_overlap: int = 200

    # Retrieval settings
    top_k: int = 2
    max_context_chars: int = 1500

    # If True, allow untrusted pickle-like deserialization when loading FAISS.
    # This is required by some FAISS wrappers; only enable if indexes are trusted.
    allow_dangerous_deserialization: bool = True


def get_settings() -> Settings:
    # Keep as a function so tests/callers can override easily.
    return Settings()

