"""Settings, read from the environment (prefix RAG_) or a .env file.

Bad values fail here, at start-up, and not in the middle of a request.
"""
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="RAG_", extra="ignore")

    # Ollama
    ollama_url: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    embed_model: str = "bge-m3"
    llm_timeout_s: float = Field(120, gt=0)
    embed_timeout_s: float = Field(30, gt=0)

    # Knowledge base
    chroma_path: Path = Path("./data/chroma")
    collection: str = Field("knowledge_base", min_length=3)  # ChromaDB needs at least 3 characters
    # Cosine similarity a chunk needs before it counts as an answer.
    # Set for bge-m3 from the tuning set (python -m bench.run threshold); the gap it sits in is
    # narrow, see the README. Re-measure for any other embedding model.
    kb_threshold: float = Field(0.55, ge=0.0, le=1.0)
    kb_top_k: int = Field(4, ge=1, le=20)
    chunk_chars: int = Field(900, ge=200)
    chunk_overlap: int = Field(120, ge=0)

    # Web search
    searxng_url: str | None = None  # e.g. http://localhost:8080 ; used first when set
    search_max_results: int = Field(5, ge=1, le=20)
    search_timeout_s: float = Field(12, gt=0)
    search_retries: int = Field(2, ge=0, le=5)
    breaker_failures: int = Field(5, ge=1)
    breaker_reset_s: float = Field(60, gt=0)

    # API
    rate_limit_per_minute: int = Field(30, ge=1)
    max_upload_mb: int = Field(20, ge=1)
    persona_path: Path = Path("./persona.yaml")
    log_level: str = "INFO"
