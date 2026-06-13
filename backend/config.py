"""
backend/config.py — Application Configuration
Loads all settings from environment variables with sane defaults.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── App ──────────────────────────────────────────────────
    app_env: str = "development"
    secret_key: str = "dev-secret-change-in-production"
    log_level: str = "INFO"
    cors_origins: str = "http://localhost:3000,http://localhost:8080"

    # ── OpenAI ───────────────────────────────────────────────
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-large"

    # ── Anthropic ────────────────────────────────────────────
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-3-5-sonnet-20241022"

    # ── Google Gemini ────────────────────────────────────────
    google_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    # ── Ollama (local) ───────────────────────────────────────
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1:8b"

    # ── Vector DB ────────────────────────────────────────────
    pinecone_api_key: str = ""
    pinecone_index_name: str = "rag-enterprise"
    pinecone_environment: str = "us-east-1"
    weaviate_url: str = "http://localhost:8080"
    weaviate_api_key: str = ""
    use_local_faiss: bool = True
    faiss_index_path: str = "./data/faiss_index"

    # ── Reranking ────────────────────────────────────────────
    cohere_api_key: str = ""
    cohere_rerank_model: str = "rerank-english-v3.0"
    use_flashrank: bool = True

    # ── Observability ────────────────────────────────────────
    langsmith_api_key: str = ""
    langsmith_project: str = "rag-enterprise"
    langchain_tracing_v2: bool = False

    # ── Retrieval ────────────────────────────────────────────
    retrieval_top_k: int = 75
    rerank_top_n: int = 5
    rerank_threshold: float = 0.7
    max_tokens_context: int = 8000
    chunk_size: int = 768
    chunk_overlap: float = 0.2

    # ── Circuit Breaker ──────────────────────────────────────
    cb_failure_threshold: int = 3
    cb_recovery_timeout: int = 300

    # ── Paths ────────────────────────────────────────────────
    upload_dir: str = "./data/uploads"
    audit_db_path: str = "./data/audit.db"
    reports_dir: str = "./data/reports"
    faiss_index_path: str = "./data/faiss_index"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",")]

    def ensure_dirs(self) -> None:
        """Create required data directories on startup."""
        for d in [self.upload_dir, self.reports_dir, Path(self.audit_db_path).parent,
                  self.faiss_index_path]:
            Path(d).mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
