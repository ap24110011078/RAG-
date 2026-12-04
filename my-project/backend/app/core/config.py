from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "RAG Document Intelligence"
    app_version: str = "0.1.0"
    debug: bool = False
    environment: str = Field(default="development", alias="ENVIRONMENT")

    # API
    api_prefix: str = "/api"
    cors_origins: list[str] = Field(default=["http://localhost:5173", "http://localhost:3000"])

    # Database
    database_url: str = Field(
        default="postgresql+asyncpg://rag:rag@localhost:5432/rag_db",
        alias="DATABASE_URL",
    )

    # Redis / Celery
    redis_url: str = Field(default="redis://localhost:6379/0", alias="REDIS_URL")
    celery_broker_url: str = Field(default="redis://localhost:6379/0", alias="CELERY_BROKER_URL")
    celery_result_backend: str = Field(
        default="redis://localhost:6379/1",
        alias="CELERY_RESULT_BACKEND",
    )

    # JWT / Security
    jwt_secret_key: str = Field(default="change-me-in-production", alias="JWT_SECRET_KEY")
    jwt_algorithm: str = "HS256"
    jwt_access_token_expire_minutes: int = 30

    # Storage
    storage_path: str = Field(default="./storage", alias="STORAGE_PATH")

    # LLM / Embeddings
    llm_provider: str = Field(default="gemini", alias="LLM_PROVIDER")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.0-flash", alias="GEMINI_MODEL")
    gemini_api_base_url: str = Field(
        default="https://generativelanguage.googleapis.com/v1beta",
        alias="GEMINI_API_BASE_URL",
    )
    gemini_temperature: float = Field(default=0.2, ge=0.0, le=2.0, alias="GEMINI_TEMPERATURE")
    gemini_max_output_tokens: int = Field(
        default=1024,
        ge=1,
        alias="GEMINI_MAX_OUTPUT_TOKENS",
    )
    gemini_timeout_seconds: float = Field(default=30.0, gt=0.0, alias="GEMINI_TIMEOUT_SECONDS")
    embedding_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBEDDING_MODEL")

    # Chat / retrieval pipeline
    chat_top_k: int = Field(default=5, ge=1, le=50, alias="CHAT_TOP_K")
    chat_max_citations: int = Field(default=8, ge=1, le=50, alias="CHAT_MAX_CITATIONS")
    chat_max_evidence_chars: int = Field(
        default=12_000,
        ge=500,
        alias="CHAT_MAX_EVIDENCE_CHARS",
    )
    conversation_history_limit: int = Field(
        default=20,
        ge=1,
        le=200,
        alias="CONVERSATION_HISTORY_LIMIT",
    )

    # Logging
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    log_format: str = Field(default="json", alias="LOG_FORMAT")


def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()


settings = get_settings()
