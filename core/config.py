"""
AetherMind-Sovereign :: Configuration Module
Centralised, environment-aware settings using pydantic-settings.
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """
    All runtime configuration is drawn from environment variables first,
    then from a .env file, and finally from the defaults defined here.
    """

    # ── LLM / Inference ──────────────────────────────────────────────────────
    MODEL_PATH: str = Field(
        default=str(BASE_DIR / "models" / "bitnet_b1_58-3b.gguf"),
        description="Path to the local GGUF model file. "
                    "Override via MODEL_PATH env-var or .env."
    )
    N_CTX: int = Field(default=8192, description="LLM context window size.")
    N_THREADS: int = Field(default=4, description="CPU threads for llama.cpp.")
    N_GPU_LAYERS: int = Field(
        default=-1,
        description="Number of layers to offload to GPU. -1 = auto (all)."
    )
    MAX_TOKENS_PER_STEP: int = Field(
        default=512,
        description="Max new tokens the LLM may emit in a single step."
    )
    TEMPERATURE: float = Field(default=0.3, ge=0.0, le=2.0)
    TOP_P: float = Field(default=0.9, ge=0.0, le=1.0)

    # ── Vector / Memory ───────────────────────────────────────────────────────
    CHROMA_DB_DIR: str = Field(
        default=str(BASE_DIR / "chroma_db"),
        description="Persistent ChromaDB directory."
    )
    EMBEDDING_MODEL: str = Field(
        default="all-MiniLM-L6-v2",
        description="SentenceTransformer model for dense embeddings."
    )
    COLLECTION_NAME: str = Field(default="ams_knowledge")
    TOP_K_RESULTS: int = Field(default=5, ge=1, le=20)

    # ── Agent / Reasoning ─────────────────────────────────────────────────────
    MAX_RECURSION_DEPTH: int = Field(
        default=8,
        description="Hard cap on recursive reasoning steps."
    )
    ENABLE_GRAPH_REASONING: bool = Field(
        default=True,
        description="Maintain a NetworkX reasoning graph across steps."
    )
    ENABLE_SELF_REFLECTION: bool = Field(
        default=True,
        description="Activate self-reflection / meta-critique pass after synthesis."
    )

    # ── Verification ──────────────────────────────────────────────────────────
    CLAIM_VERIFY_THRESHOLD: float = Field(
        default=0.30,
        ge=0.0,
        le=1.0,
        description="Minimum lexical overlap score to accept a claim as verified."
    )
    ENABLE_SEMANTIC_VERIFY: bool = Field(
        default=True,
        description="Use embedding cosine-similarity for deeper claim verification."
    )
    SEMANTIC_VERIFY_THRESHOLD: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description="Cosine-similarity threshold for semantic verification."
    )

    # ── Telemetry / Logging ───────────────────────────────────────────────────
    LOG_LEVEL: str = Field(default="INFO")
    LOG_DIR: str = Field(default=str(BASE_DIR / "run_logs"))
    ENABLE_PROMETHEUS: bool = Field(
        default=False,
        description="Expose Prometheus metrics endpoint (requires prometheus-client)."
    )

    # ── Streamlit ─────────────────────────────────────────────────────────────
    STREAMLIT_PORT: int = Field(default=8503)

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


# Singleton instance — import this everywhere
settings = Settings()
