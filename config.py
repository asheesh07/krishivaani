from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv
load_dotenv(override=False)


def _require(key: str) -> str:
    value = os.environ.get(key)
    if not value:
        raise EnvironmentError(
            f"Required environment variable '{key}' is not set. "
            f"Add it to your .env file or export it before starting the server."
        )
    return value


def _optional(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


def _get_device() -> str:
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


@dataclass(frozen=True)
class KrishiVaaniConfig:

    # ── Device ───────────────────────────────────────────────────────────────
    device: str

    # ── LLM ──────────────────────────────────────────────────────────────────
    hf_token: str
    hf_model_id: str
    llm_max_new_tokens: int
    llm_temperature: float
    llm_timeout_seconds: int
    llm_max_retries: int
    llm_retry_delay: float
    llm_history_window: int

    # ── ASR ──────────────────────────────────────────────────────────────────
    asr_model_id: str                
    asr_language: str                
    asr_timeout_seconds: int
    asr_max_audio_mb: float         
    asr_confidence_threshold: float  
    dhruva_api_key: str              
    dhruva_asr_url: str
    dhruva_tts_url: str

    # ── TTS ──────────────────────────────────────────────────────────────────
    bhashini_api_key: str           
    tts_sample_rate: int
    tts_timeout_seconds: int
    tts_max_chars_per_chunk: int
    audio_output_dir: str

    # ── Memory ───────────────────────────────────────────────────────────────
    db_path: str
    memory_history_window: int
    memory_max_stored_turns: int

    # ── ICAR ─────────────────────────────────────────────────────────────────
    icar_lookup_path: str

    # ── MCP Tools ────────────────────────────────────────────────────────────
    openweather_api_key: str
    agmarknet_api_key: str
    mcp_timeout_seconds: int
    mcp_enabled: bool

    # ── FastAPI ───────────────────────────────────────────────────────────────
    api_host: str
    api_port: int
    api_workers: int
    log_level: str
    cors_origins: list[str]

    # ── Pipeline ─────────────────────────────────────────────────────────────
    pipeline_timeout_seconds: int


def load_config() -> KrishiVaaniConfig:
    cors_raw = _optional("CORS_ORIGINS", "http://localhost:3000")
    cors_origins = [o.strip() for o in cors_raw.split(",") if o.strip()]

    return KrishiVaaniConfig(
        # Device
        device                   = _get_device(),
        # LLM
        hf_token             = _optional("HF_TOKEN", ""),
        hf_model_id          = _optional("HF_MODEL_ID", "your-username/krishivaani-gemma2-2b"),
        llm_max_new_tokens   = int(_optional("LLM_MAX_NEW_TOKENS", "256")),
        llm_temperature      = float(_optional("LLM_TEMPERATURE", "0.7")),
        llm_timeout_seconds  = int(_optional("LLM_TIMEOUT_SECONDS", "30")),
        llm_max_retries      = int(_optional("LLM_MAX_RETRIES", "3")),
        llm_retry_delay      = float(_optional("LLM_RETRY_DELAY", "2.0")),
        llm_history_window   = int(_optional("LLM_HISTORY_WINDOW", "6")),

        # ASR
        asr_model_id             = _optional("ASR_MODEL_ID", "openai/whisper-large-v3-turbo"),
        asr_language             = _optional("ASR_LANGUAGE", "te"),
        asr_timeout_seconds      = int(_optional("ASR_TIMEOUT_SECONDS", "20")),
        asr_max_audio_mb         = float(_optional("ASR_MAX_AUDIO_MB", "10.0")),
        asr_confidence_threshold = float(_optional("ASR_CONFIDENCE_THRESHOLD", "0.6")),
        dhruva_api_key           = _optional("DHRUVA_API_KEY"),
        dhruva_asr_url           = _optional(
            "DHRUVA_ASR_URL",
            "https://dhruva-api.bhashini.gov.in/services/inference/pipeline",
        ),
        dhruva_tts_url           = _optional(
            "DHRUVA_TTS_URL",
            "https://dhruva-api.bhashini.gov.in/services/inference/pipeline",
        ),

        # TTS
        bhashini_api_key         = _optional("BHASHINI_API_KEY"),
        tts_sample_rate          = int(_optional("TTS_SAMPLE_RATE", "8000")),
        tts_timeout_seconds      = int(_optional("TTS_TIMEOUT_SECONDS", "15")),
        tts_max_chars_per_chunk  = int(_optional("TTS_MAX_CHARS_PER_CHUNK", "500")),
        audio_output_dir         = _optional("AUDIO_OUTPUT_DIR", "db/audio"),

        # Memory
        db_path                  = _optional("KRISHIVAANI_DB_PATH", "db/sessions.db"),
        memory_history_window    = int(_optional("MEMORY_HISTORY_WINDOW", "6")),
        memory_max_stored_turns  = int(_optional("MEMORY_MAX_STORED_TURNS", "50")),

        # ICAR
        icar_lookup_path         = _optional("ICAR_LOOKUP_PATH", "data/icar_lookup.json"),

        # MCP Tools
        openweather_api_key      = _optional("OPENWEATHER_API_KEY"),
        agmarknet_api_key        = _optional("AGMARKNET_API_KEY"),
        mcp_timeout_seconds      = int(_optional("MCP_TIMEOUT_SECONDS", "5")),
        mcp_enabled              = _optional("MCP_ENABLED", "true").lower() == "true",

        # FastAPI
        api_host                 = _optional("API_HOST", "0.0.0.0"),
        api_port                 = int(_optional("API_PORT", "8000")),
        api_workers              = int(_optional("API_WORKERS", "1")),
        log_level                = _optional("LOG_LEVEL", "info"),
        cors_origins             = cors_origins,

        # Pipeline
        pipeline_timeout_seconds = int(_optional("PIPELINE_TIMEOUT_SECONDS", "30")),
    )


config = load_config()