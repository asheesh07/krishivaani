from __future__ import annotations

import asyncio
import logging
import os
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.graph import run_pipeline
from agent.memory_node import clear_session, get_session_summary
from agent.state import AgentState, QueryType, build_initial_state, get_final_response

import io
from config import config

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, config.log_level.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Lifespan — startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    os.makedirs(config.audio_output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config.db_path) or ".", exist_ok=True)
    os.makedirs("data", exist_ok=True)
    os.makedirs("web", exist_ok=True)
    logger.info("KrishiVaani starting up | model=%s", config.hf_model_id)
    yield
    # Shutdown
    logger.info("KrishiVaani shutting down")


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="KrishiVaani",
    description="Telugu agricultural voice agent for farmers",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

if os.path.isdir("web"):
    app.mount("/static", StaticFiles(directory="web"), name="static")


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------

class ChatRequest(BaseModel):
    user_input: str = Field(..., min_length=1, max_length=2000)
    session_id: Optional[str] = Field(
        default=None,
        description="Pass an existing session ID to continue a conversation. "
                    "Omit to start a new session.",
    )

    @field_validator("user_input")
    @classmethod
    def strip_input(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("user_input cannot be empty or whitespace.")
        return stripped


class TextChatResponse(BaseModel):
    session_id: str
    query_type: str
    response: str
    car_warning: Optional[str]
    errors: list[str]


class SessionHistoryResponse(BaseModel):
    session_id: str
    turns: list[dict]


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_id: str
    version: str


class ReadinessResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    checks: dict[str, bool]
    warnings: list[str]


# ---------------------------------------------------------------------------
# POST /chat — text in, WAV audio out
# ---------------------------------------------------------------------------

@app.post(
    "/chat",
    summary="Send a Telugu query, receive a spoken WAV response",
    response_class=FileResponse,
)
async def chat(request: ChatRequest) -> FileResponse:
    """
    Main pipeline endpoint.

    - Accepts Telugu text (from ASR or directly)
    - Runs the full LangGraph pipeline
    - Returns a WAV audio file of the Telugu advisory response
    - Streams 8kHz WAV — optimised for 2G / basic Android
    """
    state = _build_state(request)
    final_state = await _invoke_pipeline(state)

    audio_ref = final_state.get("audio_ref")

    if not audio_ref or not audio_ref.exists():
        tts_error = final_state.get("tts_error")
        logger.error(
            "[main] TTS failed for session=%s error=%s",
            state["session_id"], tts_error
        )
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Audio synthesis failed",
                "tts_error": str(tts_error) if tts_error else "Unknown TTS error",
                "text_response": get_final_response(final_state),
            }
        )

    logger.info(
        "[main] streaming audio session=%s size=%d bytes",
        state["session_id"], audio_ref.size_bytes()
    )

    return FileResponse(
        path=audio_ref.path,
        media_type="audio/wav",
        filename=f"krishivaani_{state['session_id'][:8]}.wav",
        background=_cleanup_audio_task(audio_ref),
    )


# ---------------------------------------------------------------------------
# POST /chat/text — text in, text out (debug / testing without TTS)
# ---------------------------------------------------------------------------

@app.post(
    "/chat/text",
    response_model=TextChatResponse,
    summary="Send a Telugu query, receive a text response (no audio)",
)
async def chat_text(request: ChatRequest) -> TextChatResponse:
    """
    Debug endpoint — runs the full pipeline except TTS.
    Use this to test LLM output and ICAR verification without needing audio.
    """
    state = _build_state(request, skip_tts=True)
    final_state = await _invoke_pipeline(state)

    return TextChatResponse(
        session_id = state["session_id"],
        query_type = _query_type_value(final_state.get("query_type", QueryType.GENERAL)),
        response   = get_final_response(final_state),
        car_warning= final_state.get("car_warning"),
        errors     = [str(e) for e in final_state.get("errors", [])],
    )


# ---------------------------------------------------------------------------
# POST /chat/voice — WAV audio in, WAV audio out (full voice loop)
# ---------------------------------------------------------------------------

@app.post(
    "/chat/voice",
    summary="Upload a WAV file, receive a spoken Telugu advisory response",
    response_class=FileResponse,
)
async def chat_voice(
    file: UploadFile = File(..., description="WAV audio file of farmer's spoken query"),
    session_id: Optional[str] = None,
) -> FileResponse:
    """
    Voice-in / voice-out pipeline.

    1. Accepts a WAV file upload from the farmer's device.
    2. Runs Whisper ASR (confidence-gated — low confidence returns Telugu clarification prompt).
    3. Routes through the full 8-node LangGraph pipeline.
    4. Returns 8kHz WAV response optimised for 2G / basic Android.
    """
    max_bytes = int(config.asr_max_audio_mb * 1024 * 1024)
    raw = await file.read()
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file too large. Maximum {config.asr_max_audio_mb} MB.",
        )

    # Decode, optionally resample, then re-encode as 16-bit PCM WAV for ASR
    try:
        import wave as _wave
        import soundfile as sf
        import numpy as np
        audio_array, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if audio_array.ndim > 1:
            audio_array = audio_array.mean(axis=1)  # downmix stereo to mono
        if sr != 16000:
            import librosa
            audio_array = librosa.resample(audio_array, orig_sr=sr, target_sr=16000)
        pcm_int16 = np.clip(audio_array * 32767, -32768, 32767).astype("int16")
        wav_buf = io.BytesIO()
        with _wave.open(wav_buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(pcm_int16.tobytes())
        audio_bytes = wav_buf.getvalue()
    except Exception as exc:
        logger.error("[main] audio decode failed: %s", exc)
        raise HTTPException(status_code=422, detail=f"Could not decode audio file: {exc}")

    state = build_initial_state(
        user_input="",  # ASR node will populate this
        session_id=session_id,
        audio_input=audio_bytes,
        sampling_rate=16000,
    )

    final_state = await _invoke_pipeline(state)

    audio_ref = final_state.get("audio_ref")
    if not audio_ref or not audio_ref.exists():
        tts_error = final_state.get("tts_error")
        raise HTTPException(
            status_code=500,
            detail={
                "error": "Audio synthesis failed",
                "tts_error": str(tts_error) if tts_error else "Unknown TTS error",
                "text_response": get_final_response(final_state),
            },
        )

    asr_conf = final_state.get("asr_confidence")
    logger.info(
        "[main] voice response session=%s size=%d bytes asr_conf=%s",
        state["session_id"],
        audio_ref.size_bytes(),
        f"{asr_conf:.2f}" if asr_conf is not None else "n/a",
    )

    return FileResponse(
        path=audio_ref.path,
        media_type="audio/wav",
        filename=f"krishivaani_{state['session_id'][:8]}.wav",
        background=_cleanup_audio_task(audio_ref),
    )


# ---------------------------------------------------------------------------
# DELETE /session — clear session memory
# ---------------------------------------------------------------------------

@app.delete(
    "/session",
    summary="Clear conversation memory for a session",
)
async def delete_session(session_id: str) -> JSONResponse:
    try:
        clear_session(session_id)
        return JSONResponse({"cleared": True, "session_id": session_id})
    except Exception as e:
        logger.error("[main] failed to clear session=%s: %s", session_id, e)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# GET /session/{session_id} — session history (debug)
# ---------------------------------------------------------------------------

@app.get(
    "/session/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Get conversation history for a session",
)
async def get_session(session_id: str) -> SessionHistoryResponse:
    try:
        turns = get_session_summary(session_id)
        return SessionHistoryResponse(session_id=session_id, turns=turns)
    except Exception as e:
        logger.error("[main] failed to fetch session=%s: %s", session_id, e)
        raise HTTPException(status_code=500, detail=str(e))


# ---------------------------------------------------------------------------
# GET /health — liveness probe
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness check",
)
async def health() -> HealthResponse:
    return HealthResponse(
        status   = "ok",
        model_id = config.hf_model_id,
        version  = "1.0.0",
    )


@app.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Dependency readiness check",
)
async def ready() -> ReadinessResponse:
    checks = {
        "icar_lookup": os.path.isfile(config.icar_lookup_path),
        "database_dir": os.path.isdir(os.path.dirname(config.db_path) or "."),
        "text_fallback": True,
        "hf_llm": bool(config.hf_token and not config.hf_model_id.startswith("your-username/")),
        "weather_api": bool(config.openweather_api_key),
        "market_api": bool(config.agmarknet_api_key),
        "bhashini_tts": bool(config.bhashini_api_key),
    }
    warnings = []
    if not checks["hf_llm"]:
        warnings.append("HF_TOKEN/HF_MODEL_ID not configured; using deterministic local Telugu advisory fallback.")
    if not checks["bhashini_tts"]:
        warnings.append("BHASHINI_API_KEY not configured; voice endpoints depend on internet TTS fallbacks.")
    if not checks["weather_api"]:
        warnings.append("OPENWEATHER_API_KEY not configured; weather answers use generic fallback.")
    if not checks["market_api"]:
        warnings.append("AGMARKNET_API_KEY not configured; market answers use generic fallback.")

    required_ok = checks["icar_lookup"] and checks["database_dir"]
    return ReadinessResponse(
        status="ready" if required_ok else "not_ready",
        checks=checks,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_state(request: ChatRequest, skip_tts: bool = False) -> AgentState:
    return build_initial_state(
        user_input = request.user_input,
        session_id = request.session_id,
        skip_tts   = skip_tts,
    )


def _query_type_value(query_type: object) -> str:
    return str(getattr(query_type, "value", query_type or QueryType.GENERAL))


async def _invoke_pipeline(state: AgentState) -> AgentState:
    """Runs the graph with a hard timeout."""
    try:
        return await asyncio.wait_for(
            run_pipeline(state),
            timeout=config.pipeline_timeout_seconds,
        )
    except asyncio.TimeoutError:
        logger.error(
            "[main] pipeline timed out after %ds for session=%s",
            config.pipeline_timeout_seconds,
            state.get("session_id"),
        )
        raise HTTPException(
            status_code=504,
            detail=f"Pipeline timed out after {config.pipeline_timeout_seconds}s",
        )
    except Exception as e:
        logger.exception("[main] pipeline error: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


def _cleanup_audio_task(audio_ref):
    """BackgroundTask to delete WAV file after streaming completes."""
    from starlette.background import BackgroundTask
    return BackgroundTask(audio_ref.cleanup)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host    = config.api_host,
        port    = config.api_port,
        workers = config.api_workers,
        reload  = False,
    )
