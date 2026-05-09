from __future__ import annotations

import asyncio
import logging

import httpx

from agent.state import AgentState, PipelineError
from config import config

logger = logging.getLogger(__name__)

CLARIFICATION_PROMPT_TE = (
    "మీరు చెప్పింది సరిగ్గా అర్థం కాలేదు. "
    "దయచేసి మళ్ళీ చెప్పగలరా?"
)

_HF_ASR_URL = "https://router.huggingface.co/hf-inference/models/{model}"


async def _call_hf_asr(audio_bytes: bytes) -> tuple[str, float]:
    model = config.asr_model_id
    url = _HF_ASR_URL.format(model=model)
    headers = {
        "Authorization": f"Bearer {config.hf_token}",
        "Content-Type": "audio/wav",
    }

    async with httpx.AsyncClient(timeout=config.asr_timeout_seconds) as client:
        resp = await client.post(url, content=audio_bytes, headers=headers)

    if resp.status_code == 503:
        raise RuntimeError(f"ASR model {model} is loading (503) — retry in a moment")
    resp.raise_for_status()

    data = resp.json()
    text = (data.get("text") or "").strip()
    confidence = 1.0 if len(text) > 3 else 0.3
    return text, confidence


async def asr_node(state: AgentState) -> AgentState:
    # Text already provided (/chat or /chat/text) — skip ASR
    if state.get("user_input"):
        return {
            **state,
            "raw_text": state["user_input"],
            "asr_confidence": 1.0,
            "needs_clarification": False,
            "language": config.asr_language,
        }

    audio_input: bytes | None = state.get("audio_input")
    if audio_input is None:
        err = PipelineError(node="asr", message="No audio_input in state", fatal=True)
        return {**state, "errors": [*state.get("errors", []), err]}

    try:
        transcription, confidence = await _call_hf_asr(audio_input)
    except Exception as exc:
        logger.exception("[asr] HF ASR failed: %s", exc)
        err = PipelineError(node="asr", message=str(exc), fatal=True)
        return {**state, "errors": [*state.get("errors", []), err]}

    needs_clarification = confidence < config.asr_confidence_threshold

    if needs_clarification:
        logger.warning("[asr] low confidence %.2f for: %r", confidence, transcription)
    else:
        logger.info("[asr] transcribed (conf=%.2f): %r", confidence, transcription[:80])

    return {
        **state,
        "user_input": transcription,
        "raw_text": transcription,
        "asr_confidence": confidence,
        "needs_clarification": needs_clarification,
        "language": config.asr_language,
    }


async def clarification_node(state: AgentState) -> AgentState:
    logger.info("[asr] clarification triggered (conf=%.2f)", state.get("asr_confidence", 0.0))
    return {
        **state,
        "verified_response": CLARIFICATION_PROMPT_TE,
        "llm_response": CLARIFICATION_PROMPT_TE,
    }
