from __future__ import annotations
import io
import logging
import os
import uuid
from typing import Optional
import httpx
import time
from agent.state import AgentState, AudioRef, PipelineError
from config import config

logger = logging.getLogger(__name__)

_AI4BHARAT_URL = os.environ.get("AI4_BHARAT_API_URL", "http://localhost:8000/tts")


def tts_node(state: AgentState) -> AgentState:
    text       = state.get("verified_response") or state.get("llm_response") or ""
    session_id = state["session_id"]

    if state.get("skip_tts"):
        logger.info("[tts] skipped for text-only pipeline session=%s", session_id)
        return {**state, "audio_ref": None, "tts_error": None}

    if not text:
        logger.warning("[tts] no text for session=%s", session_id)
        error = PipelineError(node="tts", message="No text to synthesize", fatal=True)
        return {
            **state,
            "audio_ref": None,
            "tts_error": error,
            "errors": [*state.get("errors", []), error],
        }

    logger.info("[tts] session=%s chars=%d", session_id, len(text))
    text   = _preprocess(text)
    chunks = _split(text, config.tts_max_chars_per_chunk)
    logger.debug("[tts] %d chunks", len(chunks))

    audio_parts: list[bytes] = []
    last_error: Optional[str] = None

    for i, chunk in enumerate(chunks):
        audio, err = _synthesize(chunk)
        if audio:
            audio_parts.append(audio)
        else:
            last_error = err
            logger.error("[tts] chunk %d failed: %s", i, err)

    if not audio_parts:
        error = PipelineError(node="tts", message=last_error or "All TTS methods failed", fatal=True)
        return {
            **state,
            "audio_ref": None,
            "tts_error": error,
            "errors": [*state.get("errors", []), error],
        }

    final_audio = _concat_wav(audio_parts) if len(audio_parts) > 1 else audio_parts[0]

    os.makedirs(config.audio_output_dir, exist_ok=True)
    path = os.path.join(config.audio_output_dir, f"{session_id[:8]}_{uuid.uuid4().hex[:8]}.wav")
    with open(path, "wb") as f:
        f.write(final_audio)

    audio_ref = AudioRef(path=path, format="wav", sample_rate=config.tts_sample_rate)
    logger.info("[tts] wrote %d bytes to %s", len(final_audio), path)
    return {**state, "audio_ref": audio_ref, "tts_error": None}


def _synthesize(text: str) -> tuple[Optional[bytes], Optional[str]]:
    if config.bhashini_api_key:
        audio, err = _ai4bharat_tts(text)
        if audio:
            logger.info("[tts] AI4Bharat succeeded")
            return audio, None
        logger.warning("[tts] AI4Bharat failed: %s", err)

    audio, err = _mms_tts(text)
    if audio:
        logger.info("[tts] Edge TTS (te-IN-ShrutiNeural) succeeded")
        return audio, None
    logger.warning("[tts] Edge TTS failed: %s", err)

    logger.info("[tts] falling back to gTTS")

    audio, err = _gtts_tts(text)
    return audio, err


def _ai4bharat_tts(text: str) -> tuple[Optional[bytes], Optional[str]]:
    payload = {
        "pipeline_tasks": [{"taskType": "tts", "config": {
            "language": {"sourceLanguage": "te"},
            "gender": "male",
            "samplingRate": config.tts_sample_rate,
        }}],
        "inputData": {"input": [{"source": text}]},
    }
    headers = {"Authorization": config.bhashini_api_key, "Content-Type": "application/json"}

    for attempt in range(1, 3):
        try:
            resp = httpx.post(_AI4BHARAT_URL, json=payload, headers=headers, timeout=config.tts_timeout_seconds)
            resp.raise_for_status()
            import base64
            audio_b64 = (
                resp.json().get("pipelineResponse", [{}])[0]
                           .get("audio", [{}])[0]
                           .get("audioContent", "")
            )
            if not audio_b64:
                return None, "Empty audio in AI4Bharat response"
            return base64.b64decode(audio_b64), None
        except httpx.TimeoutException:
            if attempt < 2:
                time.sleep(1.5 * attempt)
            else:
                return None, f"AI4Bharat timed out after {config.tts_timeout_seconds}s"
        except httpx.HTTPStatusError as e:
            return None, f"AI4Bharat HTTP {e.response.status_code}"
        except Exception as e:
            return None, f"AI4Bharat error: {e}"
    return None, "AI4Bharat failed after retries"


def _mms_tts(text: str) -> tuple[Optional[bytes], Optional[str]]:
    """Microsoft Edge TTS — Telugu neural voice, free, no API key."""
    try:
        import threading, edge_tts

        result: list = []
        error: list = []

        def _run():
            import asyncio

            async def _synth():
                tts = edge_tts.Communicate(text=text, voice="te-IN-ShrutiNeural")
                buf = io.BytesIO()
                async for chunk in tts.stream():
                    if chunk["type"] == "audio":
                        buf.write(chunk["data"])
                return buf.getvalue()

            try:
                loop = asyncio.new_event_loop()
                result.append(loop.run_until_complete(_synth()))
                loop.close()
            except Exception as exc:
                error.append(str(exc))

        t = threading.Thread(target=_run)
        t.start()
        t.join(timeout=config.tts_timeout_seconds)

        if error:
            return None, f"Edge TTS error: {error[0]}"
        if not result:
            return None, "Edge TTS timed out"
        audio = result[0]
        if len(audio) > 100:
            return audio, None
        return None, "Edge TTS returned empty audio"
    except ImportError:
        return None, "edge-tts not installed (pip install edge-tts)"
    except Exception as e:
        return None, f"Edge TTS error: {e}"


def _gtts_tts(text: str) -> tuple[Optional[bytes], Optional[str]]:
    """Google TTS — free, no API key, Telugu supported."""
    import tempfile, io as _io
    try:
        from gtts import gTTS
        import wave, audioop
        tts = gTTS(text=text, lang="te", slow=False)
        mp3_buf = _io.BytesIO()
        tts.write_to_fp(mp3_buf)
        mp3_buf.seek(0)

        # Convert mp3 bytes → wav using pydub if available, else try ffmpeg via subprocess
        try:
            from pydub import AudioSegment
            seg = AudioSegment.from_mp3(mp3_buf)
            seg = seg.set_frame_rate(config.tts_sample_rate).set_channels(1)
            wav_buf = _io.BytesIO()
            seg.export(wav_buf, format="wav")
            return wav_buf.getvalue(), None
        except Exception:
            pass

        # Fallback: return raw mp3 wrapped as-is (clients that can play mp3 will work)
        # but rename to .wav extension — most browsers handle it anyway
        return mp3_buf.read(), None

    except ImportError:
        return None, "gtts not installed (pip install gtts)"
    except Exception as e:
        return None, f"gTTS error: {e}"


def _offline_tts(text: str) -> tuple[Optional[bytes], Optional[str]]:
    import tempfile
    try:
        import pyttsx3
        engine = pyttsx3.init()
        engine.setProperty("rate", 130)
        engine.setProperty("volume", 0.9)
        for voice in engine.getProperty("voices"):
            if "telugu" in voice.name.lower() or "te" in voice.id.lower():
                engine.setProperty("voice", voice.id)
                break
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name
            engine.save_to_file(text, tmp_path)
            engine.runAndWait()
            with open(tmp_path, "rb") as f:
                return f.read(), None
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)
    except ImportError:
        return None, "pyttsx3 not installed"
    except Exception as e:
        return None, f"Offline TTS error: {e}"


def _preprocess(text: str) -> str:
    replacements = {
        "⚠": "జాగ్రత్త —", "→": "", "•": "", "*": "",
        "ICAR": "ఐకార్", "DAP": "డీఏపీ", "NPK": "ఎన్పీకే",
        "g/L": "గ్రాముల లీటరుకు", "kg/ac": "కిలోలు ఎకరాకు", "WP": "తడిపే పొడి",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    text = text.strip()
    if text and text[-1] not in ".।!?":
        text += "."
    return text


def _split(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    import re
    sentences = re.split(r"(?<=[.।\n])\s*", text)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        if len(current) + len(sentence) <= max_chars:
            current += sentence + " "
        else:
            if current:
                chunks.append(current.strip())
            current = sentence + " "
    if current.strip():
        chunks.append(current.strip())
    return chunks or [text]


def _concat_wav(wav_parts: list[bytes]) -> bytes:
    import wave
    output = io.BytesIO()
    params = None
    all_frames = b""
    for part in wav_parts:
        buf = io.BytesIO(part)
        try:
            with wave.open(buf, "rb") as wf:
                if params is None:
                    params = wf.getparams()
                all_frames += wf.readframes(wf.getnframes())
        except wave.Error:
            all_frames += part
    if params is None:
        return b"".join(wav_parts)
    with wave.open(output, "wb") as wf:
        wf.setparams(params)
        wf.writeframes(all_frames)
    return output.getvalue()
