from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Optional, TypedDict

class QueryType(str, Enum):
    DISEASE      = "disease"
    FERTILIZER   = "fertilizer"
    IRRIGATION   = "irrigation"
    MARKET       = "market"
    WEATHER      = "weather"
    OUT_OF_DOMAIN = "out_of_domain"
    GENERAL      = "general"

    @classmethod
    def from_str(cls, value: str) -> "QueryType":
        try:
            return cls(value.lower().strip())
        except ValueError:
            return cls.GENERAL

    def requires_icar_check(self) -> bool:
        return self in (QueryType.DISEASE, QueryType.FERTILIZER)

@dataclass
class Turn:
    role: str         
    content: str      
    timestamp: float   

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant"):
            raise ValueError(f"Invalid role: {self.role!r}. Must be 'user' or 'assistant'.")
        if not self.content.strip():
            raise ValueError("Turn content cannot be empty.")

    def to_dict(self) -> dict:
        return {
            "role":      self.role,
            "content":   self.content,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Turn":
        return cls(
            role=d["role"],
            content=d["content"],
            timestamp=d.get("timestamp", time.time()),
        )

    @classmethod
    def user(cls, content: str) -> "Turn":
        return cls(role="user", content=content, timestamp=time.time())

    @classmethod
    def assistant(cls, content: str) -> "Turn":
        return cls(role="assistant", content=content, timestamp=time.time())

@dataclass
class AudioRef:
    path: str                    
    format: str = "wav"
    sample_rate: int = 8000      
    duration_ms: Optional[int] = None

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def size_bytes(self) -> int:
        return os.path.getsize(self.path) if self.exists() else 0

    def cleanup(self) -> None:
        """Delete the audio file after streaming. Call from FastAPI endpoint."""
        if self.exists():
            os.unlink(self.path)


@dataclass
class PipelineError:
    node: str          
    message: str       
    fatal: bool        

    def __str__(self) -> str:
        severity = "FATAL" if self.fatal else "WARNING"
        return f"[{severity}] {self.node}: {self.message}"



STATE_SCHEMA_VERSION = "1.2.0"


class AgentState(TypedDict, total=False):
    schema_version: str
    session_id: str
    user_input: str
    query_type: QueryType

    # ASR fields — populated when audio is submitted
    audio_input: Optional[bytes]
    sampling_rate: int
    raw_text: Optional[str]
    asr_confidence: Optional[float]
    needs_clarification: bool
    language: str

    history: list[Turn]
    llm_response: Optional[str]
    llm_error: Optional[PipelineError]
    verified_response: Optional[str]
    car_warning: Optional[str]

    # MCP tool fields — populated for WEATHER / MARKET intents
    mcp_tool_result: Optional[dict]
    mcp_tool_error: Optional[str]

    audio_ref: Optional[AudioRef]
    tts_error: Optional[PipelineError]
    skip_tts: bool

    created_at: float
    errors: list[PipelineError]


def build_initial_state(
    user_input: str,
    session_id: Optional[str] = None,
    audio_input: Optional[bytes] = None,
    sampling_rate: int = 16000,
    skip_tts: bool = False,
) -> AgentState:
    if not user_input and audio_input is None:
        raise ValueError("Either user_input or audio_input must be provided.")

    return AgentState(
        schema_version    = STATE_SCHEMA_VERSION,
        session_id        = session_id or str(uuid.uuid4()),
        user_input        = user_input.strip() if user_input else "",
        query_type        = QueryType.GENERAL,
        audio_input       = audio_input,
        sampling_rate     = sampling_rate,
        raw_text          = None,
        asr_confidence    = None,
        needs_clarification = False,
        language          = "te",
        history           = [],
        llm_response      = None,
        llm_error         = None,
        verified_response = None,
        car_warning       = None,
        mcp_tool_result   = None,
        mcp_tool_error    = None,
        audio_ref         = None,
        tts_error         = None,
        skip_tts          = skip_tts,
        created_at        = time.time(),
        errors            = [],
    )

def get_final_response(state: AgentState) -> str:
    
    return (
        state.get("verified_response")
        or state.get("llm_response")
        or ""
    )


def append_error(state: AgentState, node: str, message: str, fatal: bool = False) -> AgentState:
    
    error = PipelineError(node=node, message=message, fatal=fatal)
    errors = list(state.get("errors", []))
    errors.append(error)
    return {**state, "errors": errors}


def history_as_dicts(state: AgentState) -> list[dict]:
    
    history = state.get("history", [])
    result = []
    for turn in history:
        if isinstance(turn, Turn):
            result.append(turn.to_dict())
        elif isinstance(turn, dict):
            result.append(turn)
    return result


def history_from_dicts(rows: list[dict]) -> list[Turn]:
    
    return [Turn.from_dict(row) for row in rows]


def is_pipeline_healthy(state: AgentState) -> bool:
    
    return not any(e.fatal for e in state.get("errors", []))
