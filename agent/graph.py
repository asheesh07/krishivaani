from __future__ import annotations

import logging

from langgraph.graph import END, StateGraph

from agent.state import AgentState, QueryType, is_pipeline_healthy
from agent.asr_node import asr_node, clarification_node
from agent.memory_node import memory_load_node, memory_save_node
from agent.mcp_tools_node import mcp_tools_node
from agent.router_node import router_node
from agent.llm_node import llm_node
from agent.icar_verification_node import icar_verification_node
from agent.tts_node import tts_node

logger = logging.getLogger(__name__)

# Node name constants
ASR           = "asr"
CLARIFICATION = "clarification"
MEMORY_LOAD   = "memory_load"
ROUTER        = "router"
MCP_TOOLS     = "mcp_tools"
LLM           = "llm"
ICAR          = "icar_verification"
MEMORY_SAVE   = "memory_save"
TTS           = "tts"


def route_after_asr(state: AgentState) -> str:
    if state.get("needs_clarification"):
        return CLARIFICATION
    return MEMORY_LOAD


def route_after_router(state: AgentState) -> str:
    query_type = state.get("query_type", QueryType.GENERAL)

    if query_type == QueryType.OUT_OF_DOMAIN:
        logger.info("[graph] out_of_domain — routing directly to TTS")
        return TTS

    if query_type in (QueryType.WEATHER, QueryType.MARKET):
        return MCP_TOOLS

    return LLM


def route_after_llm(state: AgentState) -> str:
    if not is_pipeline_healthy(state):
        logger.warning("[graph] fatal error after LLM — skipping ICAR, going to TTS")
        return TTS
    return ICAR


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # 8 functional nodes (asr + clarification share the voice-in stage)
    graph.add_node(ASR,           asr_node)
    graph.add_node(CLARIFICATION, clarification_node)
    graph.add_node(MEMORY_LOAD,   memory_load_node)
    graph.add_node(ROUTER,        router_node)
    graph.add_node(MCP_TOOLS,     mcp_tools_node)
    graph.add_node(LLM,           llm_node)
    graph.add_node(ICAR,          icar_verification_node)
    graph.add_node(MEMORY_SAVE,   memory_save_node)
    graph.add_node(TTS,           tts_node)

    # Entry: always goes through ASR first
    # (ASR node short-circuits to pass-through when user_input is already set)
    graph.set_entry_point(ASR)

    graph.add_conditional_edges(
        ASR,
        route_after_asr,
        {
            CLARIFICATION: CLARIFICATION,
            MEMORY_LOAD:   MEMORY_LOAD,
        },
    )

    # Low-confidence ASR → clarification prompt → TTS → done
    graph.add_edge(CLARIFICATION, TTS)

    graph.add_edge(MEMORY_LOAD, ROUTER)

    graph.add_conditional_edges(
        ROUTER,
        route_after_router,
        {
            MCP_TOOLS: MCP_TOOLS,
            LLM:       LLM,
            TTS:       TTS,
        },
    )

    # MCP tools → always go to LLM (tool result injected into prompt)
    graph.add_edge(MCP_TOOLS, LLM)

    graph.add_conditional_edges(
        LLM,
        route_after_llm,
        {
            ICAR: ICAR,
            TTS:  TTS,
        },
    )

    graph.add_edge(ICAR, MEMORY_SAVE)
    graph.add_edge(MEMORY_SAVE, TTS)
    graph.add_edge(TTS, END)

    return graph.compile()


krishivaani_graph = build_graph()
logger.info("[graph] KrishiVaani 8-node graph compiled successfully")


async def run_pipeline(state: AgentState) -> AgentState:
    logger.info(
        "[graph] invoking pipeline session=%s query=%r",
        state.get("session_id"),
        state.get("user_input", "")[:60],
    )

    try:
        final_state: AgentState = await krishivaani_graph.ainvoke(state)
        _log_pipeline_summary(final_state)
        return final_state

    except Exception as e:
        logger.exception("[graph] unhandled pipeline error: %s", e)
        raise


def _log_pipeline_summary(state: AgentState) -> None:
    logger.info(
        "[graph] pipeline complete | session=%s query_type=%s audio=%s "
        "car_correction=%s asr_conf=%s mcp=%s errors=%d",
        state.get("session_id", "unknown"),
        state.get("query_type", "unknown"),
        state.get("audio_ref") is not None,
        bool(state.get("car_warning")),
        f"{state['asr_confidence']:.2f}" if state.get("asr_confidence") is not None else "n/a",
        (state.get("mcp_tool_result") or {}).get("tool", "none"),
        len(state.get("errors", [])),
    )

    for error in state.get("errors", []):
        logger.warning("[graph] accumulated error: %s", error)
