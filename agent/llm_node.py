from __future__ import annotations
import json
import logging
import time
from functools import lru_cache
from agent.state import AgentState, PipelineError
from config import config

logger = logging.getLogger(__name__)
_REMOTE_DISABLED_UNTIL = 0.0
_REMOTE_BACKOFF_SECONDS = 60.0

SYSTEM_PROMPT = (
    "మీరు తెలుగు వ్యవసాయ సహాయకుడు. రైతులకు పంట వ్యాధులు, ఎరువులు, "
    "నీటిపారుదల మరియు మార్కెట్ ధరల గురించి సరళమైన తెలుగులో సలహా ఇవ్వండి. "
    "ICAR మార్గదర్శకాలకు అనుగుణంగా సమాధానం ఇవ్వండి. "
    "తెలియని విషయాలు చెప్పకుండా, 'నాకు తెలియదు' అని చెప్పండి."
)

_QUERY_TYPE_TELUGU = {
    "disease":    "పంట వ్యాధి నిర్ధారణ",
    "fertilizer": "ఎరువులు / పురుగుమందులు",
    "irrigation": "నీటిపారుదల షెడ్యూలింగ్",
    "market":     "మార్కెట్ ధర",
    "weather":    "వాతావరణ సలహా",
    "general":    "సాధారణ వ్యవసాయం",
}

_FALLBACKS = {
    "disease":    "క్షమించండి, ప్రస్తుతం సమాధానం అందించడం సాధ్యం కాలేదు. దయచేసి మళ్ళీ ప్రయత్నించండి.",
    "fertilizer": "క్షమించండి, ఎరువుల సమాచారం ప్రస్తుతం అందుబాటులో లేదు. మళ్ళీ ప్రయత్నించండి.",
    "irrigation": "క్షమించండి, నీటిపారుదల సమాచారం ప్రస్తుతం అందుబాటులో లేదు.",
    "market":     "క్షమించండి, మార్కెట్ ధరలు ప్రస్తుతం అందుబాటులో లేవు.",
    "weather":    "క్షమించండి, వాతావరణ సమాచారం ప్రస్తుతం అందుబాటులో లేదు.",
}
_DEFAULT_FALLBACK = "క్షమించండి, సర్వర్ సమస్య వల్ల సమాధానం అందించడం సాధ్యం కాలేదు. దయచేసి మళ్ళీ ప్రయత్నించండి."


def llm_node(state: AgentState) -> AgentState:
    session_id = state["session_id"]
    user_input = state["user_input"]
    query_type = _query_type_value(state.get("query_type", "general"))
    history    = state.get("history", [])

    logger.info("[llm] session=%s query_type=%s text=%.60s", session_id, query_type, user_input)
    messages = _build_messages(user_input, query_type, history, state.get("mcp_tool_result"))

    if not _remote_llm_available():
        response = _local_advisory(user_input, query_type, state.get("mcp_tool_result"))
        logger.info("[llm] using local advisory fallback (%d chars)", len(response))
        return {**state, "llm_response": response, "llm_error": None}

    try:
        response = _chat_generate(messages)
        logger.info("[llm] generated %d chars", len(response))
        return {**state, "llm_response": response, "llm_error": None}
    except Exception as e:
        _disable_remote_temporarily()
        logger.warning("[llm] remote generation failed, using local advisory fallback: %s", e)
        fallback = _local_advisory(user_input, query_type, state.get("mcp_tool_result"))
        error = PipelineError(node="llm", message=str(e), fatal=False)
        return {
            **state,
            "llm_response": fallback,
            "llm_error": error,
            "errors": [*state.get("errors", []), error],
        }


def _query_type_value(query_type: object) -> str:
    value = getattr(query_type, "value", query_type)
    return str(value or "general").lower()


def _remote_llm_configured() -> bool:
    return bool(
        config.hf_token
        and config.hf_model_id
        and not config.hf_model_id.startswith("your-username/")
    )


def _remote_llm_available() -> bool:
    return _remote_llm_configured() and time.time() >= _REMOTE_DISABLED_UNTIL


def _disable_remote_temporarily() -> None:
    global _REMOTE_DISABLED_UNTIL
    _REMOTE_DISABLED_UNTIL = time.time() + _REMOTE_BACKOFF_SECONDS


def _local_advisory(user_input: str, query_type: str, mcp_tool_result: dict | None = None) -> str:
    """Deterministic fallback so the API remains useful before the fine-tuned model is attached."""
    text = user_input.lower()

    if mcp_tool_result:
        context = _format_mcp_context(mcp_tool_result)
        if query_type == "weather":
            return (
                f"{context}\n\nఈ వాతావరణం ఆధారంగా పొలంలో నీరు నిల్వ లేకుండా చూడండి. "
                "వర్ష సూచన ఉంటే ఎరువులు లేదా పురుగుమందుల పిచికారీని వాయిదా వేయండి."
            )
        if query_type == "market":
            return (
                f"{context}\n\nధరను సమీప మార్కెట్లతో పోల్చి అమ్మండి. "
                "తేమ తక్కువగా ఉంచితే మంచి ధర వచ్చే అవకాశం ఉంటుంది."
            )

    lookup = _load_lookup()

    if query_type == "fertilizer":
        schedule = _match_fertilizer_schedule(text, lookup)
        if schedule:
            return schedule
        if "urea" in text or "యూరియా" in text:
            return (
                "యూరియాను పంట మరియు దశ ఆధారంగా మాత్రమే వేయండి. వరికి సాధారణంగా ఎకరాకు మొత్తం "
                "50 కి.గ్రా. మించకుండా 3 దఫాలుగా వేయాలి. నేల పరీక్ష ఉంటే దాని ప్రకారం మోతాదు సరిచేయండి."
            )
        return (
            "ఎరువులు వేయడానికి ముందు నేల తేమ మరియు పంట దశ చూడండి. నేల పరీక్ష ఆధారంగా NPK మోతాదు "
            "నిర్ణయించండి. ఒకేసారి ఎక్కువ నత్రజని వేయకుండా దఫాలుగా వేయడం మంచిది."
        )

    if query_type == "disease":
        chemical = _match_chemical_advice(text, lookup)
        if chemical:
            return chemical
        return (
            "ఆకుల రంగు, మచ్చలు, పురుగు కనిపించడం, నేల తేమ వంటి లక్షణాలు చూసి నిర్ధారించాలి. "
            "బాధిత ఆకులు తొలగించండి, పొలంలో నీరు నిల్వ కాకుండా చూడండి. తీవ్రత ఎక్కువైతే సమీప వ్యవసాయ "
            "అధికారికి నమూనా చూపించి ICAR సిఫార్సు చేసిన మందు మాత్రమే వాడండి."
        )

    if query_type == "irrigation":
        return (
            "నీటిపారుదల పంట దశ మరియు నేల తేమ ఆధారంగా చేయాలి. నేల పై పొర ఎండిపోతే తేలికగా నీరు పెట్టండి. "
            "పూత మరియు గింజ/కాయ ఏర్పడే దశలో నీటి లోపం రాకుండా చూసుకోండి; నీరు నిల్వ ఉండకుండా కాలువలు ఉంచండి."
        )

    if query_type == "weather":
        return (
            "లైవ్ వాతావరణ API కీ సెట్ కాలేదు. సాధారణంగా వర్ష సూచన ఉంటే పిచికారీ మరియు ఎరువుల వాడకాన్ని "
            "వాయిదా వేయండి. గాలి ఎక్కువగా ఉన్నప్పుడు పిచికారీ చేయకండి."
        )

    if query_type == "market":
        return (
            "లైవ్ మార్కెట్ API కీ సెట్ కాలేదు. అమ్మే ముందు సమీప మండి ధర, తేమ శాతం, నాణ్యత గ్రేడ్ మరియు "
            "రవాణా ఖర్చును పోల్చి నిర్ణయం తీసుకోండి."
        )

    return (
        "నేను వ్యవసాయ విషయాల్లో సహాయం చేయగలను. పంట పేరు, సమస్య లక్షణాలు, పంట దశ, జిల్లా వివరాలు చెబితే "
        "మరింత సరైన సలహా ఇవ్వగలను."
    )


@lru_cache(maxsize=1)
def _load_lookup() -> dict:
    try:
        with open(config.icar_lookup_path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning("[llm] could not load ICAR lookup fallback data: %s", exc)
        return {}


def _match_fertilizer_schedule(text: str, lookup: dict) -> str | None:
    schedules = lookup.get("fertilizer_schedules", {})
    crop_aliases = {
        "paddy": ["వరి", "paddy", "rice"],
        "cotton": ["పత్తి", "cotton"],
        "groundnut": ["వేరుశనగ", "groundnut"],
        "maize": ["మొక్కజొన్న", "maize"],
    }
    for crop, aliases in crop_aliases.items():
        if any(alias.lower() in text for alias in aliases):
            advice = schedules.get(crop, {}).get("icar_advice_telugu")
            if advice:
                return advice
    return None


def _match_chemical_advice(text: str, lookup: dict) -> str | None:
    for chem_data in lookup.get("chemicals", {}).values():
        aliases = chem_data.get("telugu_aliases", [])
        if any(alias.lower() in text for alias in aliases):
            return chem_data.get("icar_advice_telugu")
    return None


def _format_mcp_context(tool_result: dict) -> str:
    tool = tool_result.get("tool")
    if tool == "weather":
        lines = [
            "## వాతావరణ సమాచారం (లైవ్ డేటా):",
            f"జిల్లా: {tool_result.get('district', '')}",
            f"ఉష్ణోగ్రత: {tool_result.get('temp_c')}°C",
            f"తేమ: {tool_result.get('humidity_pct')}%",
            f"వర్షం (3 గంటలు): {tool_result.get('rain_mm_3h')} మిమీ",
            f"వాతావరణం: {tool_result.get('description', '')}",
        ]
        forecast = tool_result.get("forecast_3day", [])
        if forecast:
            lines.append("3-రోజుల అంచనా:")
            for day in forecast:
                lines.append(
                    f"  {day['date']}: {day['temp_min']:.0f}–{day['temp_max']:.0f}°C, "
                    f"{day['desc']}, వర్షం {day['rain_mm']:.1f}mm"
                )
        return "\n".join(lines)

    if tool == "mandi_price":
        lines = [
            "## మండి ధర సమాచారం (లైవ్ డేటా):",
            f"పంట: {tool_result.get('commodity', '')}",
            f"మార్కెట్: {tool_result.get('market', '')}, {tool_result.get('district', '')}",
            f"మోడల్ ధర: ₹{tool_result.get('modal_price', '')} / క్వింటాల్",
            f"కనిష్ట: ₹{tool_result.get('min_price', '')} | గరిష్ట: ₹{tool_result.get('max_price', '')}",
            f"తేది: {tool_result.get('date', '')}",
        ]
        return "\n".join(lines)

    return ""


def _build_messages(
    user_input: str,
    query_type: str,
    history: list,
    mcp_tool_result: dict | None = None,
) -> list[dict]:
    mcp_section = ""
    if mcp_tool_result:
        mcp_section = "\n\n" + _format_mcp_context(mcp_tool_result)

    system_content = (
        f"{SYSTEM_PROMPT}\n\nక్వెరీ రకం: {_QUERY_TYPE_TELUGU.get(query_type, 'సాధారణ వ్యవసాయం')}"
        f"{mcp_section}"
    )

    messages: list[dict] = [{"role": "system", "content": system_content}]

    recent = history[-config.llm_history_window:]
    for turn in recent:
        role    = getattr(turn, "role", None) or turn.get("role", "user")
        content = getattr(turn, "content", None) or turn.get("content", "")
        messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_input})
    return messages


def _chat_generate(messages: list[dict]) -> str:
    from huggingface_hub import InferenceClient

    client = InferenceClient(token=config.hf_token, provider="groq")
    result = client.chat_completion(
        model=config.hf_model_id,
        messages=messages,
        max_tokens=config.llm_max_new_tokens,
        temperature=config.llm_temperature,
    )
    text = result.choices[0].message.content or ""
    text = text.strip()
    if not text:
        raise ValueError("Empty response from LLM")
    return text
