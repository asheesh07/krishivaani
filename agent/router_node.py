from __future__ import annotations
import logging
import re
from agent.state import AgentState, QueryType

logger = logging.getLogger(__name__)

_KEYWORD_RULES = [
    (QueryType.DISEASE, ["వ్యాధి", "తెగులు", "చీడ", "పురుగు", "ఆకులు పసుపు",
        "ఆకులు మెలితిరిగి", "చుక్కలు", "మచ్చలు", "కుళ్ళు",
        "ఎండు తెగులు", "అగ్గి తెగులు", "blast", "blight", "rust", "wilt", "mosaic",
        "leaf curl", "yellow", "brown spot"]),
    (QueryType.FERTILIZER, ["ఎరువు", "పురుగుమందు", "క్రిమిసంహారక", "పిచికారీ",
        "యూరియా", "డీఏపీ", "పొటాష్", "జింక్", "urea", "dap", "potash", "zinc", "fertilizer",
        "pesticide", "insecticide", "fungicide", "herbicide",
        "confidor", "monocil", "chlorpyrifos", "carbendazim",
        "dose", "dosage", "ml", "grams per acre"]),
    (QueryType.IRRIGATION, ["నీరు", "పారుదల", "తడి", "నీటిపారుదల", "చెరువు",
        "బోరు", "డ్రిప్", "స్ప్రింక్లర్", "irrigation", "drip", "sprinkler", "watering",
        "moisture", "drainage", "waterlogging"]),
    (QueryType.MARKET, ["ధర", "మండి", "అమ్మకం", "మార్కెట్", "రేటు",
        "క్వింటాల్", "బస్తా", "కొనుగోలు", "price", "market", "mandi", "rate", "sell",
        "quintal", "msb", "procurement"]),
    (QueryType.WEATHER, ["వాతావరణం", "వర్షం", "ఎండ", "చలి", "గాలి",
        "అంచనా", "సాగు సమయం", "weather", "rain", "forecast", "temperature",
        "humidity", "wind", "sowing time"]),
]

_OUT_OF_DOMAIN_SIGNALS = [
    "సినిమా", "రాజకీయం", "క్రికెట్", "పాట", "వార్తలు",
    "ప్రేమ", "వివాహం", "ఉద్యోగం",
    "cricket", "movie", "politics", "song", "news",
    "love", "marriage", "job", "school",
]

_OUT_OF_DOMAIN_RESPONSE = (
    "క్షమించండి, నేను వ్యవసాయ విషయాలలో మాత్రమే సహాయం చేయగలను. "
    "మీ పంట లేదా భూమికి సంబంధించిన ప్రశ్న అడగండి."
)


def _keyword_classify(text: str) -> QueryType | None:
    text = text.lower()
    for signal in _OUT_OF_DOMAIN_SIGNALS:
        if signal in text:
            return QueryType.OUT_OF_DOMAIN

    scores: dict[QueryType, int] = {qt: 0 for qt in QueryType if qt != QueryType.OUT_OF_DOMAIN}
    for query_type, keywords in _KEYWORD_RULES:
        for keyword in keywords:
            if keyword.lower() in text:
                scores[query_type] += 1

    if not scores or sum(scores.values()) == 0:
        return None

    best_type = max(scores, key=lambda qt: scores[qt])
    return best_type if scores[best_type] > 0 else None


def router_node(state: AgentState) -> AgentState:
    text = (state.get("user_input") or "").strip()

    if not text:
        logger.warning("[router] empty user_input")
        return {
            **state,
            "query_type": QueryType.OUT_OF_DOMAIN,
            "llm_response": _OUT_OF_DOMAIN_RESPONSE,
        }

    query_type = _keyword_classify(text)
    if query_type is None:
        query_type = QueryType.GENERAL

    logger.info("[router] session=%s query_type=%s text=%.60s", state.get("session_id"), query_type, text)

    updates = {"query_type": query_type}
    if query_type == QueryType.OUT_OF_DOMAIN:
        updates["llm_response"] = _OUT_OF_DOMAIN_RESPONSE

    return {**state, **updates}
