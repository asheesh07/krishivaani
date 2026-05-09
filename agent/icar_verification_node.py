from __future__ import annotations
import logging
from typing import Optional
import os
import json
import re 
from agent.state import AgentState as Agent_State

logger = logging.getLogger(__name__)

ICAR_LOOKUP_PATH:str = os.environ.get("ICAR_LOOKUP_PATH","data/icar_lookup.json")

DOSAGE_WARNING_PREFIX = (
    "⚠ జాగ్రత్త: ICAR సిఫార్సు ప్రకారం — "
)

BANNED_CHEMICAL_WARNING = (
    "⚠ హెచ్చరిక: ఈ పురుగుమందు భారతదేశంలో నిషేధించబడింది. దయచేసి దీన్ని ఉపయోగించకండి. "
    "మీ సమీప వ్యవసాయ అధికారిని సంప్రదించండి."
)

def icar_verification_node(state:Agent_State)->Agent_State:
    llm_response =state.get('llm_response' ," ")
    query_type_raw = state.get("query_type","general")
    query_type = str(getattr(query_type_raw, "value", query_type_raw)).lower()
    
    logger.info("ICAR verification node received input | query_type: %s", query_type)
    
    if query_type not in ("disease","fertilizer"):
        logger.debug("[icar_node] query_type=%s skipped", query_type)
        return {**state, "verified_response": llm_response, "car_warning": None}
    if not llm_response:
        return {**state, "verified_response": llm_response, "car_warning": None}
    
    lookup = _load_lookup()
    if lookup is None:
        logger.critical("[icar_node] ICAR lookup file not found at %s", ICAR_LOOKUP_PATH)
        return {**state, "verified_response": llm_response, "car_warning": None}

    # Check user query first — catch banned chemical in question even if LLM avoided it
    user_input = state.get("user_input", "")
    query_check, query_warning = _verify(user_input, lookup)
    if query_warning and query_check == BANNED_CHEMICAL_WARNING:
        logger.warning("[icar_node] banned chemical in user query: %s", query_warning)
        return {**state, "verified_response": BANNED_CHEMICAL_WARNING, "car_warning": query_warning}

    verified, warning = _verify(llm_response, lookup)
    if warning:
        logger.warning("[icar_node] correction applied: %s", warning)
    else:
        logger.info("[icar_node] response passed verification")
    return {**state, "verified_response": verified, "car_warning": warning}

def _verify(response:str,lookup:dict)->tuple[str,Optional[str]]:
    chemicals = lookup.get('chemicals',{})
    banned_list = [b.lower() for b in lookup.get('banned_chemicals',[])]
    for banned in banned_list:
        if _entity_present(banned, response):
            logger.debug("[icar_node] banned chemical detected: %s", banned)
            return BANNED_CHEMICAL_WARNING, f"Banned chemical detected: {banned}"
    
    for chem_key,chem_data in chemicals.items():
        aliases = [a.lower() for a in chem_data.get("telugu_aliases", [chem_key])]
        matched_alias = next(
            (a for a in aliases if _entity_present(a, response)), None
        )
        if not matched_alias:
            continue
        logger.debug("[icar_node] matched chemical: %s", chem_key)
        
        if chem_data.get("banned", False):
            return BANNED_CHEMICAL_WARNING, f"Banned chemical detected: {chem_key}"
        
        mentioned_dose = _extract_dose(response)
        max_dose       = chem_data.get("max_dose_g_per_litre")

        if mentioned_dose is not None and max_dose is not None:
            if mentioned_dose > max_dose:
                icar_advice = chem_data.get("icar_advice_telugu", "")
                corrected   = _replace_advice(response, matched_alias, icar_advice)
                warning     = (
                    f"Dosage conflict: model said {mentioned_dose}g/L, "
                    f"ICAR max is {max_dose}g/L for {chem_key}. Corrected."
                )
                return corrected, warning

        mentioned_kg_acre = _extract_kg_per_acre(response)
        crop = _detect_crop(response)
        max_by_crop = chem_data.get("max_dose_kg_per_acre") or {}
        max_kg_acre = max_by_crop.get(crop) if crop else None

        if mentioned_kg_acre is None and max_kg_acre is not None:
            mentioned_kg_acre = _extract_large_kg_amount(response, threshold=max_kg_acre)

        if mentioned_kg_acre is not None and max_kg_acre is not None:
            if mentioned_kg_acre > max_kg_acre:
                icar_advice = chem_data.get("icar_advice_telugu", "")
                corrected = icar_advice or _replace_advice(response, matched_alias, icar_advice)
                warning = (
                    f"Fertilizer dosage conflict: model said {mentioned_kg_acre}kg/acre, "
                    f"ICAR max is {max_kg_acre}kg/acre for {chem_key} on {crop}. Corrected."
                )
                return corrected, warning
            
        phi_days = chem_data.get("min_phi_days")
        if phi_days and _response_near_harvest(response):
            phi_warning = (
                f"{DOSAGE_WARNING_PREFIX}"
                f"పంట కోత కనీసం {phi_days} రోజుల ముందు పిచికారీ ఆపండి."
            )
            # "Stop spraying at least {phi_days} days before harvest."
            return response + "\n\n" + phi_warning, f"PHI warning added for {chem_key}"
        
    return response, None

def _entity_present(entity:str, text:str)->bool:
    return entity.lower() in text.lower()

def _extract_dose(text: str) -> Optional[float]:
    patterns = [
        # Telugu: "2 గ్రాముల/లీటరు" or "2 గ్రాముల లీటరు"
        r"(\d+(?:\.\d+)?)\s*(?:మి\.?లీ\.?|మి\.లీ|ml|మి)\s*/\s*(?:లీటర[ుు]?|లీ|liter|litre|l)\b",
        r"(\d+(?:\.\d+)?)\s*గ్రాముల?[ుు]?\s*[/\s]\s*(?:లీటర[ుు]?|లీ)",
        r"(\d+(?:\.\d+)?)\s*గ్రా\.?\s*[/\s]\s*(?:లీ|లీటర[ుు]?)",
        # English: "2 g/L", "2 g / L", "2 g per litre"
        r"(\d+(?:\.\d+)?)\s*g\s*/\s*[lL]",
        r"(\d+(?:\.\d+)?)\s*g\s*(?:per|/)\s*lit(?:re|er)?",
        r"(\d+(?:\.\d+)?)\s*grams?\s*(?:per|/)\s*lit(?:re|er)?",
        r"(\d+(?:\.\d+)?)\s*ml\s*/\s*[lL]",
        r"(\d+(?:\.\d+)?)\s*ml\s*(?:per|/)\s*lit(?:re|er)?",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def _extract_kg_per_acre(text: str) -> Optional[float]:
    patterns = [
        r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*(?:kg|kgs|kilograms?)\s*(?:/|per)?\s*(?:acre|ac)",
        r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*(?:కి\.?గ్రా\.?|కిలోలు|కిలోల|కిలోగ్రాములు)\s*(?:/|కు|పర్)?\s*(?:ఎకరం|ఎకరాకు|acre)",
    ]
    values: list[float] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            first = float(match.group(1))
            second = float(match.group(2)) if match.group(2) else first
            values.append(max(first, second))
    return max(values) if values else None


def _extract_large_kg_amount(text: str, threshold: float) -> Optional[float]:
    """Catch unsafe fertilizer amounts when the model omits 'per acre'."""
    patterns = [
        r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*(?:kg|kgs|kilograms?)",
        r"(\d+(?:\.\d+)?)(?:\s*[-–]\s*(\d+(?:\.\d+)?))?\s*(?:కి\.?గ్రా\.?|కిలోలు|కిలోల|కిలోగ్రాములు)",
    ]
    values: list[float] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            first = float(match.group(1))
            second = float(match.group(2)) if match.group(2) else first
            value = max(first, second)
            if value > threshold:
                values.append(value)
    return max(values) if values else None


def _detect_crop(text: str) -> Optional[str]:
    crop_aliases = {
        "rice": ["వరి", "paddy", "rice"],
        "cotton": ["పత్తి", "cotton"],
        "maize": ["మొక్కజొన్న", "maize", "corn"],
        "groundnut": ["వేరుశనగ", "groundnut"],
        "wheat": ["గోధుమ", "wheat"],
    }
    lowered = text.lower()
    for crop, aliases in crop_aliases.items():
        if any(alias.lower() in lowered for alias in aliases):
            return crop
    return None

def _response_near_harvest(text:str)->bool:
    harvest_keywords = [
        "కోత", "పంట కోత", "కోయడం", "harvest", "కోస్తున్నాం"
    ]
    return any(kw.lower() in text.lower() for kw in harvest_keywords)
 
def _replace_advice(response:str, matched_alias:str, icar_advice:str)->str:
    if not icar_advice:
        return response
    
    sentences = re.split(r"(?<=[.।\n])\s*", response)
    replaced = False
    new_sentences = []
    for sentence in sentences:
        if matched_alias.lower() in sentence.lower():
            new_sentences.append(icar_advice)
            replaced = True
        else:
            new_sentences.append(sentence)
 
    if not replaced:
        return response + "\n\n" + DOSAGE_WARNING_PREFIX + icar_advice
 
    return " ".join(new_sentences)

_lookup_cache :Optional[dict] = None

def _load_lookup()->Optional[dict]:
    global _lookup_cache
 
    if _lookup_cache is not None:
        return _lookup_cache
 
    if not os.path.exists(ICAR_LOOKUP_PATH):
        return None
 
    try:
        with open(ICAR_LOOKUP_PATH, "r", encoding="utf-8") as f:
            _lookup_cache = json.load(f)
        logger.info("[icar_node] loaded lookup with %d chemicals", len(_lookup_cache.get("chemicals", {})))
        return _lookup_cache
    except (json.JSONDecodeError, OSError) as e:
        logger.critical("[icar_node] failed to parse ICAR lookup: %s", e)
        return None

    
