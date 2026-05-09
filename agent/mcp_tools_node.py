from __future__ import annotations

import json
import logging
import os
from typing import Optional

import httpx

from agent.state import AgentState, QueryType
from config import config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# District → lat/lon lookup (loaded once)
# ---------------------------------------------------------------------------

_DISTRICT_COORDS: dict[str, tuple[float, float]] = {}

def _load_district_coords() -> dict[str, tuple[float, float]]:
    global _DISTRICT_COORDS
    if _DISTRICT_COORDS:
        return _DISTRICT_COORDS
    path = "data/telangana_districts.json"
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            raw: dict = json.load(f)
        _DISTRICT_COORDS = {k.lower(): (v["lat"], v["lon"]) for k, v in raw.items()}
    return _DISTRICT_COORDS


# ---------------------------------------------------------------------------
# Weather tool — OpenWeatherMap current + 3-day forecast
# ---------------------------------------------------------------------------

async def fetch_weather(district: str) -> Optional[dict]:
    if not config.openweather_api_key:
        logger.warning("[mcp_tools] OPENWEATHER_API_KEY not set")
        return None

    coords = _load_district_coords()
    district_clean = district.strip().lower()
    lat_lon = coords.get(district_clean)

    if lat_lon is None:
        # Default to Hyderabad if district not found
        lat_lon = (17.385, 78.4867)
        logger.info("[mcp_tools] district %r not in lookup, using Hyderabad", district)

    lat, lon = lat_lon

    try:
        async with httpx.AsyncClient(timeout=config.mcp_timeout_seconds) as client:
            resp = await client.get(
                "https://api.openweathermap.org/data/2.5/forecast",
                params={
                    "lat": lat,
                    "lon": lon,
                    "appid": config.openweather_api_key,
                    "units": "metric",
                    "cnt": 8,  # 24 hours in 3-hour slots
                    "lang": "en",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        current = data["list"][0]
        temp = current["main"]["temp"]
        humidity = current["main"]["humidity"]
        rain_mm = current.get("rain", {}).get("3h", 0.0)
        desc = current["weather"][0]["description"]

        # Simple 3-day summary
        forecast = []
        seen_days: set[str] = set()
        for item in data["list"]:
            day = item["dt_txt"][:10]
            if day not in seen_days:
                seen_days.add(day)
                forecast.append({
                    "date": day,
                    "temp_max": item["main"]["temp_max"],
                    "temp_min": item["main"]["temp_min"],
                    "desc": item["weather"][0]["description"],
                    "rain_mm": item.get("rain", {}).get("3h", 0.0),
                })
            if len(forecast) == 3:
                break

        result = {
            "tool": "weather",
            "district": district,
            "temp_c": round(temp, 1),
            "humidity_pct": humidity,
            "rain_mm_3h": round(rain_mm, 1),
            "description": desc,
            "forecast_3day": forecast,
        }
        logger.info("[mcp_tools] weather fetched district=%s temp=%.1f°C", district, temp)
        return result

    except httpx.HTTPError as exc:
        logger.error("[mcp_tools] weather HTTP error: %s", exc)
        return None
    except Exception as exc:
        logger.exception("[mcp_tools] weather unexpected error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Mandi price tool — data.gov.in Agmarknet
# ---------------------------------------------------------------------------

_COMMODITY_MAP: dict[str, str] = {
    "paddy": "Paddy(Dhan)(Common)",
    "వరి": "Paddy(Dhan)(Common)",
    "rice": "Rice",
    "బియ్యం": "Rice",
    "maize": "Maize",
    "మొక్కజొన్న": "Maize",
    "cotton": "Cotton",
    "పత్తి": "Cotton",
    "groundnut": "Groundnut",
    "వేరుశనగ": "Groundnut",
    "soybean": "Soyabean",
    "సోయా": "Soyabean",
    "turmeric": "Turmeric",
    "పసుపు": "Turmeric",
    "chilli": "Dry Chillies",
    "మిరప": "Dry Chillies",
}

AGMARKNET_RESOURCE_ID = "9ef84268-d588-465a-a308-a864a43d0070"

async def fetch_mandi_price(commodity_raw: str, state_filter: str = "Telangana") -> Optional[dict]:
    if not config.agmarknet_api_key:
        logger.warning("[mcp_tools] AGMARKNET_API_KEY not set")
        return None

    commodity = _COMMODITY_MAP.get(commodity_raw.strip().lower(), commodity_raw)

    try:
        async with httpx.AsyncClient(timeout=config.mcp_timeout_seconds) as client:
            resp = await client.get(
                f"https://api.data.gov.in/resource/{AGMARKNET_RESOURCE_ID}",
                params={
                    "api-key": config.agmarknet_api_key,
                    "format": "json",
                    "filters[state]": state_filter,
                    "filters[commodity]": commodity,
                    "limit": 5,
                    "sort[arrival_date]": "desc",
                },
            )
            resp.raise_for_status()
            data = resp.json()

        records = data.get("records", [])
        if not records:
            logger.info("[mcp_tools] no mandi records for %s in %s", commodity, state_filter)
            return None

        latest = records[0]
        result = {
            "tool": "mandi_price",
            "commodity": commodity,
            "market": latest.get("market", ""),
            "district": latest.get("district", ""),
            "modal_price": latest.get("modal_price", ""),
            "min_price": latest.get("min_price", ""),
            "max_price": latest.get("max_price", ""),
            "date": latest.get("arrival_date", ""),
            "unit": "₹/quintal",
            "recent_markets": [
                {
                    "market": r.get("market", ""),
                    "modal_price": r.get("modal_price", ""),
                    "date": r.get("arrival_date", ""),
                }
                for r in records[:3]
            ],
        }
        logger.info("[mcp_tools] mandi fetched commodity=%s price=%s", commodity, latest.get("modal_price"))
        return result

    except httpx.HTTPError as exc:
        logger.error("[mcp_tools] mandi HTTP error: %s", exc)
        return None
    except Exception as exc:
        logger.exception("[mcp_tools] mandi unexpected error: %s", exc)
        return None


# ---------------------------------------------------------------------------
# LangGraph node
# ---------------------------------------------------------------------------

# Simple keyword extractor — picks the first matching district / commodity
_DISTRICTS = [
    "hyderabad", "warangal", "nizamabad", "karimnagar", "khammam", "nalgonda",
    "adilabad", "rangareddy", "mahbubnagar", "medak", "siddipet", "suryapet",
    "హైదరాబాద్", "వరంగల్", "నిజామాబాద్", "కరీంనగర్", "ఖమ్మం",
]
_COMMODITIES = list(_COMMODITY_MAP.keys())


def _extract_district(text: str) -> str:
    tl = text.lower()
    for d in _DISTRICTS:
        if d in tl:
            return d
    return "hyderabad"  # sensible default for Telangana


def _extract_commodity(text: str) -> str:
    tl = text.lower()
    for c in _COMMODITIES:
        if c in tl:
            return c
    return "Paddy(Dhan)(Common)"  # most common Telangana crop


async def mcp_tools_node(state: AgentState) -> AgentState:
    query_type = state.get("query_type", QueryType.GENERAL)
    user_input = state.get("user_input", "")

    if not config.mcp_enabled:
        return state

    tool_result: Optional[dict] = None
    tool_error: Optional[str] = None

    if query_type == QueryType.WEATHER:
        district = _extract_district(user_input)
        tool_result = await fetch_weather(district)
        if tool_result is None:
            tool_error = "weather_unavailable"

    elif query_type == QueryType.MARKET:
        commodity = _extract_commodity(user_input)
        tool_result = await fetch_mandi_price(commodity)
        if tool_result is None:
            tool_error = "mandi_unavailable"

    return {
        **state,
        "mcp_tool_result": tool_result,
        "mcp_tool_error": tool_error,
    }
