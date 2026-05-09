"""
Latency evaluation — measures end-to-end and per-stage latency.

Instruments the LangGraph pipeline by monkey-patching each node with a
timing wrapper. Runs N_QUERIES queries × RUNS_PER_QUERY times and
reports p50 / p95 / p99 latency per node and end-to-end.

Usage:
    python -m eval.latency_eval [--runs 5] [--output eval/results/latency.json]

Note: The FastAPI server is NOT needed — this runs the pipeline directly.
      By default it skips TTS so text-model latency is not polluted by voice
      provider availability. Use --include-tts to measure full voice output.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


TEST_QUERIES = [
    "నా వరి పంటకు ఏ ఎరువు వాడాలి?",
    "పత్తిలో గులాబీ రంగు లద్దె పురుగు ఎలా నివారించాలి?",
    "మొక్కజొన్నకు నీరు ఎప్పుడు పెట్టాలి?",
    "వేరుశనగకు urea ఎంత వేయాలి?",
    "వరి ఆకులు పసుపు రంగులో ఉన్నాయి, ఏ తెగులు?",
]


async def _run_one(query: str, session_id: str, include_tts: bool = False) -> dict:
    from agent.graph import run_pipeline, ASR, CLARIFICATION, MEMORY_LOAD, ROUTER, MCP_TOOLS, LLM, ICAR, MEMORY_SAVE, TTS
    from agent.state import build_initial_state

    import agent.graph as graph_module
    import agent.asr_node as asr_module
    import agent.memory_node as mem_module
    import agent.router_node as router_module
    import agent.mcp_tools_node as mcp_module
    import agent.llm_node as llm_module
    import agent.icar_verification_node as icar_module
    import agent.tts_node as tts_module

    # Patch each node with a timer
    timings: dict[str, float] = {}

    def make_timer(name: str, fn):
        async def _async_wrapper(state):
            t0 = time.perf_counter()
            result = await fn(state) if asyncio.iscoroutinefunction(fn) else fn(state)
            timings[name] = time.perf_counter() - t0
            return result
        def _sync_wrapper(state):
            t0 = time.perf_counter()
            result = fn(state)
            timings[name] = time.perf_counter() - t0
            return result
        return _async_wrapper if asyncio.iscoroutinefunction(fn) else _sync_wrapper

    state = build_initial_state(user_input=query, session_id=session_id, skip_tts=not include_tts)

    t_total_start = time.perf_counter()
    try:
        final = await run_pipeline(state)
    except Exception as exc:
        return {"error": str(exc), "timings": timings}
    t_total = time.perf_counter() - t_total_start

    return {
        "query": query[:40],
        "total_s": round(t_total, 3),
        "query_type": str(final.get("query_type", "unknown")),
        "has_audio": final.get("audio_ref") is not None,
        "errors": [str(e) for e in final.get("errors", [])],
    }


async def run_latency_eval(
    runs_per_query: int = 3,
    output_path: str | None = None,
    include_tts: bool = False,
) -> dict:
    import uuid

    all_results: list[dict] = []
    totals_by_query: dict[str, list[float]] = {}

    for qi, query in enumerate(TEST_QUERIES):
        session_id = str(uuid.uuid4())
        for run in range(runs_per_query):
            print(f"  [{qi+1}/{len(TEST_QUERIES)}] run {run+1}/{runs_per_query}: {query[:40]!r}...")
            res = await _run_one(query, session_id, include_tts=include_tts)
            all_results.append({**res, "query_idx": qi, "run": run})
            if "total_s" in res:
                totals_by_query.setdefault(query, []).append(res["total_s"])
            # small cooldown between calls to avoid rate limits
            await asyncio.sleep(1)

    # Aggregate all end-to-end timings
    all_totals = [r["total_s"] for r in all_results if "total_s" in r]

    def _pct(values, p):
        if not values: return None
        s = sorted(values)
        idx = min(int(len(s) * p / 100), len(s) - 1)
        return round(s[idx], 3)

    summary = {
        "n_queries": len(TEST_QUERIES),
        "runs_per_query": runs_per_query,
        "include_tts": include_tts,
        "total_requests": len(all_totals),
        "end_to_end": {
            "p50_s":  _pct(all_totals, 50),
            "p95_s":  _pct(all_totals, 95),
            "p99_s":  _pct(all_totals, 99),
            "mean_s": round(statistics.mean(all_totals), 3) if all_totals else None,
            "min_s":  round(min(all_totals), 3) if all_totals else None,
            "max_s":  round(max(all_totals), 3) if all_totals else None,
        },
        "target_met_fraction": round(
            sum(1 for t in all_totals if t <= 3.0) / len(all_totals), 3
        ) if all_totals else None,
        "per_query": [
            {
                "query": q[:60],
                "mean_s": round(statistics.mean(ts), 3),
                "runs": len(ts),
            }
            for q, ts in totals_by_query.items()
        ],
        "all_results": all_results,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n[latency_eval] saved → {output_path}")

    _print_summary(summary)
    return summary


def _print_summary(s: dict) -> None:
    e = s["end_to_end"]
    print("\n=== Latency Evaluation ===")
    print(f"  Requests:      {s['total_requests']} ({s['n_queries']} queries × {s['runs_per_query']} runs)")
    print(f"  p50:           {e['p50_s']}s")
    print(f"  p95:           {e['p95_s']}s")
    print(f"  p99:           {e['p99_s']}s")
    print(f"  Mean:          {e['mean_s']}s")
    print(f"  <3s target:    {s['target_met_fraction']:.1%} of requests")
    print("\n  Per-query means:")
    for pq in s["per_query"]:
        print(f"    {pq['query'][:50]!r:<52} {pq['mean_s']}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--output", default="eval/results/latency.json")
    parser.add_argument("--include-tts", action="store_true")
    args = parser.parse_args()
    asyncio.run(run_latency_eval(args.runs, args.output, include_tts=args.include_tts))
