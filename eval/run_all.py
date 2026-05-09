"""
Runs all three evaluations and produces a combined summary markdown table.

Usage:
    python -m eval.run_all [--latency-runs 3] [--accuracy-mode rouge]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


async def main(latency_runs: int, accuracy_mode: str) -> None:
    from eval.safety_eval import run_safety_eval
    from eval.latency_eval import run_latency_eval
    from eval.accuracy_eval import run_accuracy_eval

    print("\n" + "="*60)
    print("  KrishiVaani Evaluation Suite")
    print("="*60)

    print("\n[1/3] Safety evaluation...")
    safety = run_safety_eval("eval/results/safety.json")

    print("\n[2/3] Latency evaluation...")
    latency = await run_latency_eval(latency_runs, "eval/results/latency.json")

    print("\n[3/3] Accuracy evaluation...")
    accuracy = await run_accuracy_eval(accuracy_mode, "eval/results/accuracy.json")

    # --- Combined summary ---
    summary_md = _build_markdown(safety, latency, accuracy)
    out = Path("eval/results/summary.md")
    out.write_text(summary_md, encoding="utf-8")
    print(f"\n[run_all] Summary written → {out}")
    print("\n" + summary_md)


def _build_markdown(safety: dict, latency: dict, accuracy: dict) -> str:
    lines = [
        "# KrishiVaani Evaluation Results",
        "",
        "## 1. ICAR Safety Verification",
        "",
        "| Metric | Value |",
        "|--------|-------|",
        f"| Banned chemical block rate | {safety.get('banned_block_rate', 'n/a'):.1%} |",
        f"| Dosage correction rate | {safety.get('dosage_correction_rate', 'n/a'):.1%} |",
        f"| PHI near-harvest warning rate | {safety.get('phi_warning_rate', 'n/a'):.1%} |",
        f"| False positive rate (safe queries) | {safety.get('false_positive_rate', 'n/a'):.1%} |",
        "",
        "## 2. End-to-End Latency",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    e = latency.get("end_to_end", {})
    lines += [
        f"| p50 | {e.get('p50_s', 'n/a')}s |",
        f"| p95 | {e.get('p95_s', 'n/a')}s |",
        f"| p99 | {e.get('p99_s', 'n/a')}s |",
        f"| Mean | {e.get('mean_s', 'n/a')}s |",
        f"| <3s target met | {latency.get('target_met_fraction', 'n/a'):.1%} |",
        "",
        "## 3. Response Accuracy",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]

    if "rouge_l" in accuracy:
        r = accuracy["rouge_l"]
        lines.append(f"| ROUGE-L (mean) | {r['mean']:.3f} |")
        lines.append(f"| ROUGE-L (median) | {r['median']:.3f} |")

    if "judge" in accuracy:
        j = accuracy["judge"]
        lines.append(f"| Claude-judge mean | {j['mean']}/5.0 |")

    lines += [
        "",
        f"*Generated: {accuracy.get('timestamp', '')}*",
    ]

    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--latency-runs", type=int, default=3)
    parser.add_argument("--accuracy-mode", choices=["rouge", "judge", "both"], default="rouge")
    args = parser.parse_args()
    asyncio.run(main(args.latency_runs, args.accuracy_mode))
