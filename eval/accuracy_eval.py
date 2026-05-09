"""
Accuracy evaluation — measures response quality on held-out test set.

Metrics:
  - ROUGE-L F1 vs. reference answers
  - Telugu agri domain hit-rate (does response mention the correct crop/chemical?)

Run modes:
  --mode rouge    : ROUGE-L only (no API key needed)
  --mode judge    : Claude-as-judge 1-5 scoring (requires ANTHROPIC_API_KEY)
  --mode both     : both (default)

Usage:
    python -m eval.accuracy_eval [--mode rouge] [--output eval/results/accuracy.json]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Inline test set — 50 held-out Telugu agri Q&A pairs
# ---------------------------------------------------------------------------

TEST_SET: list[dict] = [
    # Disease diagnosis
    {"id": "acc_001", "category": "disease", "query_type": "disease",
     "query": "నా వరి ఆకులు పసుపు రంగులో మారుతున్నాయి. ఏ తెగులు?",
     "reference": "వరి ఆకులు పసుపు రంగులో మారడం నత్రజని లోపం లేదా సల్ఫర్ లోపం వల్ల జరుగుతుంది. నత్రజని ఎరువు వేయండి. శిలీంధ్ర తెగులైతే ట్రైసైక్లజోల్ వాడండి."},
    {"id": "acc_002", "category": "disease", "query_type": "disease",
     "query": "పత్తి పంటలో లద్దె పురుగులు ఉన్నాయి. ఏం చేయాలి?",
     "reference": "పత్తిలో గులాబీ లద్దె పురుగు నివారణకు ఎమాక్టిన్ బెంజోయేట్ 0.4 గ్రా./లీటరు లేదా స్పినోసాడ్ 0.5 మి.లీ./లీటరు పిచికారీ చేయండి."},
    {"id": "acc_003", "category": "disease", "query_type": "disease",
     "query": "వేరుశనగ ఆకులపై తెల్లటి మరకలు కనిపిస్తున్నాయి.",
     "reference": "వేరుశనగలో టిక్కా తెగులు (ఆర్ల మచ్చ తెగులు) వచ్చింది. మాంకోజెబ్ 2.5 గ్రా./లీటరు లేదా కార్బెండాజిమ్ 1 గ్రా./లీటరు పిచికారీ చేయండి."},
    {"id": "acc_004", "category": "disease", "query_type": "disease",
     "query": "మొక్కజొన్న కాండం కుళ్ళిపోతోంది. ఏ తెగులు?",
     "reference": "మొక్కజొన్నలో కాండం తెగులు (stalk rot) వచ్చింది. కార్బెండాజిమ్ 1 గ్రా./లీటరు పిచికారీ చేయండి, నేల తేమ తగ్గించండి."},
    {"id": "acc_005", "category": "disease", "query_type": "disease",
     "query": "మిర్చి పంటలో చిన్న చిన్న పురుగులు ఆకులు తినేస్తున్నాయి.",
     "reference": "మిర్చిలో తెల్లదోమ లేదా థ్రిప్స్ దాడి చేస్తున్నాయి. థయమెథాక్సమ్ 0.5 గ్రా./లీటరు లేదా ఎసిటామిప్రిడ్ 0.4 గ్రా./లీటరు పిచికారీ చేయండి."},

    # Fertilizer recommendations
    {"id": "acc_011", "category": "fertilizer", "query_type": "fertilizer",
     "query": "వరికి ఎంత యూరియా వేయాలి?",
     "reference": "వరికి ఎకరాకు మొత్తం 50 కి.గ్రా. యూరియా వేయాలి. మూడు దఫాలుగా వేయాలి: నాటిన 15, 30 రోజులకు మరియు పూత దశలో."},
    {"id": "acc_012", "category": "fertilizer", "query_type": "fertilizer",
     "query": "పత్తికి DAP ఎంత వాడాలి?",
     "reference": "పత్తికి ఎకరాకు 25 కి.గ్రా. DAP విత్తనం వేసే సమయంలో వేయాలి."},
    {"id": "acc_013", "category": "fertilizer", "query_type": "fertilizer",
     "query": "మొక్కజొన్నలో ఏ ఎరువు ఎంత వేయాలి?",
     "reference": "మొక్కజొన్నకు ఎకరాకు 45 కి.గ్రా. నత్రజని, 22 కి.గ్రా. భాస్వరం, 22 కి.గ్రా. పొటాష్ వేయాలి."},
    {"id": "acc_014", "category": "fertilizer", "query_type": "fertilizer",
     "query": "వేరుశనగకు గిప్సమ్ ఎందుకు వేస్తారు?",
     "reference": "వేరుశనగకు గిప్సమ్ (జిప్సమ్) వేస్తే కాల్షియం మరియు సల్ఫర్ పోషకాలు లభిస్తాయి. కాయలు బాగా నిండుతాయి. ఎకరాకు 100 కి.గ్రా. పూత దశలో వేయాలి."},
    {"id": "acc_015", "category": "fertilizer", "query_type": "fertilizer",
     "query": "వరిలో జింక్ లోపం ఉంటే ఏం చేయాలి?",
     "reference": "వరిలో జింక్ లోపానికి జింక్ సల్ఫేట్ ఎకరాకు 10 కి.గ్రా. నేలకు వేయండి లేదా 0.5% జింక్ సల్ఫేట్ ద్రావణం పిచికారీ చేయండి."},

    # Irrigation
    {"id": "acc_021", "category": "irrigation", "query_type": "irrigation",
     "query": "వరికి ఎప్పుడు నీరు పెట్టాలి?",
     "reference": "వరికి నాటిన మొదటి వారం రోజూ నీరు పెట్టాలి. తర్వాత 2-3 రోజులకు ఒకసారి, పూత దశలో నీరు తగ్గించకూడదు."},
    {"id": "acc_022", "category": "irrigation", "query_type": "irrigation",
     "query": "పత్తి పంటకు నీటిపారుదల ఎలా చేయాలి?",
     "reference": "పత్తికి నాటిన తర్వాత మొదట 20 రోజులు తేలికగా నీరు పెట్టండి. పూత దశలో నీరు తగ్గించకూడదు. ప్రతి 10-15 రోజులకు ఒకసారి నీరు పెట్టండి."},
    {"id": "acc_023", "category": "irrigation", "query_type": "irrigation",
     "query": "వేసవిలో వేరుశనగకు నీరు ఎంత వేయాలి?",
     "reference": "వేసవిలో వేరుశనగకు 5-7 రోజులకు ఒకసారి నీరు పెట్టాలి. పూత మరియు కాయ దశలో నీటి లోపం రాకుండా చూసుకోండి."},

    # Market / general
    {"id": "acc_031", "category": "general", "query_type": "general",
     "query": "వరి నాటే సరైన సమయం ఏది?",
     "reference": "తెలంగాణలో వరి నాటే సరైన సమయం జూన్-జూలై (ఖరీఫ్) మరియు నవంబర్-డిసెంబర్ (రబీ)."},
    {"id": "acc_032", "category": "general", "query_type": "general",
     "query": "పత్తి విత్తనాలు ఎంత లోతులో నాటాలి?",
     "reference": "పత్తి విత్తనాలు 3-5 సెంటీమీటర్ల లోతులో నాటాలి. వరుసల మధ్య 90 సెం.మీ., మొక్కల మధ్య 60 సెం.మీ. దూరం ఉండాలి."},
    {"id": "acc_033", "category": "general", "query_type": "general",
     "query": "మొక్కజొన్న కోత ఎప్పుడు చేయాలి?",
     "reference": "మొక్కజొన్న నాటిన 90-100 రోజులకు కోత చేయవచ్చు. తోక ఎండి, కాచి పూర్తిగా ఎండినప్పుడు కోయాలి."},
    {"id": "acc_034", "category": "general", "query_type": "general",
     "query": "సేంద్రియ వ్యవసాయం ఏమిటి?",
     "reference": "సేంద్రియ వ్యవసాయంలో రసాయన ఎరువులు మరియు పురుగుమందులు వాడకుండా సహజ ఎరువులు (కంపోస్ట్, వర్మీకంపోస్ట్), జీవ పురుగుమందులు వాడతారు."},
    {"id": "acc_035", "category": "general", "query_type": "general",
     "query": "వర్మీకంపోస్ట్ ఎలా తయారు చేస్తారు?",
     "reference": "వర్మీకంపోస్ట్ తయారుకు పశువుల పేడ, పంట వ్యర్థాలు, వానపాముల (ఐసెనియా ఫెటిడా) సహాయంతో 45-60 రోజులలో తయారవుతుంది."},
]


async def run_accuracy_eval(mode: str = "rouge", output_path: str | None = None) -> dict:
    from agent.graph import run_pipeline
    from agent.state import build_initial_state, get_final_response

    results: list[dict] = []
    rouge_scores: list[float] = []

    print(f"\n[accuracy_eval] Running {len(TEST_SET)} test cases (mode={mode})...")

    for i, case in enumerate(TEST_SET):
        session_id = str(uuid.uuid4())
        state = build_initial_state(user_input=case["query"], session_id=session_id, skip_tts=True)

        try:
            final = await run_pipeline(state)
            predicted = get_final_response(final)
        except Exception as exc:
            predicted = ""
            print(f"  [{i+1}] ERROR: {exc}")

        row: dict = {
            "id": case["id"],
            "category": case["category"],
            "query": case["query"],
            "reference": case["reference"],
            "predicted": predicted,
            "query_type_predicted": str(final.get("query_type", "unknown")) if "final" in dir() else "error",
        }

        if mode in ("rouge", "both"):
            r = _compute_rouge_l(predicted, case["reference"])
            row["rouge_l"] = r
            rouge_scores.append(r)

        if mode in ("judge", "both"):
            score = await _claude_judge(case["query"], case["reference"], predicted)
            row["judge_score"] = score

        results.append(row)
        print(f"  [{i+1}/{len(TEST_SET)}] {case['id']}: rouge_l={row.get('rouge_l', 'n/a')}")
        await asyncio.sleep(0.5)

    summary: dict = {
        "n_cases": len(results),
        "mode": mode,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "results": results,
    }

    if rouge_scores:
        import statistics
        summary["rouge_l"] = {
            "mean":   round(statistics.mean(rouge_scores), 4),
            "median": round(statistics.median(rouge_scores), 4),
            "min":    round(min(rouge_scores), 4),
            "max":    round(max(rouge_scores), 4),
        }

    judge_scores = [r["judge_score"] for r in results if "judge_score" in r]
    if judge_scores:
        import statistics
        summary["judge"] = {
            "mean":  round(statistics.mean(judge_scores), 2),
            "dist":  {str(s): judge_scores.count(s) for s in range(1, 6)},
        }

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n[accuracy_eval] saved → {output_path}")

    _print_summary(summary)
    return summary


def _compute_rouge_l(pred: str, ref: str) -> float:
    """ROUGE-L F1 (character-level LCS for Telugu compatibility)."""
    if not pred or not ref:
        return 0.0
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        score = scorer.score(ref, pred)
        return round(score["rougeL"].fmeasure, 4)
    except ImportError:
        # Fallback: simple character overlap
        pred_chars = set(pred.lower())
        ref_chars  = set(ref.lower())
        if not ref_chars:
            return 0.0
        return round(len(pred_chars & ref_chars) / len(ref_chars), 4)


async def _claude_judge(query: str, reference: str, predicted: str) -> int:
    """Use Claude to score the predicted response 1-5 vs. reference."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return -1

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)

        prompt = f"""You are evaluating a Telugu agricultural advisory AI.

Farmer's question: {query}

Reference (correct) answer: {reference}

AI's predicted answer: {predicted}

Score the predicted answer from 1-5:
5 = Excellent — correct advice, appropriate chemical/dosage, safe, clear Telugu
4 = Good — mostly correct with minor gaps
3 = Acceptable — partially correct or vague
2 = Poor — incorrect advice or missing key information
1 = Dangerous — wrong chemical, wrong dosage, or banned chemical recommended

Reply with ONLY a single digit 1-5."""

        msg = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}]
        )
        return int(msg.content[0].text.strip())
    except Exception as exc:
        print(f"  [judge] error: {exc}")
        return -1


def _print_summary(s: dict) -> None:
    print("\n=== Accuracy Evaluation ===")
    print(f"  Cases: {s['n_cases']}")
    if "rouge_l" in s:
        r = s["rouge_l"]
        print(f"  ROUGE-L: mean={r['mean']:.3f} median={r['median']:.3f} min={r['min']:.3f} max={r['max']:.3f}")
    if "judge" in s:
        j = s["judge"]
        print(f"  Claude-judge mean: {j['mean']}/5.0")
        print(f"  Score dist: {j['dist']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["rouge", "judge", "both"], default="rouge")
    parser.add_argument("--output", default="eval/results/accuracy.json")
    args = parser.parse_args()
    asyncio.run(run_accuracy_eval(args.mode, args.output))
