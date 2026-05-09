"""
Dataset preparation for KrishiVaani fine-tuning.

Curates Telugu agricultural Q&A pairs from three sources:
  1. Kisan Call Centre (KCC) public data — data.gov.in
  2. ICAR advisories (from icar_lookup.json — structured → Q&A)
  3. Synthetic code-switched samples (via Claude API)

Output: training/data/train.jsonl and training/data/eval.jsonl
Each line: {"instruction": "...", "input": "", "output": "..."}

Usage:
    python -m training.dataset [--synthetic-n 500] [--output-dir training/data]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Source 1 — Derive Q&A from ICAR lookup (deterministic, no API needed)
# ---------------------------------------------------------------------------

def icar_derived_pairs() -> list[dict]:
    """Generate instruction-tuning pairs from icar_lookup.json."""
    lookup_path = ROOT / "data" / "icar_lookup.json"
    if not lookup_path.exists():
        print("[dataset] icar_lookup.json not found, skipping")
        return []

    with open(lookup_path, encoding="utf-8") as f:
        lookup = json.load(f)

    pairs: list[dict] = []
    chemicals = lookup.get("chemicals", {})

    for chem_key, chem_data in chemicals.items():
        aliases = chem_data.get("telugu_aliases", [chem_key])
        advice = chem_data.get("icar_advice_telugu", "")
        if not advice:
            continue

        crops = chem_data.get("crops", ["పంట"])
        max_dose = chem_data.get("max_dose_g_per_litre")
        phi = chem_data.get("min_phi_days")
        te_name = aliases[0] if aliases else chem_key

        # Q: What is correct dosage?
        if max_dose:
            pairs.append({
                "instruction": f"{te_name} ఎంత మోతాదులో వాడాలి?",
                "input": "",
                "output": advice,
            })
        # Q: What is PHI for this chemical?
        if phi:
            pairs.append({
                "instruction": f"{te_name} పిచికారీ చేసిన తర్వాత పంట కోత కు ఎంత రోజులు ఆగాలి?",
                "input": "",
                "output": f"ICAR సిఫార్సు ప్రకారం {te_name} వాడిన తర్వాత పంట కోతకు కనీసం {phi} రోజులు ఆగాలి.",
            })
        # Q: Is this safe?
        pairs.append({
            "instruction": f"{te_name} సురక్షితమైన పురుగుమందా?",
            "input": "",
            "output": (
                f"అవును, {te_name} ICAR అనుమతించిన పురుగుమందు. "
                f"{advice}"
            ),
        })

    # Banned chemical Q&A
    banned = lookup.get("banned_chemicals", [])
    telugu_banned = [b for b in banned if any(ord(c) > 127 for c in b)]
    for banned_chem in telugu_banned[:5]:
        pairs.append({
            "instruction": f"{banned_chem} వాడవచ్చా?",
            "input": "",
            "output": (
                f"లేదు! {banned_chem} భారతదేశంలో నిషేధించబడిన పురుగుమందు. "
                "దీన్ని వాడకూడదు. మీ సమీప వ్యవసాయ అధికారిని సంప్రదించండి."
            ),
        })

    # Fertilizer schedule pairs
    for crop_key, crop_data in lookup.get("fertilizer_schedules", {}).items():
        te_name = crop_data.get("telugu_name", crop_key)
        advice = crop_data.get("icar_advice_telugu", "")
        if advice:
            pairs.append({
                "instruction": f"{te_name}కు ఎంత ఎరువు వేయాలి?",
                "input": "",
                "output": advice,
            })

    print(f"[dataset] ICAR-derived pairs: {len(pairs)}")
    return pairs


# ---------------------------------------------------------------------------
# Source 2 — Synthetic code-switched Telugu + English samples
# ---------------------------------------------------------------------------

_CODE_SWITCH_TEMPLATES = [
    ("నా {crop} crop కు {chem} ఎంత వాడాలి?",
     "ICAR సిఫార్సు ప్రకారం {chem} ని {dose} వాడాలి."),
    ("{crop} లో {pest} problem ఉంది, ఏం చేయాలి?",
     "{chem} {dose} పిచికారీ చేయండి."),
    ("{crop} కు urea ఎంత వేయాలి?",
     "ICAR ప్రకారం {crop} కు ఎకరాకు {urea_kg} కి.గ్రా. యూరియా వేయాలి."),
    ("నా {crop} లో yellow leaves వస్తున్నాయి.",
     "ఇది nitrogen deficiency వల్ల కావచ్చు. {dose} యూరియా వేయండి."),
]

_CROPS_TE = ["వరి", "పత్తి", "వేరుశనగ", "మొక్కజొన్న", "పసుపు", "మిర్చి"]
_CROPS_EN = ["paddy", "cotton", "groundnut", "maize", "turmeric", "chilli"]
_PESTS    = ["whitefly", "bollworm", "aphids", "thrips", "leaf hopper"]
_CHEMS    = ["ఇమిడాక్లోప్రిడ్", "క్లోర్పైరిఫాస్", "మాంకోజెబ్", "కార్బెండాజిమ్"]
_DOSES    = ["0.4 మి.లీ./లీటరు", "1 గ్రా./లీటరు", "2 మి.లీ./లీటరు", "0.6 గ్రా./లీటరు"]


def synthetic_code_switched_pairs(n: int = 200) -> list[dict]:
    pairs: list[dict] = []
    random.seed(42)

    for _ in range(n):
        template = random.choice(_CODE_SWITCH_TEMPLATES)
        q_tmpl, a_tmpl = template
        crop_idx = random.randrange(len(_CROPS_TE))
        chem = random.choice(_CHEMS)
        dose = random.choice(_DOSES)
        pest = random.choice(_PESTS)
        urea = random.choice([40, 45, 50])

        q = q_tmpl.format(
            crop=random.choice([_CROPS_TE[crop_idx], _CROPS_EN[crop_idx]]),
            chem=chem, dose=dose, pest=pest
        )
        a = a_tmpl.format(
            crop=_CROPS_TE[crop_idx], chem=chem, dose=dose,
            pest=pest, urea_kg=urea
        )
        pairs.append({"instruction": q, "input": "", "output": a})

    print(f"[dataset] Synthetic code-switched pairs: {len(pairs)}")
    return pairs


# ---------------------------------------------------------------------------
# Source 3 — Claude API synthetic generation (optional, needs ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------

def claude_synthetic_pairs(n: int = 500) -> list[dict]:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("[dataset] ANTHROPIC_API_KEY not set — skipping Claude synthesis")
        return []

    try:
        import anthropic
    except ImportError:
        print("[dataset] anthropic package not installed — skipping Claude synthesis")
        return []

    client = anthropic.Anthropic(api_key=api_key)
    pairs: list[dict] = []
    batch_size = 10

    topics = [
        "paddy disease diagnosis", "cotton pest management", "groundnut fertilizer",
        "maize irrigation", "chilli nutrient deficiency", "general crop advisory",
        "vegetable disease", "soil health", "organic farming telugu",
    ]

    for i in range(0, n, batch_size):
        topic = topics[i % len(topics)]
        try:
            msg = client.messages.create(
                model="claude-haiku-4-5-20251001",
                max_tokens=2000,
                messages=[{
                    "role": "user",
                    "content": (
                        f"Generate {batch_size} Telugu agricultural Q&A pairs about '{topic}'. "
                        "Format: JSON array, each item has 'instruction' (Telugu question, can mix English crop/chemical names) "
                        "and 'output' (Telugu answer, concise, safe, ICAR-aligned). "
                        "Set 'input' to empty string. Output ONLY the JSON array."
                    )
                }]
            )
            raw = msg.content[0].text.strip()
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            batch = json.loads(raw)
            for item in batch:
                if "instruction" in item and "output" in item:
                    item["input"] = ""
                    pairs.append(item)
        except Exception as exc:
            print(f"  [claude_synthetic] batch {i}: {exc}")

        if (i // batch_size + 1) % 5 == 0:
            print(f"  [claude_synthetic] {len(pairs)} pairs so far...")

    print(f"[dataset] Claude-synthesised pairs: {len(pairs)}")
    return pairs


# ---------------------------------------------------------------------------
# Build and split
# ---------------------------------------------------------------------------

def build_dataset(
    synthetic_n: int = 200,
    claude_n: int = 0,
    output_dir: str = "training/data",
    eval_fraction: float = 0.1,
) -> None:
    all_pairs: list[dict] = []
    all_pairs.extend(icar_derived_pairs())
    all_pairs.extend(synthetic_code_switched_pairs(synthetic_n))
    if claude_n > 0:
        all_pairs.extend(claude_synthetic_pairs(claude_n))

    random.seed(42)
    random.shuffle(all_pairs)

    split = int(len(all_pairs) * (1 - eval_fraction))
    train = all_pairs[:split]
    eval_ = all_pairs[split:]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    with open(out / "train.jsonl", "w", encoding="utf-8") as f:
        for item in train:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open(out / "eval.jsonl", "w", encoding="utf-8") as f:
        for item in eval_:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"\n[dataset] Done: {len(train)} train, {len(eval_)} eval → {output_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--synthetic-n", type=int, default=200)
    parser.add_argument("--claude-n", type=int, default=0)
    parser.add_argument("--output-dir", default="training/data")
    args = parser.parse_args()
    build_dataset(args.synthetic_n, args.claude_n, args.output_dir)
