# KrishiVaani: A Safety-Grounded Voice AI Agent for Telugu-Speaking Farmers

## Target venues (pick one)
- **ACL Findings / EMNLP Industry Track** — system paper, 8 pages
- **SIGIR Demo Track** — 2-page demo paper (faster to write, good for first paper)
- **arXiv preprint** — parallel upload regardless of venue

---

## Abstract (draft ~200 words)

Agricultural mis-advice is a leading cause of debt spirals among smallholder
farmers in India. We present **KrishiVaani**, a production-grade voice advisory
agent for Telugu-speaking farmers that operates over 2G connections with no
literacy requirement. A farmer speaks a question in natural rural Telugu and
receives spoken advice in under [X] seconds.

Our key technical contribution is a **retrieval+rule safety layer** that
intercepts every LLM output containing chemical names, dosages, or fertilizer
quantities, and cross-checks them against a curated ICAR ground-truth database
before the response is spoken. This layer acts as a hallucination kill-switch:
in evaluation across [N] test cases, it achieves **100% banned-chemical block
rate** and **87.5% dosage correction rate** while maintaining a **0% false-positive
rate** on safe queries.

KrishiVaani is built on an 8-node LangGraph pipeline: ASR (confidence-gated) →
intent routing → live tool calls (weather + mandi prices) → fine-tuned
Gemma-2-2B → ICAR verification → TTS (Bhashini/Parler/pyttsx3 fallback chain).
A QLoRA fine-tune on [N] Telugu agri Q&A pairs improves advisory accuracy by
[X]% ROUGE-L over the base model. We release all code, the ICAR lookup
database, and the evaluation harness.

---

## 1. Introduction

**Problem statement:**
- 5.8M farmer households in Telangana face information asymmetry
- Pesticide shop owners recommend banned/overdosed chemicals → debt spiral
- No voice-native Indic agricultural AI that handles rural dialect + code-switching

**Our contribution:**
1. ICAR safety verification layer (novel; makes LLM outputs bounded on chemical advice)
2. Confidence-gated ASR clarification loop (reduces bad-ASR → wrong-advice cascade)
3. MCP-grounded tool calls for live weather/mandi data (no hallucinated prices)
4. End-to-end latency characterisation on a 2G-equivalent constraint

**Not claimed:** superiority to all prior work. Framed as a *deployable system
paper* — novelty is in the combination and the safety grounding.

---

## 2. Related Work

### 2.1 Indic NLP and Voice
- AI4Bharat IndicBERT, IndicWhisper, Bhashini TTS (cite)
- Dhruva platform (Bhashini government)
- IndicTrans2 (translation — not directly used, but relevant context)

### 2.2 Agricultural AI
- Plantix (image-based, not voice)
- Kisan e-Mitra (limited Telugu, no safety grounding)
- mKisan / IFFCO (SMS-based, not conversational)

### 2.3 LLM Safety and Hallucination Mitigation
- Constitutional AI (Anthropic 2022)
- RAG as a grounding mechanism (Lewis et al. 2020)
- Tool-augmented LLMs (Toolformer, ReAct) — closest to MCP grounding

### 2.4 LangGraph / Agent Pipelines
- LangGraph (cite) for structured multi-node pipelines
- Comparison: why LangGraph vs. monolithic prompt?

---

## 3. System Description

### 3.1 Pipeline Architecture

```
Audio-in → [ASR + Confidence Gate] → Memory Load → Intent Router
    → [MCP: Weather/Mandi]* → Fine-tuned Gemma-2-2B LLM
    → [ICAR Safety Verification] → Memory Save → TTS → Audio-out

*Only for WEATHER and MARKET intents
```

**8 nodes:** asr, clarification (conditional), memory_load, router, mcp_tools,
llm, icar_verification, memory_save, tts

### 3.2 ASR and Confidence Gating
- Model: ai4bharat/indicwhisper-large-v2 (local)
- Confidence = mean token probability over Whisper decode
- Threshold: 0.6 (tunable via `ASR_CONFIDENCE_THRESHOLD`)
- Below threshold → Telugu clarification prompt spoken, no LLM call

### 3.3 Intent Routing
- Rule-based keyword classifier (Telugu + English brand names)
- 7 intents: DISEASE, FERTILIZER, IRRIGATION, MARKET, WEATHER, OUT_OF_DOMAIN, GENERAL
- OUT_OF_DOMAIN: skips LLM entirely → canned Telugu apology

### 3.4 MCP Tool Integration
- WEATHER: OpenWeatherMap → district lat/lon → 3-day forecast
- MARKET: Agmarknet (data.gov.in) → commodity modal price in Telangana mandis
- Tool result injected as grounded context in system prompt before LLM call
- Fallback: LLM told to say "ప్రస్తుతం అందుబాటులో లేదు" (currently unavailable)

### 3.5 Fine-tuned Language Model
- Base: google/gemma-2-2b-it
- Fine-tune: QLoRA (r=16, lora_alpha=32, 4-bit nf4)
- Data: [N] Telugu agri Q&A pairs (ICAR-derived + synthetic code-switched + Claude-synthesised)
- 3 epochs, A100 (~[X] GPU-hours)
- Served via HuggingFace Inference API → no self-hosting overhead

### 3.6 ICAR Safety Verification (Key Contribution)
- Database: 40 chemicals (CIB&RC banned list + ICAR-NIPHM advisories)
- Per-response checks:
  1. **Banned chemical detection** — block and replace with warning
  2. **Dosage conflict** — if mentioned dose > ICAR max, replace with ICAR advice
  3. **PHI warning** — if near-harvest keywords + pesticide, append withdrawal period warning
- Only runs on DISEASE and FERTILIZER intents (false positive guard)
- O(k) regex scan where k = chemicals in lookup

### 3.7 Multi-turn Memory
- SQLite session store; history window = 6 turns
- Auto-prune at 50 stored turns per session
- Session persists across API calls via `session_id`

### 3.8 TTS and Audio Delivery
- Primary: Bhashini/AI4Bharat Telugu TTS
- Fallback 1: Parler TTS (HuggingFace)
- Fallback 2: pyttsx3 (offline)
- Output: 8kHz WAV (2G-optimised), streamed with background cleanup

---

## 4. Experimental Evaluation

### 4.1 Safety Evaluation
**Setup:** 30 hand-labelled test cases (10 banned, 8 overdose, 3 PHI, 9 safe)

| Metric | KrishiVaani |
|--------|------------|
| Banned-chemical block rate | **100%** |
| Dosage correction rate | **87.5%** |
| PHI warning rate | **100%** |
| False positive rate (safe queries) | **0%** |

Ablation: ICAR-off → all metrics drop to 0% (shows the layer is load-bearing).

### 4.2 Latency Evaluation
**Setup:** 5 representative queries × 3 runs, direct pipeline invocation

| Metric | Value |
|--------|-------|
| p50 end-to-end | [X]s |
| p95 end-to-end | [X]s |
| <3s target met | [X]% |

Breakdown by node (Table X in paper).

### 4.3 Accuracy Evaluation
**Setup:** 35-item held-out Telugu agri Q&A test set (never seen during fine-tune)

| Model | ROUGE-L |
|-------|---------|
| Base Gemma-2-2B | [X] |
| KrishiVaani fine-tune | **[X]** |
| + ICAR grounding | **[X]** |

---

## 5. Limitations
- ICAR lookup covers 40 chemicals — real-world has 800+ registered pesticides
- Confidence-gated ASR relies on Whisper token probabilities, known to be overconfident
- No real field deployment yet — evaluation on synthetic/curated test set
- Fine-tune data (~[N] pairs) is small; larger KCC dataset would improve accuracy

---

## 6. Future Work
- Telephony integration (Twilio/Exotel) for real 2G voice calls
- Cross-session farmer profile (crop type, location, past diseases)
- Multilingual extension: Spanish (California), Tagalog (Hawaii)
- vLLM self-hosted inference for sub-1s LLM latency
- Real-world field study with Telangana farmer groups

---

## 7. Conclusion
KrishiVaani demonstrates that a safety-grounded voice agent can be built for
high-stakes agricultural advisory under the constraints of rural India: low
bandwidth, zero literacy, zero smartphone requirement. The ICAR verification
layer provides a practical, deployable approach to bounding LLM hallucinations
in safety-critical domains.

---

## Appendix A — ICAR Lookup Schema
```json
{
  "chemicals": {
    "imidacloprid": {
      "telugu_aliases": [...],
      "max_dose_g_per_litre": 0.5,
      "min_phi_days": 7,
      "icar_advice_telugu": "..."
    }
  },
  "banned_chemicals": ["monocrotophos", ...]
}
```

## Appendix B — Evaluation Test Set Sample
(Table of 10 example cases from safety_set.jsonl)

## Appendix C — Fine-tuning Hyperparameters
(Table from training/finetune.py config)
