# 09 — What We Have Built So Far (as of 6 Dec 2026)

A record of everything built for Wide Angle up to today, 11 days before the 17 Dec
semi-finals. The other docs go deeper on each part; this one is the overview.

## In one paragraph

Wide Angle is now a working prototype. A Python engine screens a 48,368-deal synthetic v6
benchmark across varied population profiles and raises ranked flags for risky patterns across
advisors, stores, customer segments and months.
A FastAPI backend serves the results. A T1-style web app shows them: a home page with an AI-written
digest, a risk queue, a heatmap, case pages with a one-click compliance brief, and a decision log.
An AI assistant answers questions in text or by voice. It can only use numbers it fetched through
read-only tools, and every number in its answers is checked against the data. It runs on free
Groq and Gemini tiers with automatic fallback and an answer cache for the demo.

## Timeline

| Step | What was done |
|---|---|
| Understanding | Read the deck, notebook and data; wrote docs 01–05 (overview, data, engine, gaps, chatbot plan). |
| LLM choice | Claude API ruled out on cost; chose Groq + Gemini free tiers (doc 05). |
| Phase 1: Engine | Notebook turned into the tested `wideangle/` package with one flags table and stricter, entity-level evaluation. |
| Phase 2: Backend | FastAPI API, SQLite decision log, and the chatbot tools. |
| Phase 3: Web UI | React app in a T1-style dark shell. |
| Phase 4: Chatbot | LLM client with fallback, tool loop, streaming, grounding check, confirmation for decisions. |
| Provider fixes | Gemini key, thought-signature and fallback issues fixed; both providers verified. |
| Latency | Answer cache, pre-demo warm-up, no SDK retries, low reasoning effort: 2–6 s live, ~0.3 s cached. |
| Everyday questions | Added overview, ranking and profile tools ("how many stores?", "who's highest?", "tell me about advisor 12"). |
| Engine extras | S10 fix, new store-level drift scenario and detector (S13); flat-attach idea tried and dropped. |
| Benchmark v6 | Preserved all v5 rows, added synthetic population stress profiles and a separate clean reference sample; real/anonymized data remains deferred. |
| Case brief and digest | "Write brief" on case pages; AI-summarised digest on the home page. |
| Voice | Mic button, Groq Whisper speech-to-text, answers read aloud. |
| Visual review | Screenshots checked; drift cases now show before vs after; ids and q-values made readable. |
| Demo prep | Demo script (doc 07) and deck updates (doc 08). |

## 1. Detection engine (`wideangle/`)

- **Package:** `generate.py` (data), `features.py`, `models.py` (expected-vs-actual models),
  `detectors.py`, `evaluate.py`, `queries.py`, `run.py` (CLI), `config.py` (frozen thresholds).
- **Expected-vs-actual models** for attach, product price and rate markup. These models never see
  the advisor, segment or age, so any gap tied to those shows up in the residuals. There is also an
  Isolation Forest for unusual deals.
- **11 detectors writing one flags table** (12 risk categories): overpricing, segment price gap,
  rate gap by age, unsuitable GAP, payment packing, store-wide packing, skipped menu, pressure
  selling, rate drift (CUSUM, with onset month), unusual deal pattern, attach above expected, and
  store-level drift (new).
- **Guardrails:**
  - Benjamini-Hochberg correction for testing many advisors and groups at once
  - minimum sample sizes
  - shrinkage for small groups
  - the planted label is dropped before anything runs, and a test proves it's never used
- **Honest evaluation:** v6 scores exact category/entity matches separately from relevant
  cross-category flags, uses multi-label scenario truth, and reports per-profile results.
- **Data v5** remains the reproducible legacy baseline. **Data v6** is the default augmented
  synthetic benchmark: v5 rows are preserved, three synthetic population stress profiles are
  appended, and the baselines fit on a separate clean synthetic reference sample. The held-out
  profile is excluded from reference fitting; profiles are not empirical population estimates.
  On seed 42, v6 reports 32.7% exact flag precision, 42.3% flag relevance precision, and 65.4%
  exact scenario recall; the heterogeneous holdout caught 2/5 positive scenarios and produced
  7 false-positive flags out of 10. These are synthetic benchmark results only.
  Real/anonymized data remains deferred.

### Engine changes today

| Change | Result |
|---|---|
| **S10 fix** (unusual deal pattern) | An advisor's share of unusual deals is now judged against the overall share, at least 3× and significant after BH, not against a fixed 25%. Caught **11/11** seeds (was 6/8). |
| **S13 store drift** (new) | CUSUM on four store metrics against the store's own first 3 months, flagged only if at least 60% of its advisors moved with it. Caught **11/11**, onset month exact. |
| **Flat attach across credit tiers** (deck example) | Tried and **dropped**: the synthetic world has almost no credit-tier gradient, so it can't be detected, and it flagged the decoy. Documented in the generator and in doc 08. |

### Historical v5 results (11 fresh datasets, thresholds frozen, 3 never seen while tuning)

| | Result |
|---|---|
| 10 of 11 planted problems | caught **11/11** each |
| S01 segment price gap (few deals) | **10/11** |
| Decoy (adv_22) | **never flagged** |
| Innocent advisors/stores flagged | **0** |

## 2. Backend (`backend/`)

- **`app.py`:** REST API for:
  - flags, case data, entities, compare, trend, breakdown, heatmap, methods and decisions
  - `/api/chat` (streaming)
  - `/api/flags/{id}/brief`
  - `/api/digest`
  - `/api/transcribe`
  - `/api/chat/status`
- **`decisions.py`:** an append-only SQLite decision log (escalate / coach / monitor / dismiss),
  which doubles as an audit trail.
- **`tools.py`:** 11 validated tools for the assistant:
  - `get_overview`, `rank_entities`, `get_profile`, `list_flags`, `get_case`
  - `compare_to_peers`, `get_trend`, `breakdown`, `get_deals`, `explain_method`
  - `log_decision`, which only *proposes* a decision; a person must click to save it
  - loose ids like "advisor 7" are understood.
- **`llm_client.py`:**
  - Fallback chain: Groq gpt-oss-120b → Gemini 2.5 Flash → Groq qwen → Groq gpt-oss-20b. A rate
    limit moves to the next model immediately.
  - Gemini thought signatures are handled, and `.env` keys take priority over OS settings.
  - Whisper speech-to-text.
- **`chat.py`:**
  - The tool loop, with the system prompt's rules: no invented numbers, patterns not verdicts,
    they/them, no judging intent.
  - The **grounding check** traces every number in an answer back to a tool result. It handles
    percentages, differences, "k" values and unusual spaces.
- **`chat_cache.py` + `prewarm.py`:**
  - Clean, fully grounded answers are cached and replayed, labelled "⚡ cache (model)".
  - The cache resets automatically when the data, prompt or tools change.
  - The warm-up covers 24 demo questions, 6 case briefs and the digest summary.
- **`briefs.py`:**
  - **Case brief:** one fast LLM call over the case's computed evidence, with drift cases written
    as before vs after. It is grounded and cached, and falls back to a template without a key.
  - **Digest:** open vs reviewed flags, what started recently, decisions so far, and a watchlist
    of unflagged advisors who moved this month (not flags). It has a grounded AI opening that
    never speculates about motive.

## 3. Web app (`frontend/`, React + TypeScript + Vite)

- **Action center:**
  - greeting and top 3 priorities
  - totals
  - **digest card** with the AI summary and number-check badge
  - risk queue
- **Risk queue, Patterns heatmap, Decisions log.**
- **Case page:**
  - severity and status
  - summary tiles, which show before vs since onset for drift cases
  - trend chart with the onset marked, breakdown chart, example deals
  - decision buttons with history
  - **"Brief for compliance"** card with a copy button
  - "How this was detected"
- **Ask drawer:**
  - free-text chat that streams progress
  - an **Evidence** section listing every lookup
  - a number-check badge on every answer
  - Confirm/Cancel card before any decision is logged
  - suggestion chips that knows which case you're on
  - Stop button
  - **mic button for voice questions, with spoken answers** (Mute and replay)
- Engine summaries are shown as readable text ("Advisor 31", "q<0.001").

## 4. Docs

| Doc | What it covers |
|---|---|
| 01–04 | Project overview, data, detection engine (with results), status and gaps |
| 05 | Chatbot, voice and web plan, and why Groq/Gemini |
| 06 | Phase-by-phase build plan |
| 07 | **Demo script**: 5-minute run-through, pre-demo checklist, fallbacks, judge Q&A |
| 08 | **Deck updates**: what to fix, a results slide, a product slide, a numbers cheat sheet |
| 09 | This file |

## 5. Tests

`python -m pytest -q` runs the tests without network access or API quota (they use a scripted fake
LLM). Coverage:
- engine regression, data reproduction, and proof that the label is never used
- API endpoints, all 11 tools, and invalid arguments
- the chat loop, the grounding check, Gemini quirks and the cache
- briefs, the digest and transcription

## How to run it

```
.venv\Scripts\python -m uvicorn backend.app:app --port 8000     # API (terminal 1)
cd frontend && npm run dev                                       # web app (terminal 2)
# open http://127.0.0.1:5173
python -m backend.prewarm        # before a demo; then restart the API
python -m wideangle.run --seeds 42 999 7 123 2024 11 31 2026      # multi-seed check
```

## Still open

- **Record the backup video** (by 15 Dec) and **rehearse** the demo script at least 3 times.
- **Apply the deck changes** in doc 08 (team).
- **Click-through test** of the chat drawer and voice in the browser by a person. Pages were checked
  by screenshot; the mic needs a real microphone.
- Not built:
  - simulated Deal Guard events
  - the attach-by-credit-tier check (needs data with a real credit gradient)
  - models fitted out-of-sample
  - code-splitting the ~700 kB frontend bundle
- Optional: a chatbot test set of 20–30 questions with expected tools and numbers.
