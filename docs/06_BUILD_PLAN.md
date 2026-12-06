# 06 — Build Plan: From Notebook to Demo (6 Dec → 17 Dec 2026)

This is the working plan. [05](05_CHATBOT_VOICE_WEB_PLAN.md) explains the design and *why*; this
file says *what to build, in what order, and how to know each phase is done*.

Stack: Python 3.12 · pandas / scikit-learn / scipy · FastAPI · React (Vite + TypeScript) ·
Groq (primary LLM) + Gemini (fallback) through OpenAI-compatible endpoints · browser speech APIs.

```
Phase 1 Engine package ──► Phase 2 Backend API ──► Phase 4 Chatbot (LLM + tools) ──► Phase 6 Test + demo
                      └──► Phase 3 Web UI ─────────► Phase 5 Voice ──────────────────┘
```

---

## Phase 1 — Engine package and flags table (6–8 Dec) · ✅ *done 6 Dec*

Turn the Colab notebook into an importable, tested Python package that the backend can call.

Deliverables:
- `wideangle/` package: `generate.py`, `features.py`, `models.py`, `detectors.py`, `evaluate.py`,
  `config.py`, `run.py`
- **One engine copy** (the version from notebook cells 9–17), with no Colab code
- **The flags table**: every detector writes rows in one schema (see `wideangle/detectors.py`)
- **Honest evaluation**: scored per entity, a decoy test that runs over *all* advisors, multiple seeds
- CLI: `python -m wideangle.run` writes `outputs/flags.csv`, `outputs/scored_deals.csv`,
  `outputs/scorecard.csv`
- `requirements.txt`, basic tests

Done when: the CLI reproduces the notebook's detections on `fairdesk_synthetic_deals_v4.csv`, and
the multi-seed report shows the hit rate for each scenario.

## Phase 2 — Backend API (8–10 Dec) · ✅ *done 6 Dec, plus the Phase 4 tools*

Built: `wideangle/queries.py` (shared query functions), `backend/app.py` (FastAPI),
`backend/decisions.py` (SQLite decision log), and **`backend/tools.py` (all 8 chatbot tools: schemas
plus a validated `run_tool` dispatcher)**. The tools moved forward from Phase 4 because they are
thin wrappers over the queries and don't need API keys. 21 backend tests, 27 tests in total. Still
left for Phase 4: the LLM client, the tool loop and the streaming `/api/chat` endpoint.

Endpoints (interactive docs at `/docs` when running):

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Counts; checks the data loaded |
| GET | `/api/flags?risk_category&store_id&entity_id&limit` | Ranked flags |
| GET | `/api/flags/{flag_id}` | Case: flag, peer comparison, trend, breakdown, example deals, method, decision history |
| GET | `/api/flags/{flag_id}/deals` | Evidence deals (max 10) |
| GET | `/api/entities` | Advisors and stores with flag counts |
| GET | `/api/entities/{id}/compare?metric=` | Against peers: value, median, IQR, percentile, n |
| GET | `/api/entities/{id}/trend?metric=` | Monthly values, peer median, onset |
| GET | `/api/entities/{id}/breakdown?metric=&by=&product=` | Split by segment, credit tier, age band… (cells with n < 5 hidden) |
| GET | `/api/heatmap?metric=` | Advisors × months grid |
| GET | `/api/metrics`, `/api/methods/{risk_category}` | Metric list, plain-language methods |
| POST/GET | `/api/decisions` | Record or list reviewer decisions (escalate / coach / monitor / dismiss) |
| GET | `/api/tools` | The chatbot tool schemas (OpenAI function format) |
| POST | `/api/tools/run` | Run one tool exactly as the LLM would (for development and the UI) |

Original Phase 2 spec:

- FastAPI app `backend/` that loads the flags and scored deals once at startup
- `GET /api/flags` (filters, ranked) · `GET /api/flags/{id}` (the case: evidence and peer
  comparison) · `GET /api/entities/{id}/trend?metric=` · `GET /api/heatmap?metric=` ·
  `POST /api/decisions` / `GET /api/decisions` (SQLite)
- A `wideangle/queries.py` module with pure functions (peer comparison, trend, breakdown, example
  deals). **These functions are used by both the REST API and the chatbot tools.**

Done when: every endpoint returns correct JSON for the demo flags, and pytest covers the query
functions.

## Phase 3 — Web UI (9–13 Dec) · ✅ *done 6 Dec; screenshot review done, digest and case brief added*

- Vite + React + TypeScript in `frontend/`; a chart library (Recharts) and a simple table
- **Flags dashboard:** ranked list with filters and the advisors × months heatmap
- **Case view:** metric vs peers, monthly trend with the onset marked, example deals, decision buttons
- **Chat drawer** placeholder (connected in Phase 4)

Done when: the full demo path can be clicked through using only REST data.

## Phase 4 — Chatbot with tool calling (11–14 Dec) · ✅ *done 6 Dec (see notes below)*

- `backend/llm_client.py`: one `chat(messages, tools, stream)` function; Groq first, Gemini on a 429 or timeout
- Tools = thin wrappers over `wideangle/queries.py`: `list_flags`, `get_case`, `compare_to_peers`,
  `get_trend`, `breakdown`, `get_deals`, `explain_method`, `log_decision` (needs confirmation)
- A manual tool loop that streams events over SSE (`text`, `tool_call`, `tool_result`,
  `confirm_needed`, `done`)
- Validate tool arguments in Python; return clear error messages the model can correct from
- Fixed templates for the most common questions (saves free-tier requests)
- A "Summarise case" endpoint returning structured JSON (headline, evidence, caveats, next step)

Done when: the 5 demo questions are answered correctly on both providers, with tool cards shown.

## Phase 5 — Voice (13–15 Dec) · ✅ *done 6 Dec: mic → Groq Whisper → voice-channel answer read aloud*

- Push-to-talk → `SpeechRecognition` → `/api/chat` → speak each sentence as it streams in (`speechSynthesis`)
- Rewrite IDs for speech ("adv_31" → "advisor 31"); a `channel: "voice"` flag for shorter answers
- Optional: Groq Whisper speech-to-text if the browser's recognition is poor

Done when: the full demo script works hands-free in Chrome.

## Phase 6 — Testing, hardening and the demo (15–17 Dec) · 🟡 *demo script (doc 07) and deck notes (doc 08) written; video and rehearsals left*

- Chatbot test set: 20–30 questions with expected tools and numbers, including the traps
  (adv_22 decoy, "is adv_07 racist?")
- Cached answers for the scripted demo questions; a recorded backup video
- Update the deck: architecture, multi-seed results, honest limits
- Rehearse at least 3 times

## Owners (suggested)

| Person | Phases |
|---|---|
| A | 1 → 2 (engine, queries, API), then Phase 6 evaluation |
| B | 4 (LLM client, tools, tool loop, prompts), then the Phase 6 chatbot test set |
| C | 3 → 5 (frontend, charts, voice), then the demo video |

---

## Phase 1 status

See the "Phase 1 results" section of [03_DETECTION_ENGINE.md](03_DETECTION_ENGINE.md) for the
current numbers. To run:

```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python -m wideangle.run                      # score the shipped v4 CSV
python -m wideangle.run --seeds 42 999 7 123 2024   # multi-seed evaluation
pytest -q
```

## Phase 4 notes (6 Dec)

- **Fallback chain**: Groq gpt-oss-120b, then Gemini 2.5 Flash, then Groq qwen3.8-27b, then Groq
  gpt-oss-20b. A rate limit moves to the next model at once; SDK retries are off because waiting
  them out was the cause of 11–45 s answers.
- **Speed**: each model is asked to reason briefly (`reasoning_effort`: low for gpt-oss and
  Gemini, none for qwen), which halves gpt-oss latency. Typical live answers take 2–6 s.
- **Answer cache** (`backend/chat_cache.py`): a clean, fully grounded run is saved and replayed for
  the same question on the same data. Replays show as "⚡ cache (model)" in the UI.
  `python -m backend.prewarm` warms the demo questions (21 conversations, about 2 minutes).
- **Gemini gotchas, fixed**: (1) its tool calls carry a `thought_signature` that must be sent back
  unchanged; (2) tool calls made by a Groq model before a fallback get Google's documented
  placeholder signature; (3) a bad key comes back as HTTP 400 with the reason in the body.
- **Keys**: `.env` overrides OS environment variables (a stale Windows user-level
  `GEMINI_API_KEY` was hiding the new key).
