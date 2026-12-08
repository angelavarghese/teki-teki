# Wide Angle

**An early-warning auditor for F&I patterns.** Tekion's Deal Guard checks one deal at a time.
Wide Angle compares many deals across advisors, stores, customer segments and months, and flags
risky patterns while every single deal still passes its own checks. A person reviews each flag
and decides; nothing is automated against an advisor.

Built by team **TekiTeki** (Angela Varghese, Aditi Shastri, Navyasri Pulipati) for
**Tek-Qubit: Women of Impact, Edition 2**. Theme 2, *Data Analytics: Insights from Customer Data*,
sub-topic *F&I Compliance & Fairness Auditor*. 
- **GitHub Repository**: [https://github.com/angelavarghese/teki-teki](https://github.com/angelavarghese/teki-teki)
- **Live Frontend App (Vercel):** Set to your deployed [https://wideangle-tekiteki.vercel.app/](https://wideangle-tekiteki.vercel.app/) URL (wired via `VITE_API_BASE_URL` against the Render backend)
- **Live Backend API (Render):** [https://wideangle-backend.onrender.com](https://wideangle-backend.onrender.com)
- **Slides & Demo Video:** Stored in [`slides-and-video/`](slides-and-video/) (presentation deck and walkthrough video assets)

> The default v6 benchmark is synthetic only: it preserves every v5 deal and adds three varied
> population stress profiles with multi-label planted scenarios. Its 48,368 evaluation deals and
> separate clean reference sample are synthetic; the profiles are not empirical estimates.
> Real/anonymized data is deferred.

## What it does

- **Finds patterns no single-deal check can see.** Overpricing, rate markup gaps for customers
  62 and over, unsuitable GAP sales, payment packing (including store-wide), skipped product menus,
  pressure selling, unusual deal patterns, and problems that start mid-year at an advisor or a
  whole store.
- **Guards against false flags.** Expected-vs-actual models adjust for customer and deal mix; they
  never see the advisor, segment or age. Benjamini-Hochberg correction handles testing many
  advisors at once. Small groups are hidden and small samples are shrunk. A decoy advisor with a
  high but legitimate attach rate checks that this works.
- **Shows the evidence.** Each flag has a case page with a peer comparison, a trend with the
  onset month, a breakdown, example deals, and a plain-language note on how it was detected.
- **An AI assistant that can't make up numbers.** Ask in text or by voice. It answers only through
  read-only tools over the engine's results, shows every lookup, and checks every number in its
  reply against the data. It proposes decisions, and a person confirms them.
- **Writes for you.** A one-click brief for compliance on each case page, and an AI-summarised
  digest of what needs attention this period.

## Results

The v6 evaluator reports exact category/entity precision separately from flag relevance
(including cross-category flags on entities with planted issues), scenario recall, and per-profile
results. The v5 scorecard remains available as a reproducible legacy baseline; see
[docs/03_DETECTION_ENGINE.md](docs/03_DETECTION_ENGINE.md) for the current evaluation protocol.

On the checked-in seed-42 benchmark, exact flag precision is **32.7%** (17/52 flags), flag
relevance precision is **42.3%** (22/52), and exact scenario recall is **65.4%** (17/26). The
held-out synthetic profile caught 2/5 positive scenarios and had 7 false-positive flags among 10.
These are benchmark results, not estimates of real-world performance.

## Deployment & Live Links

Wide Angle is split across **Render** (FastAPI backend + detection/LLM services at
`https://wideangle-backend.onrender.com`) and **Vercel** (React/Vite static frontend configured with
`VITE_API_BASE_URL` and CORS allowed via `FRONTEND_ORIGINS` / Vercel origins).

- **Backend Service (Render):** `https://wideangle-backend.onrender.com` (free-tier web service; cold starts after idle periods may take ~30–60 seconds on the first request).
- **Frontend Web App (Vercel):** Replace `<your-app>.vercel.app` with your live Vercel deployment URL once published, and ensure `VITE_API_BASE_URL=https://wideangle-backend.onrender.com` is set in Vercel's environment variables.
- **Presentation & Video (`slides-and-video/`):** Upload and link your pitch slides and demo video files inside `slides-and-video/` for reviewers and semi-final submissions.

## Quick start

Needs Python 3.12+ and Node 20+ (tested on Python 3.12, Node 22, Windows).

```
python -m venv .venv
.venv\Scripts\activate                 # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m wideangle.run                # score the v6 benchmark -> outputs/
uvicorn backend.app:app --port 8000    # API; interactive docs at http://127.0.0.1:8000/docs
```

In a second terminal:

```
cd frontend
npm install
npm run dev                            # open http://127.0.0.1:5173
```

**AI chat and voice (optional).** Copy `.env.example` to `.env` and add a free
[Groq](https://console.groq.com/keys) and/or [Gemini](https://aistudio.google.com/apikey) key, then
restart the API. Without a key, everything else works and the chat drawer runs in preview mode.

**Before a demo:** run `python -m backend.prewarm` to cache and check the scripted answers. Then
restart the API, because it reads the cache at startup.

## Commands

| Command | What it does |
|---|---|
| `python -m wideangle.run` | Score the shipped dataset, print the scorecard, write `outputs/` |
| `python -m wideangle.run --input my_deals.csv` | Score any CSV with the same columns |
| `python -m wideangle.run --input tekiteki-assets-sat/fairdesk_synthetic_deals_v5.csv --answer-key tekiteki-assets-sat/fairdesk_answer_key_v5.csv` | Reproduce the legacy v5 scorecard |
| `python -m wideangle.run --seeds 42 999 7` | Generate fresh v6 data per seed and report exact and per-profile metrics |
| `python -m pytest -q` | Run all tests; no network or API quota needed |
| `python -m backend.prewarm [--refresh]` | Warm and check the demo answers, case briefs and digest |

## How it fits together

```
deals CSV ──► wideangle/  engine: features → expected-vs-actual models → 11 detectors
                          └─► outputs/flags.csv (one ranked flags table)
                                   │
                                   ▼
              backend/    FastAPI ─┬─► REST: flags, cases, heatmap, decisions, digest, briefs
                                   └─► /api/chat: LLM ⇄ 11 read-only tools, number check, cache
                                         Groq → Gemini → Groq fallback · Whisper for voice
                                   │
                                   ▼
              frontend/   React app (T1-style): action center, risk queue, patterns,
                          case pages, decision log, Ask drawer (text + voice)
```

## Project layout

| Path | What it is |
|---|---|
| `wideangle/` | Engine: `generate.py` (synthetic data), `models.py`, `detectors.py`, `evaluate.py`, `queries.py` (shared read-only queries), `run.py` (CLI), `config.py` (frozen thresholds) |
| `backend/` | `app.py` (API), `tools.py` (assistant tools), `chat.py` (tool loop and number check), `llm_client.py` (provider fallback, Whisper), `briefs.py` (case brief and digest), `chat_cache.py` + `prewarm.py` (answer cache), `decisions.py` (append-only decision log) |
| `frontend/` | React + TypeScript + Vite web app |
| `tests/` | Engine, API, tool and chat tests (a scripted fake LLM, so no network) |
| `tekiteki-assets-sat/` | v5 legacy and v6 default synthetic benchmark CSVs, evaluation sidecars, product catalog, original Colab notebook |
| `slides-and-video/` | Presentation deck (PPT/PDF) and walkthrough/demo video files |
| `docs/` | Project docs (below) |
| `outputs/` | Generated: flags, scored deals, scorecards, decision log, answer cache (git-ignored) |
| `TekiTeki_2.pdf` | The idea-round pitch deck |

The code and data files sometimes use the earlier working name *FairDesk*.

## Docs

| Doc | For |
|---|---|
| [01 Project overview](docs/01_PROJECT_OVERVIEW.md) | The problem, the pitch, how it fits Tekion's products |
| [02 Data](docs/02_DATA.md) | The synthetic dataset and the planted scenarios |
| [03 Detection engine](docs/03_DETECTION_ENGINE.md) | Models, detectors, evaluation and results |
| [04 Status and gaps](docs/04_STATUS_GAPS_NEXT_STEPS.md) | Known weak spots and what isn't built |
| [05 Chatbot, voice and web plan](docs/05_CHATBOT_VOICE_WEB_PLAN.md) | Design of the assistant, and why Groq/Gemini |
| [06 Build plan](docs/06_BUILD_PLAN.md) | Phases up to 17 Dec, with status |
| [07 Demo script](docs/07_DEMO_SCRIPT.md) | The 5-minute demo, checklist and fallbacks |
| [08 Deck updates](docs/08_DECK_UPDATES.md) | What to change in the deck, with the numbers to quote |
| [09 What we built](docs/09_WHAT_WE_BUILT.md) | Everything built so far, in one place |

## Limits

- **Synthetic data only.** Real/anonymized data is deferred. Validation on real data needs Tekion's
  deal schema and Deal Guard's event feed, which are not simulated here.
- **The deck's "attach flat across credit tiers" check isn't built.** In this synthetic data,
  attach barely depends on credit tier, so it can't be detected; it needs data with a real
  credit-tier pattern.
- **The v6 baselines use a separate clean synthetic reference set.** This does not establish
  performance on real dealership populations.
- **Flags are screening signals for human review,** not findings of wrongdoing.
