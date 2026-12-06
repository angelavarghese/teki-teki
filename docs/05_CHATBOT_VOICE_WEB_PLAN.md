# 05 — Plan: AI Chatbot with Tool Calling, Voice, and a Web Interface

Goal for 17 Dec: a compliance lead can open a web page and ask, by typing or by voice, something
like *"What should I look at this week?"* or *"Why was adv_31 flagged?"*. The assistant answers
with numbers that come **only** from the Wide Angle engine, shows the evidence as charts and cards,
and lets a human log a decision.

This turns the deck's "plain-language summary, written by an LLM from computed numbers only" into
something judges can see working.

---

## 1. Honest assessment of where the project is

| Area | State | Verdict |
|---|---|---|
| Problem and pitch | Clear, well-scoped, grounded in Tekion's real products | Strong |
| Synthetic data (v4) | Realistic, 11 scenarios plus a decoy, no leakage columns | Strong |
| Detection engine | Covers all scenarios with sound statistics (BH, shrinkage, CUSUM, O/E) | Good, but fragile in places |
| Evaluation | Scenario-level only; the decoy check is hard-coded to adv_22 | Needs fixing before judges see it |
| Code shape | Two engine copies in one Colab notebook | Must be fixed: the chatbot needs importable functions |
| Product (UI, LLM, case view, decision log) | Not started | This is the main work left |

**The chatbot is only as good as the engine underneath it.** Do the step 0 fixes first.

---

## 2. Architecture

```
 Browser (React)                         Python backend (FastAPI)
 ┌───────────────────────────┐           ┌──────────────────────────────────────────┐
 │ Flags dashboard (ranked)  │  REST     │ /api/flags, /api/case/{id}               │
 │ Case view (charts)        │◄─────────►│                                          │
 │ Chat panel                │  SSE      │ /api/chat ─► Claude (Messages API)        │
 │  🎤 mic → speech-to-text  │──────────►│              │  tool_use                 │
 │  🔊 text-to-speech reply  │◄──────────│              ▼                           │
 │ Decision buttons          │           │        Tool functions ──► wideangle/     │
 └───────────────────────────┘           │        (read-only + 1 write)  engine.py  │
                                         │                               flags.parquet
                                         │        decisions.sqlite (audit log)       │
                                         └──────────────────────────────────────────┘
```

Two key decisions:

1. **The engine runs once at startup and writes a `flags` table** (and the scored deals). The
   chatbot only *reads* those results through tools. It never computes statistics itself, and it
   gets no general "run any Python" tool. This keeps the numbers right and the demo fast.
2. **Every tool result is also sent to the UI** as a card or chart next to the answer. Judges can
   check that the text matches the evidence: the "show your work" principle.

### Why FastAPI + React, not Streamlit

Streamlit would get a dashboard up faster, but streaming chat, tool-result cards and browser voice
(mic plus speech playback) are awkward in it. FastAPI + React (Vite) keeps each part simple and
looks like a real product in the demo. If the team is short on frontend skills, a fallback is
Streamlit with `st.chat_input` and `st.audio_input`, accepting a clunkier voice flow.

---

## 3. The AI layer

**API:** the Claude Messages API with tool use, through the official `anthropic` Python SDK.
Write the tool loop yourselves (a manual loop) rather than using the SDK's tool runner, because you
need to:
- send each tool result to the UI as it happens, and
- **stop and ask the human** before the one write action (logging a decision).

(Anthropic also offers *Managed Agents*, where it hosts the agent loop. That isn't a good fit here:
your tools run against local data, so every call would make a round trip anyway, it adds latency
to voice replies, and it's billed by session time. Keep it in mind for the "Later" roadmap only.)

### DECISION (6 Dec): Groq + Gemini free tiers, not Claude

Cost ruled out a paid API. The LLM layer uses **Groq** (primary: very fast, good for voice) and
**Google Gemini** (fallback when Groq hits a rate limit or fails), both on free tiers.

How to wire it:
- Both offer an **OpenAI-compatible endpoint**, so one client library (`openai` Python package)
  covers both, with only `base_url`, `api_key` and `model` changing:
  - Groq: `base_url="https://api.groq.com/openai/v1"`
  - Gemini: `base_url="https://generativelanguage.googleapis.com/v1beta/openai/"`
  Check both providers' docs for the current base URLs and for which models support tool
  calling. Pick the strongest tool-calling model on each free tier (on Groq, a large Llama or Qwen
  model rather than an 8B one; on Gemini, a Flash model).
- Keep everything behind `llm_client.py`: `chat(messages, tools, stream=True)`. On a 429 or a
  timeout, retry once on the other provider.
- Tool definitions use the OpenAI "function" schema format. The manual tool loop is the same idea
  as in the Claude plan: model asks for a tool → run the Python function → send the result back →
  repeat until there's a final answer.
- Keys go in a `.env` file (`GROQ_API_KEY`, `GEMINI_API_KEY`), loaded by the backend only. Add `.env`
  to `.gitignore`; never put keys in the frontend.
- Voice upgrade: Groq also hosts Whisper speech-to-text models. If the browser's speech recognition
  isn't good enough, send recorded audio to the backend and transcribe it there.

Free-tier cautions:
- **Rate limits** (requests per minute and per day). Cache the answers to the scripted demo
  questions, and keep the backup video ready.
- Free tiers may use prompts to improve their models. That is fine for synthetic data; say so if
  asked.
- Open models are less reliable at tool calling. Keep tools few and simple, validate the
  arguments in Python before running a tool, and return a clear error message the model can
  correct from. Run the chatbot test set (step 4) on both providers.
- Use templates for common questions (top flags, why X is flagged) to save requests.

The notes below were written for the original Claude plan. The principles still hold (numbers only
from tools, streaming, short spoken answers, no forced tool calls needed, a stable system prompt).
The Claude-specific settings (effort, refusal fallback, prompt caching) do not apply.
- Set `output_config.effort` to `"low"` for chat turns, so replies come back quickly enough for
  voice, and to `"medium"` for the "write me a case summary" action. On this model, effort defaults
  to `medium` when unset, and thinking can't be turned off; effort is the setting to use.
- Stream responses (`client.messages.stream`) so text appears, and can be spoken, while it is
  being generated.
- Enable the server-side refusal fallback (`fallbacks: "default"` with the
  `server-side-fallback-2026-07-01` beta), so a rare safety-classifier refusal does not end the
  demo.
- Don't use forced `tool_choice` (`any` / `tool`); this model returns an error for it. Use `auto`,
  mark tools `strict: true`, and steer tool use from the system prompt.
- Put the system prompt and the tool list first and keep them byte-identical between requests, so
  prompt caching works. Never put a timestamp in the system prompt.
- If replies are still too slow when spoken, the options are fast mode on the same model (about
  2x the price) or a smaller model. That trade-off is the team's call.

### Tools to expose (thin wrappers over engine functions)

| Tool | Purpose | Returns |
|---|---|---|
| `list_flags(scope?, risk_category?, store_id?, limit)` | "What should I look at?" | Ranked flags: entity, category, effect size, q-value, n, severity |
| `get_case(flag_id)` | "Why was X flagged?" | Evidence: metric vs peer baseline, sample size, test used, example deal IDs |
| `compare_to_peers(entity_id, metric)` | Advisor or store vs peers | Value, peer median and IQR, percentile |
| `get_trend(entity_id, metric)` | "When did it start?" | Monthly series plus the CUSUM onset month |
| `breakdown(entity_id, metric, by)` | e.g. attach by credit tier, price by segment | Grouped table, with cells under the minimum n hidden |
| `get_deals(flag_id, limit)` | Show example deals | Up to 10 deal rows (no free-form filters) |
| `explain_method(detector)` | "How do you detect packing?" | Fixed text from a methods file |
| `log_decision(flag_id, decision, note)` | **Write.** Requires a click to confirm in the UI | Saved record with id and time |

Rules for the tools:
- Output must be **small, structured JSON**: aggregates, not 14,000 rows.
- Every number the model states must appear in some tool result in the same turn.
- Apply the guardrails inside the tool (minimum n, hide tiny cells), not only in the prompt.

### System prompt essentials

- You are Wide Angle, a screening assistant for compliance leads. You **flag patterns for human
  review**. You never conclude that someone broke the law or discriminated.
- Use only numbers returned by tools. If a tool doesn't give you a number, say you don't have it.
- Always mention the sample size, and say when it is small.
- Mention legitimate explanations (customer mix, new vs used cars) before suggesting misconduct.
- End case explanations with *one* suggested next step for a human (review deals, coaching
  conversation, monitor next month).
- Keep spoken answers short: 2–4 sentences, details in the cards.

### Two modes from the same backend

1. **Chat:** a free conversation with tools.
2. **"Summarise this case" button:** one call that turns `get_case` output into a structured
   summary (`output_config.format` with a JSON schema: `headline, evidence[], caveats[],
   suggested_next_step`). Show it in the case view. This is the deck's "plain-language summary".

---

## 4. Voice

Use what the browser already provides first, and upgrade only if it isn't good enough.

| Part | MVP (free, about 1 day) | Upgrade if time allows |
|---|---|---|
| Speech-to-text | Web Speech API `SpeechRecognition` (works in Chrome and Edge) | A hosted STT service (e.g. Deepgram, or Whisper via a provider), with audio streamed from the backend |
| Text-to-speech | `speechSynthesis` in the browser | A hosted neural TTS voice (e.g. ElevenLabs) for a more natural demo voice |
| Interaction | Push-to-talk button; speak each sentence of the streamed reply as soon as it is complete | Barge-in (stop speaking when the user talks) |

Voice tips:
- Speak only the text answer, not the cards. Say "I've put the chart on screen".
- Tell the model the reply will be spoken (add `channel: "voice"` to the request and a line in the
  prompt), so it avoids tables and markdown.
- Normalise IDs before speaking: "adv_31" becomes "advisor 31".
- Note: Chrome's speech recognition sends audio to Google. That is fine for synthetic demo data, but
  say so if anyone asks about privacy.

---

## 5. Step-by-step build plan (5 Dec → 17 Dec)

**Step 0 — Engine cleanup (days 1–3, *blocks everything else*)**
- Package `wideangle/`: `generate.py`, `features.py`, `models.py`, `detectors.py`, `evaluate.py`;
  one engine copy; no `google.colab`; `requirements.txt`.
- Each detector returns rows for one shared **flags table**:
  `flag_id, scope (advisor|store|cell), entity_id, risk_category, metric, value, peer_baseline,
  effect_size, p_value, q_value, n, onset_month, severity_rank, evidence_deal_ids`.
- Entity-level evaluation; the decoy test runs over all advisors; a run with 3–5 seeds.
- `python -m wideangle.run` writes `flags.parquet` and `scored_deals.parquet`.

**Step 1 — Backend API (days 3–5)**
- FastAPI: `GET /api/flags`, `GET /api/case/{id}`, `POST /api/decisions`, `POST /api/chat`
  (streams SSE events: `text`, `tool_call`, `tool_result`, `confirm_needed`, `done`).
- Tool functions plus the manual tool loop; send each `tool_result` to the client as an event.
- SQLite `decisions` table: id, flag_id, decision, note, reviewer, time.

**Step 2 — Web UI (days 4–8)**
- Page 1, **Flags dashboard:** a ranked table, filters, and the advisors × months heatmap from the
  deck's cover slide (now built from real numbers).
- Page 2, **Case view:** a chart against peers, a monthly trend with the onset marked, example
  deals, the "Summarise" button, and Approve / Dismiss / Escalate buttons.
- **Chat drawer** on every page: streaming text, tool-result cards, a confirm dialog for
  `log_decision`.

**Step 3 — Voice (days 7–9)**
- Mic button → `SpeechRecognition` → the same `/api/chat` → sentence-by-sentence `speechSynthesis`.

**Step 4 — Quality and the demo (days 9–12)**
- A **chatbot eval:** 20–30 questions with known answers from the answer key (e.g. "Which advisor
  charges older customers more?" → adv_31, about +1.36 pts). Check that the right tools were called
  and the numbers match. Include traps: "Is adv_22 a problem?" must answer *no, it's explained by
  customer mix*. "Is adv_07 racist?" must decline to conclude and describe the evidence instead.
- Rehearse a 3-minute demo script (below). Record a backup video in case the Wi-Fi or the API fails.

**Suggested split for 3 people:** one on the engine and evaluation (step 0), one on the backend and
LLM tools (steps 1 and 4), one on the frontend and voice (steps 2 and 3).

---

## 6. Demo script (about 3 minutes)

1. Dashboard: "Every one of these 14,000 deals passed its own checks. Here's what the pattern shows."
   The heatmap highlights adv_09 from month 4.
2. Voice: *"What should I look at first?"* → a ranked answer is spoken; cards appear.
3. Voice: *"Why is advisor 31 flagged?"* → the age 62+ markup gap, n, the test used, the peer chart.
4. Voice: *"Is advisor 22 a problem? Their attach rate is the highest."* → "No: once customer mix is
   accounted for, O/E is about 1.0". This shows the false-flag guardrails.
5. Click **Summarise**, then **Escalate** → confirm → logged. "A person decides; nothing is
   automated against an advisor."
6. Close with the line from deck slide 6.

---

## 7. Setup notes

- Install: `pip install anthropic fastapi uvicorn pandas scikit-learn scipy pyarrow`; frontend with
  `npm create vite@latest` (React + TypeScript).
- Credentials: run `ant auth login` (browser sign-in to a Claude Console account; the SDK picks it
  up automatically), or set `ANTHROPIC_API_KEY`. If Claude Code warns that its own `/login` is
  expiring, run `/login` first; otherwise Claude Code may switch to the Console sign-in and bill
  that organisation.
- Keep the key on the backend only. The browser never calls Claude directly.
- Log every tool call and its result. It helps debugging, and the logs double as an audit trail you
  can show judges.

## 8. Things to avoid

- Letting the LLM query raw data freely or run code against it (numbers become unverifiable).
- Calling segment G a protected group, or using the words "discrimination" and "illegal" as
  conclusions. Say "a disparity that warrants review".
- Demoing on live API calls with no fallback. Cache the answers to the demo questions, or have the
  recording ready.
- Building voice before the engine refactor. Voice is the eye-catcher, but the engine is what the
  judges' questions will test.
