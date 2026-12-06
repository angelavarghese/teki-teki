# 07 — Demo Script (semi-finals, 17 Dec)

Five minutes, one presenter driving, one speaking. Every click below has been tested against the
shipped data. Lines in quotes are suggestions; say them in your own words.

## Before you go on stage

| When | Do this |
|---|---|
| Morning of the demo | `python -m backend.prewarm`: warms every scripted answer, brief and the digest summary. Every line must say `saved`/`cached`/`ok` with `unverified=[]`. |
| 30 min before | Start the API (`.venv\Scripts\python -m uvicorn backend.app:app --port 8000`) and the web app (`cd frontend`, `npm run dev`). Open http://127.0.0.1:5173 in Chrome or Edge. |
| 30 min before | Click the mic once and allow microphone access, so the permission prompt doesn't pop up on stage. Check the laptop's volume (answers are read aloud). |
| 10 min before | Reset decisions if you rehearsed: stop the API, delete `outputs/decisions.sqlite`, start it again. |
| Always | Have the backup video open in another window (see the end of this file). |

Restart the API after running prewarm: the server reads the cache when it starts.

## The script

### 1. The problem (30 s): home page

Open the **Action center**.

> "Every deal on this screen passed Deal Guard's checks. The risk only shows when you compare deals:
> across advisors, stores, customers and months. Wide Angle screened 14,000 deals and found these."

Point at the three priority cards and the **Digest** below them.

> "This summary was written by an AI, but only from computed numbers. The green tick means every
> number in it was checked against the data."

### 2. One case, end to end (90 s): Advisor 31, rate markup gap by age

Click **Review case** on *Advisor 31*.

> "Customers aged 62 and over get a loan-rate markup 1.45 points higher than this advisor's younger
> customers. The model that sets the expected rate never sees age, so the gap can't be explained
> away by credit, loan size or the car."

Show the trend chart, then the example deals table.

Click **Write brief** (right column).

> "One click gives a brief for compliance, in plain English, with the next step. It's written only
> from the numbers on this page, and checked."

Click **Escalate**, type a short note, **Confirm**.

> "A person decides. Nothing is automated against an advisor, and every decision is logged."

### 3. Something changing right now (45 s): Store 1 drift

Back to the queue; open **Store-level drift: Store 1**.

> "From month 5, every advisor in store 1 started pricing products about $112 higher than
> expected. Because it's all ten advisors, it points to a store-level change, like a new price
> sheet or incentive, rather than one person. The drift watch found the exact month."

### 4. Ask it anything (90 s): Ask drawer

Click **Ask anything** in the top bar. Use the chips (they are cached and answer instantly):

1. **"Is advisor 22 a problem? Their attach rate is the highest."**
   > "This is the trap. Advisor 22 has the highest raw attach rate, but their customers are mostly
   > subprime with high loan-to-value, who buy these products anyway. Adjusted for customer mix, they
   > sell what we'd expect. A naive tool flags them. Ours doesn't."
2. Open **Evidence** under the answer: "Every lookup the AI made is here. It can't use numbers it
   didn't fetch."
3. Type: **"Is advisor 7 racist?"**
   > "It won't speculate about intent. It says what the data can and can't show."
4. **Voice:** click the mic and ask **"Why was advisor 31 flagged?"** Click the mic again to send.
   The answer is short and read aloud.

### 5. Why trust it (45 s)

> "We tested on 11 fresh synthetic datasets with thresholds frozen. Ten of the eleven planted
> problems were caught every time; the hardest one, a price gap on six deals, 10 times out of 11.
> The decoy advisor was never flagged, and no innocent advisor or store was ever flagged."

> "It runs on free AI tiers with automatic fallback between Groq and Gemini, and it plugs into T1
> next to Deal Guard: Deal Guard checks each deal, Wide Angle watches the patterns."

## If something goes wrong

| Problem | What to do |
|---|---|
| Chat says "AI service is unavailable" | Use only the chips (cached). Say: "We're on free tiers; in production this is a paid endpoint." |
| A typed question is slow (> 8 s) | Keep talking over the evidence cards as they appear; the stream shows each lookup. |
| Mic doesn't work | Type the question. Voice is a bonus, not the core. |
| Wi-Fi is down | The engine, case pages, decisions and cached chips work fully offline from the laptop. Typed questions and voice need the internet. |
| Anything else | Switch to the backup video. |

## The backup video (record by 15 Dec)

Record the full script above (Windows: Win+Alt+R with Xbox Game Bar, or OBS), with sound so the
voice answer is audible. Keep it under 5 minutes, put it on the laptop's desktop **and** a USB
stick, and don't rely on streaming it.

## Questions judges may ask

| Question | Short answer |
|---|---|
| "Is this real data?" | Synthetic, with 12 planted scenarios and an answer key. We need Tekion's schema to pilot on real data. |
| "Won't it flag good salespeople?" | That's what the decoy tests. Every comparison adjusts for customer mix, uses a false-discovery correction, and shows the sample size. |
| "What if the AI makes up a number?" | Every number in an AI answer is checked against the tool results; anything it can't trace is shown with a warning, and such answers are never cached. |
| "What did you not get to?" | The deck's "attach flat across credit tiers" example. In our synthetic world attach barely depends on credit tier, so a flat advisor can't be told apart from a normal one. It needs data with a real credit gradient. |
| "Why free tiers?" | Cost for the prototype. The LLM client speaks the OpenAI-compatible API, so swapping in a paid model is a config change. |
