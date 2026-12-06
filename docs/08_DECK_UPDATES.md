# 08 — Deck Updates for the Semi-Finals

The idea-round deck (`TekiTeki_2.pdf`, 6 slides) promised a prototype. This file lists what to change
now that it exists: what to add, what to correct, and the numbers to quote. Every number below
comes from `python -m wideangle.run` and its multi-seed mode, so we can defend it if asked.

## Must fix (the deck currently says something the prototype doesn't do)

| Slide | Current text | Change to | Why |
|---|---|---|---|
| 4, Input | "Deal Guard events: overrides and gate failures (simulated in our prototype)" | "Deal Guard events: overrides and gate failures (**next step**, needs the real event feed)" | Not simulated in the prototype. Saying so avoids a question we can't answer with a demo. |
| 4, Example box | "An advisor whose attach stays flat across credit tiers while peers' falls is flagged" | Replace with an example we can show live (below) | We tried this one and dropped it. In our synthetic data attach barely depends on credit tier, so a "flat" advisor can't be told apart from a normal one, and the decoy advisor (whose attach is flat by design) was flagged. Keep it as a "with real data" idea on slide 6 if you like. |
| 5, Feasibility | "Prototype planned for the 17 Dec semi-finals" | "Working prototype: engine, web app, AI assistant with voice" | It's built. |

Suggested replacement for the slide 4 example box:

> **EXAMPLE** Advisor 22 has the highest raw attach rate in the group, but most of their customers
> are subprime buyers with loans above the car's value, who buy protection anyway. Adjusted for
> customer mix, they sell what we'd expect: **not flagged**. A raw-rate dashboard would flag them.

## Add: one results slide (after slide 4)

Title idea: **"Tested like a detector, not a demo"**

| What we planted (synthetic data, answer key kept apart) | Caught, 11 fresh datasets |
|---|---|
| Overpricing, rate markup gap by age (62+), unsuitable GAP, payment packing, store-wide packing, skipped menu, pressure selling, a rate markup rise from month 4, an unusual deal pattern, a store-level price change from month 5 | **11/11 each** |
| A price gap for one customer segment on only a handful of deals (the hardest case) | **10/11** |
| Decoy: high attach explained by customer mix | **never flagged (11/11)** |
| Innocent advisors or stores flagged | **0** |

Footnote: "Thresholds frozen before testing; 3 of the 11 datasets were held back and never looked at
while tuning. Synthetic data; real-data validation is the next step."

Guardrails to name on the slide (each is real and shown in the app):

- Minimum sample sizes; groups under 5 deals are hidden
- Benjamini-Hochberg correction for testing 40 advisors and ~1,500 groups at once
- Expected-vs-actual models that never see advisor, segment or age
- Shrinkage for small groups, so 6 deals can't produce a huge "gap"

## Add: one product slide (screenshots)

Three screenshots with one line each. Take them at 1440 px wide from http://127.0.0.1:5173.

1. **Action center:** "The three things to look at first, and an AI digest whose numbers are checked."
2. **Case view (Advisor 31):** "The evidence: trend, breakdown, example deals, and a one-click
   brief for compliance. A person decides; the decision is logged."
3. **Ask drawer:** "Ask in plain English or by voice. Every lookup is shown; every number is checked
   against the data."

## Add: architecture (one small diagram, can share the product slide)

```
Deal data ──► Engine (Python: expected-vs-actual models, 11 detectors, drift watch)
                 │ flags table
                 ▼
             FastAPI ──► Web app (React, T1-style)
                 │
                 └──► AI assistant: 11 read-only tools ──► Groq / Gemini (free tiers, auto fallback)
                      numbers checked · decisions need a human click · voice via Whisper
```

Talking point: **the AI never sees raw deals or computes numbers itself.** It calls read-only tools
over the engine's results, and a checker compares every number in its answer to what the tools
returned.

## Slide 5 and 6 small edits

- Slide 5, Innovation, add: "AI assistant that can't make up numbers: every figure is checked
  against the data, and answers that fail the check are flagged."
- Slide 6, "NOW": "Working prototype: 14,000 synthetic deals, 12 planted patterns including a
  decoy, web app and AI assistant with voice."
- Slide 6, "NEXT", add: "Attach-by-credit-tier check once real data shows the gradient."

## Numbers cheat sheet (shipped dataset, seed 42)

| Fact | Value |
|---|---|
| Deals / advisors / stores / months | 14,000 / 40 / 4 / 6 |
| Flags raised | 12 (10 expected, 2 cross-category, 0 false positives) |
| Advisor 31 | 62+ customers' rate markup 1.45 pts higher (n = 33 vs 317) |
| Advisor 9 | rate markup from +0.06 to +1.41 pts vs expected, from month 4 (onset found exactly) |
| Store 1 | product prices +$112 per deal vs expected from month 5, all 10 advisors (onset exact) |
| Store 3 | 49% of payments within $5 of the budget (median store 7%); 10 of 10 advisors |
| Advisor 22 (decoy) | highest raw attach, observed/expected 1.08: not flagged |
| Chat speed | cached demo answers ~0.3 s; live answers typically 2–6 s |
