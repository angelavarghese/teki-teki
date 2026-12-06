# 01 — Project Overview

## The hackathon

**Tek-Qubit: Women of Impact, Edition 2** is run by Tekion, which makes cloud software for car
dealerships. The organisers set four themes (AI & Automation, Data Analytics, Customer Experience,
Sustainability), each with suggested sub-topics. TekiTeki picked:

> **Theme 2, F&I Compliance & Fairness Auditor:** "An analytics tool that reviews F&I product attach
> patterns across advisors and customer segments to flag potential compliance or fairness risks
> before they become a problem."

**F&I** (Finance & Insurance) is the step at a dealership where the buyer arranges the car loan and
is offered add-on products: extended warranty (VSC), GAP insurance, maintenance plans, and others.
The F&I advisor can also mark up the loan rate above the lender's "buy rate". Both are large
profit sources, and both are common sources of unfair treatment and regulatory risk.

## The problem (deck slide 2)

> *"Every deal can pass. The pattern can fail."*

- Compliance checks run **one deal at a time**. Risk builds up **across many deals, people and
  months**, where no single check can see it.
- **Why it exists:** checks look at one deal's paperwork. Behaviour only shows up when deals are
  compared with each other.
- **Who is affected:** compliance leads, F&I teams, and their customers.
- **If ignored:** problems surface late, at an audit or a complaint, not when they begin.
- **Why Tekion cares:** Tekion is adding AI agents across sales and F&I. When agents act at scale,
  oversight also has to work at a level above the single deal.

## Positioning: building on Tekion, not replacing it (deck slide 3)

"Tekion built the deal layer. We add the pattern layer."

| Existing Tekion product (from public info) | What it does | Link to Wide Angle (proposed) |
|---|---|---|
| **Deal Guard AI** | Per-deal completeness checks, deal health score, ID and insurance validation, audit trail | Its override and gate-failure events become **inputs** (risk signals) |
| **T1** (the AI layer in ARC) | Deal queue sorted by urgency and compliance risk, alerts, approval-gated and logged actions | Wide Angle's insights **surface in T1** as alerts |
| **ARC Advanced Analytics** | Executive and department dashboards with AI recommendations | Long-term home for the feature |

Wide Angle adds:
- patterns across advisors, stores and customer segments
- early warning on drift (not an after-the-fact audit)
- a fairness lens with guardrails against false flags
- future possibility: auditing what Tekion's own AI agents recommend

Key line: **"Reads Deal Guard's output. Does not replace it."**

## Pipeline as pitched (deck slide 4)

1. **Input:** deal and product data (attach rate, price, credit tier, deal type, by advisor, store
   and segment); Deal Guard events (simulated in the prototype); later, AI-agent output.
2. **Engine:**
   - *Expected vs actual*, adjusted for peers by credit tier and deal type
   - *Statistical guardrails*: minimum sample size, multiple-comparison correction
   - *Drift watch*: trend per advisor and store over time
3. **Output:** ranked flags (by the peer-adjusted gap), a case view with the evidence behind each
   flag, a plain-language summary written by an LLM **from computed numbers only**, and a
   suggested next step.
4. **Decision:** shown in T1; a compliance lead or F&I director reviews it; the decision is
   logged. **Nothing is automated against an advisor.**

Example used in the deck: product attach should fall as credit score falls. An advisor whose
attach stays flat across credit tiers while peers' attach falls gets flagged for review.

## Judging pillars (deck slide 5)

- **Innovation:** works at the pattern level, gives early warning, has false-flag guardrails,
  complements Deal Guard.
- **Technical feasibility:** a prototype on synthetic data for 17 Dec; a Python engine plus a light
  web UI; LLM summaries use computed numbers only; the real data schema and the Deal Guard event
  feed are to be confirmed with mentors. The output is screening, not a legal conclusion.
- **Business impact:** compliance leads see risk earlier; F&I directors get evidence for targeted
  coaching; customers get more consistent treatment; Tekion gets an oversight layer for its agentic
  AI direction. Path: pilot, then native in ARC and T1. (The deck says the benefits are not yet
  validated.)

## Roadmap (deck slide 6)

- **Now:** working prototype on synthetic dealership data with planted patterns, for the 17 Dec semi-finals
- **Next:** confirm the data schema and the Deal Guard event feed with mentors; test on permitted real data
- **Later:** native in the platform through T1 in ARC; extended to audit AI-agent recommendations

Closing line: *"Deal Guard protects every deal. Wide Angle protects the pattern."*

## Principles that show up throughout

- **Humans decide.** Flags are for review, not verdicts.
- **The LLM never invents numbers.** It only phrases statistics the engine has already computed.
- **Adjust for customer mix before blaming an advisor.** This is why the data has a decoy advisor
  (adv_22) whose high raw attach rate is legitimate.
- **Control false positives.** Minimum sample sizes, Benjamini–Hochberg FDR correction, shrinkage.
- **Honest sourcing.** The deck cites only public Tekion pages and labels third-party heuristics
  as such.
