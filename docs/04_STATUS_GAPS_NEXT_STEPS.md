# 04 — Status, Gaps and Next Steps

> **Update 6 Dec, Phase 1 done** (see [06_BUILD_PLAN.md](06_BUILD_PLAN.md) and the Phase 1
> section of [03](03_DETECTION_ENGINE.md)). Fixed from the weak-spots list below: scoring per
> advisor/store, the general decoy test, multi-seed runs with untouched seeds, a single engine copy,
> no Colab dependency, the onset shown as n/a when it doesn't apply, the adv_36 entity-level flag
> now reported as cross-category, and S01 (the method was fixed: 7/8 seeds). Still open: S10
> fragility (6/8 seeds), in-sample models, naming, and everything from "Not built yet" (now
> Phases 2–6).

As of 5 Dec 2026, **12 days before the 17 Dec semi-finals**.

## Done

- Pitch deck (6 slides) for the idea round
- Product catalog that ties each F&I product to a demo role
- Synthetic data generator, now at v4: realistic loan maths, new and used cars, ordered timestamps,
  11 planted scenarios including a decoy
- Detection engine for all 11 scenarios, with BH correction, shrinkage, CUSUM and Isolation Forest
- Scorecard against the answer key, plus a frozen-threshold holdout test on a new seed

## Not built yet (the deck promises these)

1. **Web UI.** "Python engine plus a light web UI": nothing exists yet.
2. **Ranked flag list.** Flags are plain strings per scenario. There is no single ranked list
   ordered by peer-adjusted gap or severity.
3. **Case view.** Nothing yet shows the evidence behind a flag (the deals involved, a chart against
   peers, the trend over time).
4. **LLM plain-language summary.** Not implemented. It has to be fed computed numbers only.
5. **Suggested next step and a decision log** for the human reviewer.
6. **Simulated Deal Guard events** (overrides and gate failures). The deck says the prototype
   simulates them, but the data has no such columns.
7. **The deck's own example:** attach staying flat across credit tiers. There is no scenario or
   detector for it.
8. **Drift watch beyond rate markup.** CUSUM only runs on rate residuals, and only per advisor
   (stores are not covered).

## Weak spots in the current engine

These are worth fixing before judges or mentors ask about them.

- **Scenario-level scoring is too generous.** A scenario counts as caught if *any* entity is
  flagged, even the wrong one. Score at entity level instead (was the right advisor or store
  flagged, and were innocent ones flagged?).
- **Entity-level false positive is already visible:** in the holdout run, S07 also flagged
  **adv_36** (its formula-based pricing raises its price residual). That should be counted as an FP.
- **The S11 check looks only at adv_22.** A real decoy test runs the attach-O/E detector on **all**
  advisors and confirms that adv_22 is *not* among the flagged ones. Hard-coding the advisor ID
  amounts to using the answer key inside the detector.
- **Thresholds were tuned with the answer in view** (e.g. $120, $45, 25%). The holdout with frozen
  thresholds helps. Running several seeds and reporting the hit rate per scenario would be stronger.
- **S01 is fragile:** only about 6 planted deals in v4. Either raise its prevalence in the
  generator, or present it as a "hard case at the edge of detectability", which is also a good story.
- **S10 is borderline:** the Isolation Forest rate is near the 25% threshold, so it is missed in one
  run and caught in another.
- **Two copies of the engine** (cell 7 and cells 9–17) give different results on the same data.
  Keep one.
- **Models are fitted in-sample** on data that includes the anomalies. For a pilot, fit them on a
  reference period or with leave-advisor-out.
- **The onset column says "MISSED"** for S01–S08 and S10 because only S09 computes an onset. Mark
  these as N/A, or add onset detection.
- **The code depends on Colab** (`google.colab.files`), and pandas is not installed in the local
  Python here.

## Naming to tidy up

- The code and files say **FairDesk**; the pitch says **Wide Angle**. Pick one for the demo.
- The notebook is called `teki_quties_synth_data.ipynb`, and the team is TekiTeki.
- Answer-key category `useless_product` would read better as "unsuitable product" in anything
  the judges see.
- `Speaker 3 Slides 17-24 with Notes.pptx` is a Kubernetes course deck that doesn't belong in this
  project folder.

## Suggested order of work before 17 Dec

1. **Turn the notebook into a package:** `generate.py`, `engine.py`, `evaluate.py`; keep one engine
   copy; remove the Colab dependency; add `requirements.txt`.
2. **Fix the evaluation:** entity-level scoring, a general decoy test, multi-seed runs.
3. **Common flag output:** one table with `entity, scope, scenario, effect_size, p/q-value, n,
   evidence_deal_ids, severity_rank`. The UI and the LLM both read it.
4. **Light web UI** (Streamlit is the fastest): ranked flags → case view (chart against peers,
   monthly trend, sample deals) → "reviewer decision" button that writes to a log.
5. **LLM summary:** a prompt template that receives only the computed fields from step 3 and
   returns 2–3 sentences plus a suggested next step. Show the numbers next to the text so judges
   can check it.
6. **Fill the deck's gaps if time allows:** simulated Deal Guard events, the attach-flat-across-
   credit-tiers detector, and store-level drift.

## Questions for mentors (from the deck)

- What does Tekion's real F&I deal data schema look like?
- Is there a Deal Guard event feed (overrides, gate failures), and in what form?
- Could the prototype be tested on any permitted real or anonymised data?
