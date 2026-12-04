# TekiTeki Synthetic F&I Review Engine

This repository contains a Python engine that flags synthetic F&I patterns for
human review. It combines deterministic process rules, GLM and LightGBM
baselines, SHAP driver summaries, CUSUM rate-drift detection, and Isolation
Forest anomaly scoring. It does not determine legal violations or recommend
actions against advisors. Compliance-rule citations in the YAML rulebook are
references for reviewers; they do not make configured thresholds legal
requirements or change scoring.

## Setup

Use Python 3.11 or 3.12:

```powershell
python -m pip install -e ".[dev]"
```

## Run tests

```powershell
python -m pytest
```

## Evaluate planted scenarios

The packaged generator configuration lives in
[`engine/generator.yaml`](engine/generator.yaml). It controls the three stores,
40 advisors, 12 months, baseline process-noise rates, planted-scenario set, and
effect sizes. Each deal includes the `date`, proxy segment, age band, process
timestamps, and a `products` list; compatibility columns remain available to
the current scorer. The answer key is generated separately and reflects which
patterns are enabled.

The evaluation command generates 12,000 deals for each of five deterministic
seeds, scores them, and reports scenario-level precision/recall, false flags,
decoy outcomes, and rate-drift detection month:

```powershell
python -m engine evaluate --seeds 0 1 2 3 4
```

The command exits with a nonzero status if a planted scenario is missed, an
unexpected finding is emitted, or the Advisor 22 decoy is flagged.

The checked-in v2 CSV is an earlier 4,800-deal, four-store reference snapshot,
not the five-seed acceptance fixture. Its price/rate target cohorts are sparse
(9 and 8 rows), and 123 attached low-LTV GAP rows are labeled `clean`; therefore
its answer-key metrics are not comparable to the context-scale generator.
Do not weaken sample-size or statistical safeguards to force that snapshot to
match the expanded evaluation.

The generator is configurable, but the current rule/ML pipeline is still an
MVP: it uses the one primary-product opportunity represented on each deal row,
and does not yet support BISG weights, multiple attached products per deal,
VSC factory-warranty/eligibility checks, the MDE curve, or production-ready
out-of-sample model calibration. Generated five-seed results validate planted
patterns only; they do not establish real-world precision.

## Score a supplied CSV

```python
import pandas as pd

from engine.scoring import run_engine

deals = pd.read_csv("data/fairdesk_synthetic_deals_v2.csv")
flags = run_engine(deals, seed=0)
for flag in flags:
    print(flag.to_dict())
```

`planted_scenario` is accepted as synthetic metadata but is excluded from all
model predictors. The answer key is used only by the evaluation harness.
Generated-data metrics are not evidence of real-world performance, legal
compliance, or fairness.
