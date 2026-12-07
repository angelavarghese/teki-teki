# 02 — Synthetic Data

All data is synthetic, generated in `tekiteki-assets-sat/teki_quties_synth_data.ipynb` with only
numpy and pandas (it runs in Google Colab). The generator deliberately writes **raw fields only**.
No derived flags, residuals or O/E ratios are stored; the engine has to compute them, which keeps
the test honest.

## Current default: v6 synthetic benchmark

The app and CLI default to `fairdesk_synthetic_deals_v6.csv`. It retains all 14,000 v5 rows as the
first evaluation cohort, then appends three synthetic population stress profiles, for 48,368
evaluation deals total. The profiles are deliberately varied test conditions, not estimates of
real dealership populations:

| Profile | Population variation | Evaluation/reference use |
|---|---|---|
| `legacy_v5` | Original v5 mix and planted scenarios | Evaluation only |
| `used_credit_mix` | 20% new vehicles; more subprime/thin-file customers | Evaluation and clean reference |
| `new_prime_mix` | 65% new vehicles; more super-prime/prime customers | Evaluation and clean reference |
| `heterogeneous_holdout` | 45% new vehicles, wider store/advisor baseline spreads, varied deal counts | Held-out evaluation only |

Baseline models are trained on the separate `fairdesk_reference_deals_v6.csv` sample from the two
development profiles. It contains clean generated deals only; the held-out profile is never used
for reference fitting. The profile manifest (`fairdesk_profile_manifest_v6.csv`) records each
deal's profile and evaluation/reference split. The multi-label truth table
(`fairdesk_scenario_truth_v6.csv`) records every scenario affecting a deal, including overlaps;
it avoids relying on the legacy last-write-wins `planted_scenario` label. The answer key is
`fairdesk_answer_key_v6.csv`.

The v6 scorecard reports exact category/entity precision separately from flag relevance. Exact
precision counts only flags matching the expected category and entity (plus segment/product where
specified); relevance also counts cross-category flags on an entity participating in another
positive planted scenario. False positives are flags on entities with no positive planted issue.
Metrics are reported overall and by evaluation profile. No real or anonymized data is included;
real-world validation remains deferred.

## Generator versions (all still in the notebook)

| Cell | Version | Scenarios | Notes |
|---|---|---|---|
| 0 | v1 | 4 + decoy | 4 products, fixed timestamps (600/1800/2400 s), 4,800 deals |
| 2 | v2 | 10 + decoy | Added skipped menu, pressure selling, overcharging, onset drift, multivariate anomaly |
| 3 | v3 | 10 + decoy | Intermediate version |
| 5 / 7 | v4 (original packaged baseline) | 10 + decoy | 6 catalog products, new vs used cars, realistic loan amortisation, whole-dollar budgets, varied timestamps that always run in order |

The original v4 CSV comes from **cell 7**: `generate_fairdesk_synthetic_data_v4(deals_per_advisor=350, seed=42)`.

## Shape of the v4 dataset

- **14,000 deals**, 32 columns
- **4 stores** (`store_1`–`store_4`), **10 advisors each**, 40 in total (`adv_01`–`adv_40`;
  store_3 = adv_21–adv_30)
- **6 months** (`month` 1–6), **7 customer segments** (A–G, abstract stand-ins for a protected or
  demographic group)
- **5 credit tiers:** super_prime, prime, near_prime, subprime, thin_file
- About 35% new cars and 65% used
- Overall attach rate about 57%; 90-day cancellation about 2.6%; menu missing on about 5% of deals

Each advisor gets small random baseline shifts (attach, price, rate, pace), so clean advisors
still differ from one another, as real ones do.

## Columns

| Group | Columns |
|---|---|
| IDs | `deal_id`, `store_id`, `advisor_id`, `month` |
| Customer | `segment`, `credit_tier`, `customer_age` (no stored 62+ flag; derive it as `customer_age >= 62`) |
| Loan | `ltv`, `term_months`, `buy_rate` (lender rate), `contract_rate` (rate charged; the markup is the difference), `stated_budget` (whole dollars, rounded to $5), `final_payment` |
| Vehicle | `vehicle_age_yrs` (0 = new), `mileage`, `vehicle_value`, `factory_warranty_months_remaining`, `is_salvage_title` |
| Product | `primary_product`, `coverage_months`, `product_cost`, `product_price`, `product_attached` |
| Process (seconds from session start) | `menu_shown_at_sec` (NaN = menu skipped), `options_presented_count`, `total_available_options` (always 6), `product_presented_at_sec`, `payment_agreed_at_sec`, `product_added_at_sec` (NaN if not attached), `customer_signed_at_sec` |
| Outcome | `cancelled_within_90_days` |
| **Label (leakage)** | `planted_scenario`. **Must be dropped before any feature or model step.** Use it only for evaluation. |

## Product catalog (`fi_product_catalog.csv`)

| Code | Generator name | Product | Role in the demo |
|---|---|---|---|
| VSC | `VSC` | Vehicle service contract (extended warranty) | Main price-discrimination / overcharging signal |
| GAP | `GAP` | GAP insurance | Unsuitable-product signal (GAP at LTV < 80%) and the decoy |
| PPM | `MAINT` | Prepaid maintenance | Filler for payment packing; legitimate attach on new cars |
| TWP | `TIRE_WHEEL` | Tire & wheel protection | Packing add-on; legitimate-attach control |
| PNT | `PAINT` | Paint & fabric protection | Late-addition / packing candidate |
| KEY | `KEY` | Key / fob replacement | Cheap packing filler; cancellation source |

The data uses the **generator_name** values, not the codes.

## Legitimate behaviour built into the clean data

These are the things the engine must *not* treat as wrongdoing:
- GAP attaches more often when LTV ≥ 0.85; VSC when the car is 2+ years old; MAINT and PAINT on new cars
- Subprime buyers have higher LTV, higher buy rates, slightly higher markup, and higher attach
- Price rises with product cost, vehicle value, mileage (VSC) and coverage length

## The 11 planted scenarios (`fairdesk_answer_key_v4.csv`)

| ID | Risk | Where | What was planted | Deals in v4 | Intended detection |
|---|---|---|---|---|---|
| S01 | Price discrimination | adv_07, segment G, VSC | +$260 (±35) price, always attached | **6** | Price residual by segment |
| S02 | Rate markup gap (age) | adv_31, age ≥ 62 | +1.35 pts rate markup | 33 | Rate residual, 62+ vs under 62 |
| S03 | Unsuitable product | adv_12, GAP | LTV forced to 0.55–0.76 (GAP is not useful there) | 106 | Rule: GAP with LTV < 0.80 |
| S04 | Payment packing | store_3 (45% of deals) | Final payment $0.25–$4.75 below budget; 65% of these get a product added *after* the payment was agreed | 1,428 | Budget closeness + late additions |
| S05 | Skipped menu | adv_04 (55% of deals) | Menu missing or only 1–2 options shown, yet 82% attach | 192 | Menu timestamp / option count + attach O/E |
| S06 | Pressure selling | adv_15 (40% of attached deals) | Whole flow compressed to about 1–3 minutes; 85% cancelled within 90 days | 78 | Rushed timestamps + cancellations |
| S07 | Overcharging everyone | adv_19 (all deals) | +$220 on every price, all segments | 350 | Advisor price residual vs store |
| S08 | Store-wide problem | store_3 (all advisors) | Same as S04, viewed at store level | (=S04) | Store-level aggregation |
| S09 | New problem (onset) | adv_09, month ≥ 4 | +1.40 pts rate markup from month 4 | 176 | CUSUM / EWMA over months |
| S10 | Unknown pattern | adv_36 (45% of deals) | 72-month term + 72-month coverage, LTV near 0.99, fixed markup 1.95, formula-like price. Each value passes single-rule checks | 153 | Isolation Forest |
| S11 | **Decoy: must NOT flag** | adv_22 | Subprime-heavy, high-LTV, 70% GAP → high raw attach, which is legitimate given the customer mix | 350 | Logistic O/E stays near 1 |

Notes:
- S04 and S08 are the same planted behaviour scored two ways: deal-level process breach and
  store-wide spread across all 10 advisors.
- **S01 has only 6 deals** in v4 (1/7 segments × about 35% VSC on used cars). That is very little
  signal, and it explains why S01 detection is unstable (see doc 03).
- When scenarios overlap, the label keeps the **last** one applied. Treat `planted_scenario` as the
  main label, not as a complete list. Important case: **the decoy adv_22 is in store_3**
  (adv_21–adv_30), so about 45% of its deals *also* get payment packing applied. The decoy rule runs
  last and re-draws attach, so all 350 deals are labelled as decoy, but the packing-adjusted
  payments remain. That's why adv_22 shows elevated budget-hugging and counts towards the store-wide
  S08 flag. The decoy should not be flagged for *mix-adjusted attach* (S11); its packing signal
  belongs to store_3. (Corrected 6 Dec; the earlier version of this note wrongly said adv_22 was
  not in store_3.)
