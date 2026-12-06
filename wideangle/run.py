"""Command line: score the dataset, write outputs, print the evaluation.

    python -m wideangle.run                               # score the shipped v4 CSV
    python -m wideangle.run --input my_deals.csv          # any CSV with the v4 columns
    python -m wideangle.run --seeds 42 999 7 123 2024     # multi-seed evaluation on fresh data
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import config as C
from .engine import run_engine
from .evaluate import evaluate
from .generate import generate_deals_v5 as generate_deals

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)


def score_csv(input_csv: Path, answer_key_csv: Path, out_dir: Path) -> dict:
    raw = pd.read_csv(input_csv)
    t0 = time.time()
    scored, flags = run_engine(raw)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "scored_deals.csv", index=False)
    flags.to_csv(out_dir / "flags.csv", index=False)

    print(f"Scored {len(scored):,} deals, {scored['advisor_id'].nunique()} advisors, "
          f"{scored['store_id'].nunique()} stores in {time.time() - t0:.1f}s -> {len(flags)} flags")
    print(flags[["severity_rank", "risk_category", "entity_id", "strength", "summary"]]
          .to_string(index=False))

    if C.LABEL_COL in raw.columns and answer_key_csv.exists():
        card, flags_eval, summary = evaluate(flags, pd.read_csv(answer_key_csv), raw)
        card.to_csv(out_dir / "scorecard.csv", index=False)
        flags_eval.to_csv(out_dir / "flags_evaluated.csv", index=False)
        print("\nScorecard (entity-level):")
        print(card[["scenario_id", "risk_category", "expected_entity", "outcome",
                    "onset_status", "flag_strength"]].to_string(index=False))
        extra = flags_eval[flags_eval["eval_class"] != "expected"]
        if not extra.empty:
            print("\nFlags beyond the answer key:")
            print(extra[["eval_class", "risk_category", "entity_id", "summary"]]
                  .to_string(index=False))
        print("\nSummary:", summary)
        return summary
    return {}


def multi_seed(seeds: list[int], out_dir: Path) -> pd.DataFrame:
    cards, summaries = [], []
    for seed in seeds:
        t0 = time.time()
        raw, key = generate_deals(seed=seed)
        _, flags = run_engine(raw)
        card, _, summary = evaluate(flags, key, raw)
        card["seed"] = seed
        cards.append(card)
        summaries.append({"seed": seed, **summary})
        print(f"seed {seed}: caught {summary['scenarios_caught']}, decoy_ok={summary['decoy_ok']}, "
              f"false_positive_flags={summary['flags_false_positive']}, "
              f"cross_category_flags={summary['flags_cross_category']} ({time.time() - t0:.0f}s)")

    allc = pd.concat(cards)
    hit = (allc.assign(correct=allc["outcome"].isin(["TP", "TN"]))
           .groupby(["scenario_id", "risk_category"])
           .agg(correct_runs=("correct", "sum"), runs=("correct", "size"),
                min_strength=("flag_strength", "min"))
           .reset_index())
    hit["hit_rate"] = (hit["correct_runs"] / hit["runs"]).round(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    hit.to_csv(out_dir / "multi_seed_hit_rate.csv", index=False)
    pd.DataFrame(summaries).to_csv(out_dir / "multi_seed_summary.csv", index=False)
    print("\nPer-scenario hit rate across seeds (S11: 'correct' = decoy NOT flagged):")
    print(hit.to_string(index=False))
    return hit


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Wide Angle engine")
    ap.add_argument("--input", type=Path, default=C.DEFAULT_DEALS_CSV)
    ap.add_argument("--answer-key", type=Path, default=C.DEFAULT_ANSWER_KEY_CSV)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", type=int, nargs="*",
                    help="generate fresh data for each seed and report per-scenario hit rates")
    args = ap.parse_args(argv)
    if args.seeds:
        multi_seed(args.seeds, args.out)
    else:
        score_csv(args.input, args.answer_key, args.out)


if __name__ == "__main__":
    main()
