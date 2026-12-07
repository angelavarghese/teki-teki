"""Command line: score the default v6 benchmark or an explicitly selected CSV."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from . import config as C
from .cache import write_cache_manifest
from .engine import run_engine
from .evaluate import evaluate, evaluate_v6
from .generate import generate_deals_v6

pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 70)


def score_csv(
    input_csv: Path,
    answer_key_csv: Path,
    out_dir: Path,
    reference_csv: Path | None = None,
    scenario_truth_csv: Path | None = None,
    profile_manifest_csv: Path | None = None,
) -> dict:
    raw = pd.read_csv(input_csv)
    reference = pd.read_csv(reference_csv) if reference_csv is not None else None
    t0 = time.time()
    scored, flags = run_engine(raw, reference_deals=reference)
    out_dir.mkdir(parents=True, exist_ok=True)
    scored.to_csv(out_dir / "scored_deals.csv", index=False)
    flags.to_csv(out_dir / "flags.csv", index=False)
    write_cache_manifest(
        out_dir / "engine_cache_manifest.json", input_csv, reference_csv
    )

    print(f"Scored {len(scored):,} deals, {scored['advisor_id'].nunique()} advisors, "
          f"{scored['store_id'].nunique()} stores in {time.time() - t0:.1f}s -> {len(flags)} flags")
    print(flags[["severity_rank", "risk_category", "entity_id", "strength", "summary"]]
          .to_string(index=False))

    if C.LABEL_COL in raw.columns and answer_key_csv.exists():
        answer_key = pd.read_csv(answer_key_csv)
        if scenario_truth_csv is not None and profile_manifest_csv is not None:
            card, flags_eval, summary, profile_summary = evaluate_v6(
                flags,
                answer_key,
                raw,
                pd.read_csv(scenario_truth_csv),
                pd.read_csv(profile_manifest_csv),
            )
            profile_summary.to_csv(out_dir / "profile_summary.csv", index=False)
        else:
            card, flags_eval, summary = evaluate(flags, answer_key, raw)
        card.to_csv(out_dir / "scorecard.csv", index=False)
        flags_eval.to_csv(out_dir / "flags_evaluated.csv", index=False)
        print("\nScorecard:")
        columns = ["scenario_id", "risk_category", "expected_entity", "outcome",
                   "onset_status", "flag_strength"]
        print(card[columns].to_string(index=False))
        extra = flags_eval[flags_eval["eval_class"] != "expected"]
        if not extra.empty:
            print("\nFlags beyond the answer key:")
            print(extra[["eval_class", "risk_category", "entity_id", "summary"]]
                  .to_string(index=False))
        print("\nSummary:", summary)
        if scenario_truth_csv is not None and profile_manifest_csv is not None:
            print("\nPer-profile summary:")
            print(profile_summary.to_string(index=False))
        return summary
    return {}


def multi_seed(seeds: list[int], out_dir: Path) -> pd.DataFrame:
    cards, summaries, profile_summaries = [], [], []
    for seed in seeds:
        t0 = time.time()
        benchmark = generate_deals_v6(seed=seed)
        _, flags = run_engine(
            benchmark.evaluation_deals,
            reference_deals=benchmark.reference_deals,
        )
        card, _, summary, profile_summary = evaluate_v6(
            flags,
            benchmark.answer_key,
            benchmark.evaluation_deals,
            benchmark.scenario_truth,
            benchmark.profile_manifest,
        )
        card["seed"] = seed
        profile_summary["seed"] = seed
        cards.append(card)
        summaries.append({"seed": seed, **summary})
        profile_summaries.append(profile_summary)
        print(
            f"seed {seed}: scenarios={summary['scenarios_caught']}, "
            f"exact_precision={summary['exact_flag_precision']}, "
            f"relevance_precision={summary['flag_relevance_precision']}, "
            f"false_positive_flags={summary['flags_false_positive']}, "
            f"cross_category_flags={summary['flags_cross_category']} "
            f"({time.time() - t0:.0f}s)"
        )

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
    pd.concat(profile_summaries, ignore_index=True).to_csv(
        out_dir / "multi_seed_profile_summary.csv", index=False
    )
    print("\nPer-scenario hit rate across seeds:")
    print(hit.to_string(index=False))
    return hit


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Wide Angle engine")
    ap.add_argument("--input", type=Path, default=C.DEFAULT_DEALS_CSV)
    ap.add_argument("--answer-key", type=Path, default=C.DEFAULT_ANSWER_KEY_CSV)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--scenario-truth", type=Path)
    ap.add_argument("--profile-manifest", type=Path)
    ap.add_argument("--out", type=Path, default=C.DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", type=int, nargs="*",
                    help="generate fresh data for each seed and report per-scenario hit rates")
    args = ap.parse_args(argv)
    if args.seeds:
        multi_seed(args.seeds, args.out)
    else:
        default_v6 = (
            args.input.resolve() == C.V6_DEALS_CSV.resolve()
            and args.answer_key.resolve() == C.V6_ANSWER_KEY_CSV.resolve()
        )
        score_csv(
            args.input,
            args.answer_key,
            args.out,
            reference_csv=args.reference or (
                C.V6_REFERENCE_DEALS_CSV if default_v6 else None
            ),
            scenario_truth_csv=args.scenario_truth or (
                C.V6_SCENARIO_TRUTH_CSV if default_v6 else None
            ),
            profile_manifest_csv=args.profile_manifest or (
                C.V6_PROFILE_MANIFEST_CSV if default_v6 else None
            ),
        )


if __name__ == "__main__":
    main()
