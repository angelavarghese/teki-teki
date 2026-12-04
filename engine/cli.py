from __future__ import annotations

import argparse
import json

from engine.evaluation import evaluate_seeds


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the synthetic F&I review engine.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Score planted patterns over deterministic seeds."
    )
    evaluate_parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    evaluate_parser.add_argument("--deals", type=int, default=12_000)
    args = parser.parse_args()

    reports = evaluate_seeds(args.seeds, n_deals=args.deals)
    print(json.dumps(reports, indent=2, sort_keys=True))
    return int(
        any(
            report["missed_scenarios"]
            or report["false_positive_count"]
            or report["decoy_flagged"]
            for report in reports
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
