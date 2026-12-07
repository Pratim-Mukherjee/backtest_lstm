"""Screen alternate Hurst windows using development-only walk-forward folds."""

import argparse
import json
from pathlib import Path

from data import load_all
from experiment import DEVELOPMENT_LAST_TEST_YEAR, run, summarise
from features import BASE, HURST, panel
from significance import check

SHORT_HURST = [
    "h50", "h100", "h50_change", "h100_change", "h50_vol", "h100_vol",
    "h50_trend", "h100_trend", "mkt_h50", "mkt_h100",
]
FEATURE_SETS = (
    ("without_h", BASE),
    ("H128_H256", BASE + HURST),
    ("H50_H100", BASE + SHORT_HURST),
    ("hybrid", BASE + HURST + SHORT_HURST),
)
MODELS = ("logistic", "boosting")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?")
    parser.add_argument(
        "--max-test-year", type=int, default=DEVELOPMENT_LAST_TEST_YEAR
    )
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(__file__).with_name("hurst_window_output"),
    )
    args = parser.parse_args()

    results_path = args.output_dir / "results.json"
    predictions_path = args.output_dir / "predictions.pkl"
    if results_path.exists() or predictions_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing experiment output in {args.output_dir}"
        )

    print("Loading market data...", flush=True)
    data = load_all(args.data_dir)
    print("Calculating baseline and additional Hurst features...", flush=True)
    features = panel(data, additional_hurst_windows=(50, 100))
    print(
        f"Running {', '.join(MODELS)} through test year {args.max_test_year}...",
        flush=True,
    )
    predictions = run(
        features,
        MODELS,
        max_test_year=args.max_test_year,
        feature_sets=FEATURE_SETS,
    )
    metrics = summarise(
        predictions,
        MODELS,
        feature_set_names=tuple(name for name, _ in FEATURE_SETS),
    )
    comparisons = []
    for model in MODELS:
        for variant in ("H128_H256", "H50_H100", "hybrid"):
            comparisons.append((
                f"{model}|{variant}-vs-no-H",
                f"{model}|{variant}",
                f"{model}|without_h",
            ))
        for variant in ("H50_H100", "hybrid"):
            comparisons.append((
                f"{model}|{variant}-vs-H128_H256",
                f"{model}|{variant}",
                f"{model}|H128_H256",
            ))
    intervals = check(
        predictions,
        n_boot=args.bootstrap_samples,
        seed=args.seed,
        max_year=args.max_test_year,
        comparisons=comparisons,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions.to_pickle(predictions_path)
    results_path.write_text(
        json.dumps(
            {
                "_metadata": {
                    "test_years": sorted(
                        int(year) for year in predictions.date.dt.year.unique()
                    ),
                    "selection_cutoff_year": args.max_test_year,
                    "models": MODELS,
                    "feature_sets": [name for name, _ in FEATURE_SETS],
                    "bootstrap_samples": args.bootstrap_samples,
                    "seed": args.seed,
                },
                "metrics": metrics,
                "paired_auc_gain_intervals": intervals,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved development-only results to {results_path}")
    print(f"Saved paired predictions to {predictions_path}")


if __name__ == "__main__":
    main()
