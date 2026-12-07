"""How uncertain is a with/without-H difference? Resample whole quarters, since
neighbouring days and different stocks are strongly correlated."""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score


def _build_auc_quarter_tables(y, probability, quarter_codes, quarter_count):
    order = np.argsort(probability, kind="mergesort")
    sorted_probability = probability[order]
    score_groups = np.cumsum(
        np.r_[True, sorted_probability[1:] != sorted_probability[:-1]]
    ) - 1
    sorted_quarters = quarter_codes[order]
    sorted_y = y[order]
    shape = (int(score_groups[-1]) + 1, quarter_count)
    positive = np.zeros(shape, dtype=float)
    negative = np.zeros(shape, dtype=float)
    np.add.at(positive, (score_groups, sorted_quarters), sorted_y)
    np.add.at(negative, (score_groups, sorted_quarters), 1 - sorted_y)
    return positive, negative


def _weighted_auc(tables, quarter_multiplicity):
    positive = tables[0] @ quarter_multiplicity
    negative = tables[1] @ quarter_multiplicity
    positive_total = positive.sum()
    negative_total = negative.sum()
    if positive_total == 0 or negative_total == 0:
        return None
    negative_below = np.cumsum(negative) - negative
    concordant_pairs = np.sum(positive * (negative_below + 0.5 * negative))
    return float(concordant_pairs / (positive_total * negative_total))


def check(pr, n_boot=1000, seed=0, max_year=2025, comparisons=None):
    if comparisons is None:
        comparisons = [
            (model, f"{model}|with_h", f"{model}|without_h")
            for model in ("logistic", "boosting", "lstm")
        ]
    pr = pr.loc[pr.date.dt.year <= max_year].copy()
    rng = np.random.default_rng(seed)
    out = {}
    for target, g in pr.groupby("target"):
        by_year = {
            int(year): year_data
            for year, year_data in g.groupby(g.date.dt.year)
        }
        for comparison_name, a, b in comparisons:
            if a not in g.columns or b not in g.columns:
                continue
            yearly = {
                year: roc_auc_score(rows.y, rows[a]) - roc_auc_score(rows.y, rows[b])
                for year, rows in by_year.items()
                if rows.y.nunique() == 2
            }
            quarter_tables = {}
            for year, rows in by_year.items():
                quarter_codes, quarters = pd.factorize(
                    rows.date.dt.to_period("Q"), sort=True
                )
                quarter_tables[year] = (
                    len(quarters),
                    _build_auc_quarter_tables(
                        rows.y.to_numpy(),
                        rows[a].to_numpy(),
                        quarter_codes,
                        len(quarters),
                    ),
                    _build_auc_quarter_tables(
                        rows.y.to_numpy(),
                        rows[b].to_numpy(),
                        quarter_codes,
                        len(quarters),
                    ),
                )
            valid_years = list(yearly)
            boot = []
            for _ in range(n_boot):
                sampled_yearly = []
                sampled_years = rng.choice(valid_years, size=len(valid_years), replace=True)
                for year in sampled_years:
                    quarter_count, tables_a, tables_b = quarter_tables[year]
                    multiplicity = np.bincount(
                        rng.integers(0, quarter_count, quarter_count),
                        minlength=quarter_count,
                    )
                    auc_a = _weighted_auc(tables_a, multiplicity)
                    auc_b = _weighted_auc(tables_b, multiplicity)
                    if auc_a is not None and auc_b is not None:
                        sampled_yearly.append(auc_a - auc_b)
                if sampled_yearly:
                    boot.append(float(np.mean(sampled_yearly)))
            if not yearly or not boot:
                continue
            out[f"{target}|{comparison_name}"] = {
                "auc_gain": float(np.mean(list(yearly.values()))),
                "ci95": [float(value) for value in np.percentile(boot, [2.5, 97.5])],
                "years_better": int(sum(value > 0 for value in yearly.values())),
                "years": len(yearly),
                "first_test_year": min(yearly),
                "last_test_year": max(yearly),
                "bootstrap": "paired two-stage resampling of test years and calendar quarters",
            }
    return out

if __name__ == "__main__":
    here = Path(__file__).parent
    out = check(pd.read_pickle(here / "preds.pkl"))
    with (here / "significance.json").open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1, allow_nan=False)
    for k, v in out.items(): print(k, v)
