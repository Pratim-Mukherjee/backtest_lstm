"""Walk-forward test: does adding Hurst features improve out-of-sample forecasts?

Each test year is predicted by a model trained only on earlier data, leaving a gap so that
no training label overlaps the test year. Every model is run with and without Hurst features.
"""
import json, os, sys
import argparse
from pathlib import Path
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, log_loss
from data import load_all
from features import panel, BASE, HURST

TARGETS = {"up5": 5, "up20": 20, "volup": 10}
FIRST_TEST_YEAR = 2019
DEVELOPMENT_LAST_TEST_YEAR = 2025
SEQ = 30

def split(p, target, year):
    dates = np.sort(p.date.unique())
    first = np.searchsorted(dates, np.datetime64(f"{year}-01-01"))
    cut = dates[first - TARGETS[target] - 1]
    known = p[target].notna()
    return known & (p.date <= cut), known & (p.date.dt.year == year)

def scale(train, x):
    mu, sd = train.mean(0), train.std(0) + 1e-9
    return np.clip((x - mu) / sd, -5, 5), mu, sd

def fit_lstm(X, idx_tr, y, idx_te, seed=0):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    def seqs(idx): return X[idx[:, None] + np.arange(-SEQ + 1, 1)[None, :]]
    m = tf.keras.Sequential([tf.keras.layers.Input((SEQ, X.shape[1])), tf.keras.layers.LSTM(16),
                             tf.keras.layers.Dropout(0.3), tf.keras.layers.Dense(1, activation="sigmoid")])
    m.compile(tf.keras.optimizers.Adam(2e-3), "binary_crossentropy")
    m.fit(seqs(idx_tr), y[idx_tr], epochs=3, batch_size=512, verbose=0, shuffle=True)
    return m.predict(seqs(idx_te), batch_size=2048, verbose=0)[:, 0]

def run(p, models, max_test_year=DEVELOPMENT_LAST_TEST_YEAR, feature_sets=None):
    if feature_sets is None:
        feature_sets = (("without_h", BASE), ("with_h", BASE + HURST))
    p = p.sort_values(["symbol", "date"]).reset_index(drop=True)
    has_seq = (p.groupby("symbol").cumcount() >= SEQ - 1).to_numpy()
    last_test_year = min(int(p.date.max().year), max_test_year)
    years = range(FIRST_TEST_YEAR, last_test_year + 1)
    rows, preds = [], []
    for target in TARGETS:
        y = p[target].to_numpy()
        for year in years:
            tr, te = split(p, target, year)
            tr, te = tr.to_numpy() & has_seq, te.to_numpy() & has_seq
            if te.sum() == 0: continue
            base_rate = y[tr].mean()
            out = p.loc[te, ["date", "symbol", target]].rename(columns={target: "y"})
            out["target"], out["base"] = target, base_rate
            for fs, cols in feature_sets:
                raw = p[cols].to_numpy(float)
                X = scale(raw[tr], raw)[0].astype("float32")
                for name in models:
                    if name == "logistic":
                        pr = LogisticRegression(C=0.01, max_iter=2000, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                    elif name == "boosting":
                        pr = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.03, max_depth=3,
                              min_samples_leaf=500, l2_regularization=5, early_stopping=False,
                              random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                    else:
                        pr = fit_lstm(X, np.flatnonzero(tr), y.astype("float32"), np.flatnonzero(te))
                    out[f"{name}|{fs}"] = pr
            preds.append(out)
            print(target, year, "done", flush=True)
    return pd.concat(preds)

def summarise(pr, models, feature_set_names=("without_h", "with_h")):
    res = {}
    for target, g in pr.groupby("target"):
        y = g.y.to_numpy()
        base_acc = ((g.base > 0.5) == (y == 1)).mean()
        res[target] = {
            "n": int(len(g)),
            "n_trading_days": int(g.date.nunique()),
            "date_start": str(g.date.min().date()),
            "date_end": str(g.date.max().date()),
            "base_rate": float(g.base.mean()),
            "observed_rate": float(y.mean()),
            "always_majority_accuracy": float(base_acc),
            "base_rate_logloss": float(log_loss(y, g.base)),
        }
        for name in models:
            for fs in feature_set_names:
                q = g[f"{name}|{fs}"].clip(1e-6, 1 - 1e-6)
                by_year = [
                    roc_auc_score(h.y, h[f"{name}|{fs}"])
                    for _, h in g.groupby(g.date.dt.year)
                    if h.y.nunique() == 2
                ]
                res[target][f"{name}|{fs}"] = {"accuracy": float(((q > 0.5) == (y == 1)).mean()),
                    "auc": float(np.mean(by_year)) if by_year else None,
                    "auc_by_year": [float(a) for a in by_year],
                    "average_precision": float(average_precision_score(y, q)),
                    "brier": float(brier_score_loss(y, q)),
                    "logloss": float(log_loss(y, q)),
                    "calibration_error_10": expected_calibration_error(y, q),
                    "n": int(len(g)),
                    "n_trading_days": int(g.date.nunique()),
                    "date_start": str(g.date.min().date()),
                    "date_end": str(g.date.max().date())}
    return res


def expected_calibration_error(y, probability, bins=10):
    y = np.asarray(y, dtype=float)
    probability = np.asarray(probability, dtype=float)
    bin_ids = np.minimum(np.digitize(probability, np.linspace(0, 1, bins + 1)[1:-1]), bins - 1)
    return float(sum(
        np.mean(bin_ids == index)
        * abs(np.mean(probability[bin_ids == index]) - np.mean(y[bin_ids == index]))
        for index in range(bins)
        if np.any(bin_ids == index)
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?")
    parser.add_argument("--summarise-existing", action="store_true")
    parser.add_argument("--max-test-year", type=int, default=DEVELOPMENT_LAST_TEST_YEAR)
    args = parser.parse_args()
    models = ["logistic", "boosting", "lstm"]
    if args.summarise_existing:
        pr = pd.read_pickle(Path(__file__).with_name("preds.pkl"))
        pr = pr.loc[pr.date.dt.year <= args.max_test_year].copy()
    else:
        data = load_all(args.data_dir)
        p = panel(data)
        pr = run(p, models, max_test_year=args.max_test_year)
        pr.to_pickle(Path(__file__).with_name("preds.pkl"))
    res = summarise(pr, models)
    res["_metadata"] = {
        "test_years": sorted(int(year) for year in pr.date.dt.year.unique()),
        "latest_test_observation": str(pr.date.max().date()),
        "models": models,
        "selection_cutoff_year": args.max_test_year,
    }
    with Path(__file__).with_name("results.json").open("w", encoding="utf-8") as handle:
        json.dump(res, handle, indent=1, allow_nan=False)
    for t in TARGETS:
        r = res[t]
        print(f"\n== {t}: n={r['n']} majority acc={r['always_majority_accuracy']:.4f} base logloss={r['base_rate_logloss']:.4f}")
        for k, v in r.items():
            if isinstance(v, dict):
                print(f"  {k:22s} acc={v['accuracy']:.4f} auc={v['auc']:.4f} ll={v['logloss']:.4f}")
