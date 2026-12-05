"""Fit calibrated pooled forecast models and write the dashboard artifact."""

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from data import load_all
from features import panel, BASE, HURST
from universe import STOCKS


ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DAYS = 183
VALIDATION_DAYS = 183
LABEL_GAP_DAYS = 35
TARGET_HORIZONS = {"up5": 5, "up20": 20, "volup": 10}


def _metrics(y, probability, dates):
    probability = np.clip(probability, 1e-6, 1 - 1e-6)
    auc = float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None
    return {
        "n": int(len(y)),
        "n_trading_days": int(pd.Series(dates).nunique()),
        "base_rate": float(np.mean(y)),
        "auc": auc,
        "brier": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
    }


def _assert_no_label_overlap(frame, target, train_mask, calibration_mask, validation_mask):
    horizon = TARGET_HORIZONS[target]
    label_end = frame.groupby("symbol", sort=False)["date"].shift(-horizon)
    segments = (
        ("training", train_mask, "calibration", calibration_mask),
        ("calibration", calibration_mask, "holdout", validation_mask),
    )
    for earlier_name, earlier_mask, later_name, later_mask in segments:
        last_label_date = label_end.loc[earlier_mask].max()
        first_later_date = frame.loc[later_mask, "date"].min()
        if pd.notna(last_label_date) and pd.notna(first_later_date) and last_label_date >= first_later_date:
            raise RuntimeError(
                f"{target} {earlier_name} labels overlap the {later_name} period "
                f"({last_label_date.date()} >= {first_later_date.date()})"
            )


def _fit_forecast(frame, target, cols, latest):
    dates = frame["date"]
    validation_start = latest - pd.Timedelta(days=VALIDATION_DAYS)
    calibration_end = validation_start - pd.Timedelta(days=LABEL_GAP_DAYS)
    calibration_start = calibration_end - pd.Timedelta(days=CALIBRATION_DAYS)
    training_end = calibration_start - pd.Timedelta(days=LABEL_GAP_DAYS)

    known = frame[target].notna()
    train_mask = known & (dates <= training_end)
    calibration_mask = known & (dates >= calibration_start) & (dates <= calibration_end)
    validation_mask = known & (dates >= validation_start) & (dates <= latest)
    if train_mask.sum() < 1000 or calibration_mask.sum() < 100 or validation_mask.sum() < 100:
        raise RuntimeError(f"Insufficient chronological data to train and validate {target}")
    _assert_no_label_overlap(
        frame, target, train_mask, calibration_mask, validation_mask
    )

    raw = frame[cols].to_numpy(dtype=float)
    y = frame[target].fillna(0).to_numpy(dtype=int)
    if np.unique(y[train_mask]).size < 2 or np.unique(y[calibration_mask]).size < 2:
        raise RuntimeError(f"Training and calibration windows need both classes for {target}")
    x_train = raw[train_mask]
    mu = x_train.mean(axis=0)
    sd = x_train.std(axis=0) + 1e-9
    x_scaled = np.clip((raw - mu) / sd, -5, 5)

    estimator = LogisticRegression(C=0.01, max_iter=2000, random_state=0)
    estimator.fit(x_scaled[train_mask], y[train_mask])

    cal_logits = estimator.decision_function(x_scaled[calibration_mask]).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, max_iter=2000, random_state=0)
    calibrator.fit(cal_logits, y[calibration_mask])

    val_logits = estimator.decision_function(x_scaled[validation_mask]).reshape(-1, 1)
    val_probability = calibrator.predict_proba(val_logits)[:, 1]
    metrics = _metrics(
        y[validation_mask],
        val_probability,
        frame.loc[validation_mask, "date"],
    )

    return {
        "mean": mu.tolist(),
        "std": sd.tolist(),
        "weights": estimator.coef_[0].tolist(),
        "bias": float(estimator.intercept_[0]),
        "calibration": {
            "slope": float(calibrator.coef_[0, 0]),
            "bias": float(calibrator.intercept_[0]),
            "fit_start": str(frame.loc[calibration_mask, "date"].min().date()),
            "fit_end": str(frame.loc[calibration_mask, "date"].max().date()),
            "validation_start": str(frame.loc[validation_mask, "date"].min().date()),
            "validation_end": str(frame.loc[validation_mask, "date"].max().date()),
            "validation": metrics,
        },
        "base_rate": float(y[train_mask].mean()),
        "training_end": str(frame.loc[train_mask, "date"].max().date()),
    }


def main(folder=None):
    data = load_all(folder)
    frame = panel(data).sort_values(["symbol", "date"]).reset_index(drop=True)
    cols = BASE + HURST
    latest = max(df.index.max() for df in data.values())
    targets = ("up5", "up20", "volup")
    models = {target: _fit_forecast(frame, target, cols, latest) for target in targets}

    research_dir = Path(__file__).parent
    results_path = research_dir / "results.json"
    significance_path = research_dir / "significance.json"
    if not results_path.exists() or not significance_path.exists():
        raise RuntimeError("Run the walk-forward experiment and significance analysis first")

    artifact = {
        "available": True,
        "features": cols,
        "trained_through": max(
            models[target]["training_end"] for target in models
        ),
        "calibrated_through": max(
            models[target]["calibration"]["fit_end"] for target in models
        ),
        "latest_market_observation": str(pd.Timestamp(latest).date()),
        "source": "eod2_data public daily NSE repository",
        "stocks": STOCKS,
        "models": models,
        "results": json.loads(results_path.read_text(encoding="utf-8")),
        "significance": json.loads(significance_path.read_text(encoding="utf-8")),
        "validation_design": {
            "method": "Chronological train, calibration, and holdout validation",
            "label_gap_calendar_days": LABEL_GAP_DAYS,
            "label_overlap_check": "Per-symbol label end dates are verified to precede the next split.",
            "calibration_days": CALIBRATION_DAYS,
            "validation_days": VALIDATION_DAYS,
            "price_targets": {
                "up5": "Close higher than current close after 5 sessions",
                "up20": "Close higher than current close after 20 sessions",
            },
            "volatility_target": "10-session realized volatility exceeds trailing 60-session volatility",
        },
    }
    output = ROOT / "static" / "model.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=output.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2, allow_nan=False)
        os.replace(temporary, output)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    print(
        "Wrote", output,
        "| trained through", artifact["trained_through"],
        "| calibrated through", artifact["calibrated_through"],
        "| latest market observation", artifact["latest_market_observation"],
    )


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
