"""Refresh NSE data, run walk-forward comparisons, then fit dashboard forecasts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESEARCH = ROOT / "research"
DATA_CACHE = ROOT / "data" / "raw" / "eod2"


def main() -> None:
    sys.path.insert(0, str(RESEARCH))
    from data import load_all

    DATA_CACHE.mkdir(parents=True, exist_ok=True)
    print("Downloading and validating the latest available daily NSE data...", flush=True)
    data = load_all()
    for symbol, frame in data.items():
        frame.to_csv(DATA_CACHE / f"{symbol}.csv", index_label="Date")

    commands = [
        [
            sys.executable,
            str(RESEARCH / "experiment.py"),
            str(DATA_CACHE),
            "--max-test-year",
            "2025",
        ],
        [sys.executable, str(RESEARCH / "significance.py")],
        [sys.executable, str(RESEARCH / "train.py"), str(DATA_CACHE)],
    ]
    for command in commands:
        subprocess.run(command, cwd=RESEARCH, check=True)
    print(
        "\nTraining complete. Start the dashboard with:\n"
        "  python -m uvicorn app:app --reload",
        flush=True,
    )


if __name__ == "__main__":
    main()
