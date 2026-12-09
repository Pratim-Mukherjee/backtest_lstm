"""Refresh dashboard research evidence from an existing, consumed-safe run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN = ROOT / "research" / "gate0_20261207_151001"
DEFAULT_MODEL = ROOT / "static" / "model.json"


def update_dashboard_evidence(model_path: Path, evidence_dir: Path) -> None:
    results_path = evidence_dir / "results.json"
    significance_path = evidence_dir / "significance.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    significance = json.loads(significance_path.read_text(encoding="utf-8"))
    metadata = results.get("_metadata")
    if not isinstance(metadata, dict) or metadata.get("selection_cutoff_year") != 2025:
        raise ValueError("Evidence must be a Gate 0 run with a 2025 selection cutoff.")
    test_years = metadata.get("test_years")
    if not isinstance(test_years, list) or not test_years or max(test_years) > 2025:
        raise ValueError("Evidence includes a test year after 2025.")
    if metadata.get("label_end_cutoff") != "2026-01-01 exclusive":
        raise ValueError("Evidence does not certify the 2026 label-end cutoff.")

    artifact = json.loads(model_path.read_text(encoding="utf-8"))
    artifact["results"] = results
    artifact["significance"] = significance
    artifact["selection_evidence"] = {
        "source": str(evidence_dir.relative_to(ROOT)).replace("\\", "/"),
        "max_test_year": 2025,
        "test_years": test_years,
        "latest_test_observation": metadata.get("latest_test_observation"),
        "2026_status": "inspected, not used for selection",
    }

    fd, temporary = tempfile.mkstemp(dir=model_path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(artifact, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(temporary, model_path)
    except Exception:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate0-run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    update_dashboard_evidence(args.model.resolve(), args.gate0_run.resolve())
    print(f"Updated dashboard evidence in {args.model.resolve()}")


if __name__ == "__main__":
    main()
