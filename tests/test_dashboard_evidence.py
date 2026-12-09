import json
from pathlib import Path

import pytest

from scripts.update_dashboard_evidence import ROOT, update_dashboard_evidence


def test_dashboard_evidence_uses_only_gate0_run_and_preserves_fitted_models(tmp_path):
    model_path = tmp_path / "model.json"
    original = json.loads((ROOT / "static" / "model.json").read_text(encoding="utf-8"))
    model_path.write_text(json.dumps(original), encoding="utf-8")

    update_dashboard_evidence(
        model_path,
        ROOT / "research" / "gate0_20261207_151001",
    )

    updated = json.loads(model_path.read_text(encoding="utf-8"))
    gate0 = ROOT / "research" / "gate0_20261207_151001"
    results = json.loads((gate0 / "results.json").read_text(encoding="utf-8"))
    significance = json.loads((gate0 / "significance.json").read_text(encoding="utf-8"))

    assert updated["models"] == original["models"]
    assert updated["results"] == results
    assert updated["significance"] == significance
    assert updated["selection_evidence"]["max_test_year"] == 2025
    assert max(updated["selection_evidence"]["test_years"]) == 2025
    assert updated["selection_evidence"]["2026_status"] == "inspected, not used for selection"


def test_dashboard_evidence_rejects_selection_after_2025(tmp_path):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir()
    model_path = tmp_path / "model.json"
    model_path.write_text("{}", encoding="utf-8")
    (evidence_dir / "results.json").write_text(json.dumps({
        "_metadata": {
            "selection_cutoff_year": 2026,
            "test_years": [2026],
            "label_end_cutoff": "2026-01-01 exclusive",
        }
    }), encoding="utf-8")
    (evidence_dir / "significance.json").write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="2025 selection cutoff"):
        update_dashboard_evidence(model_path, evidence_dir)


def test_public_dashboard_withholds_direction_probabilities_and_stock_forecasts():
    app = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    html = (ROOT / "static" / "index.html").read_text(encoding="utf-8")
    config = json.loads(
        (ROOT / "static" / "publication-config.json").read_text(encoding="utf-8")
    )["public_release_safeguards"]

    assert "0.479" not in app
    assert "Higher" not in app
    assert "Not higher" not in app
    assert "Rougher" not in app + html
    assert app.count("predict(") == 1
    assert "predict(volatilityModel" in app
    assert "Not shown: no demonstrated skill" in html
    assert "More volatile than the last 60 sessions (experimental)" in html
    assert config == {
        "enabled": True,
        "minimum_price_lag_days": 93,
        "show_per_stock_forecasts": False,
    }
