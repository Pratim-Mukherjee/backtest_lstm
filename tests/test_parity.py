import json, subprocess, sys
import shutil
from pathlib import Path
import pytest
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parents[1] / "research"))
from features import stock_features

def test_browser_matches_python(tmp_path):
    if shutil.which("node") is None:
        pytest.skip("Node.js is required for Python/browser feature parity.")
    g = np.random.default_rng(3); n = 420
    c = 100 * np.exp(np.cumsum(g.normal(0, .015, n)))
    df = pd.DataFrame({"Open": c, "High": c*(1+g.random(n)/50), "Low": c*(1-g.random(n)/50), "Close": c,
                       "Volume": g.integers(1000, 90000, n)}, index=pd.bdate_range("2020-01-01", periods=n))
    df.rename_axis("Date").to_csv(tmp_path / "p.csv", float_format="%.17g")
    f = stock_features(df)
    rows = {str(i): {k: (None if pd.isna(v) else float(v)) for k, v in f.iloc[i].items()} for i in (270, 300, 360, 419)}
    (tmp_path / "e.json").write_text(json.dumps(rows))
    subprocess.run(["node", str(Path(__file__).with_name("parity.mjs")), str(tmp_path / "p.csv"), str(tmp_path / "e.json")], check=True)
