"""How uncertain is a with/without-H difference? Resample whole quarters, since
neighbouring days and different stocks are strongly correlated."""
from pathlib import Path
import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

def check(pr, n_boot=1000, seed=0):
    g_rng = np.random.default_rng(seed)
    out = {}
    for target, g in pr.groupby("target"):
        blocks = [b for _, b in g.groupby(g.date.dt.to_period("Q"))]
        picks = [g_rng.integers(0, len(blocks), len(blocks)) for _ in range(n_boot)]
        for m in ("logistic", "boosting", "lstm"):
            a, b = f"{m}|with_h", f"{m}|without_h"
            def diff(d):  # mean yearly AUC difference is computed per drawn sample, pooled by rank within year
                return roc_auc_score(d.y, d["ra"]) - roc_auc_score(d.y, d["rb"])
            ranked = [x.assign(year=x.date.dt.year) for x in blocks]
            allg = pd.concat(ranked)
            allg["ra"] = allg.groupby("year")[a].rank(pct=True)
            allg["rb"] = allg.groupby("year")[b].rank(pct=True)
            parts = [x for _, x in allg.groupby(allg.date.dt.to_period("Q"))]
            boot = [diff(pd.concat([parts[i] for i in pk])) for pk in picks]
            yearly = [roc_auc_score(h.y, h[a]) - roc_auc_score(h.y, h[b]) for _, h in g.groupby(g.date.dt.year)]
            out[f"{target}|{m}"] = {"auc_gain": float(np.mean(yearly)), "ci95": [float(v) for v in np.percentile(boot, [2.5, 97.5])],
                                    "years_better": int(sum(v > 0 for v in yearly)), "years": len(yearly)}
    return out

if __name__ == "__main__":
    here = Path(__file__).parent
    out = check(pd.read_pickle(here / "preds.pkl"))
    with (here / "significance.json").open("w", encoding="utf-8") as handle:
        json.dump(out, handle, indent=1, allow_nan=False)
    for k, v in out.items(): print(k, v)
