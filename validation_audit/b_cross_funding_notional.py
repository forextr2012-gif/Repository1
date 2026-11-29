"""Audit B/G for claim 2: re-run the best cross-venue variants with the project kernel and compare the
kernel's funding (fixed base qty since entry) with constant-notional funding on the same position path."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_cross_funding as X
from qal.backtest import carry
from qal.validation import stats
rep = json.loads((ROOT / "results/cross_funding/report.json").read_text())
out = {}
for va, vb in X.PAIRS:
    b = rep["pairs"][f"{va}_{vb}"]["best"]
    panels = {}
    for s in X.UNIVERSE:
        df, flag = X.build(s, va, vb)
        if len(df) > 24 * 120: panels[s] = df.dropna(subset=["pa", "pb"])
    idx = pd.DatetimeIndex(sorted(set().union(*[p.index for p in panels.values()])))
    t_tr, t_va = stats.chrono_split(idx, 0.5, 0.25); t0, t1 = idx.min(), idx.max() + pd.Timedelta(hours=1)
    rows = {sp: {"kern_fund": [], "const_fund": [], "kern_net": [], "cost": [], "basis": []} for sp in ["train", "valid", "holdout"]}
    for s, p in panels.items():
        pos = X.spread_signal(p, b["k"], b["e_in"], b["e_in"] * b["eo"])
        r = carry.run(p, pos, X.one_side_cost(va, vb, s), lev=2.0, kind="perp_perp")
        N = r["notional"]
        const = pd.Series(np.concatenate([[0], pos[:-1]]) * N * (p.frb - p.fra).to_numpy(), p.index)
        for sp, (a, z) in {"train": (t0, t_tr), "valid": (t_tr, t_va), "holdout": (t_va, t1)}.items():
            m = (p.index >= a) & (p.index < z)
            rows[sp]["kern_fund"].append(r["funding"][m].sum()); rows[sp]["const_fund"].append(const[m].sum())
            rows[sp]["kern_net"].append(r["pnl"][m].sum()); rows[sp]["cost"].append(r["cost"][m].sum()); rows[sp]["basis"].append(r["basis"][m].sum())
    res = {}
    for sp, d in rows.items():
        yrs = {"train": (t_tr - t0), "valid": (t_va - t_tr), "holdout": (t1 - t_va)}[sp].total_seconds() / (365 * 86400)
        res[sp] = {k: float(np.mean(v) / yrs) for k, v in d.items()}
        res[sp]["const_net"] = res[sp]["const_fund"] + res[sp]["basis"] - res[sp]["cost"]
    out[f"{va}_{vb}"] = res
    print(va, vb, b, {sp: {k: round(v * 100, 2) for k, v in d.items()} for sp, d in res.items()})
(ROOT / "validation_audit" / "b_cross_funding_notional.json").write_text(json.dumps(out, indent=1))
