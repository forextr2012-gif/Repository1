"""Audit C/D side-check: the hourly TS mean-reversion family loses heavily GROSS -> is its sign-inverse
(hourly breakout) a missed strategy? Counted as +1 trial (post-hoc; treat with suspicion)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_stat_alpha as S
from qal.backtest import portfolio as pf
from qal.validation import stats
P, FR, QV = S.load_panel(); R = P.pct_change(); c = S.costs(QV)
t_tr, t_va = stats.chrono_split(P.index, 0.5, 0.25)
span, z0 = 72, 3.0
dev = np.log(P / P.ewm(span=span).mean()); z = dev / dev.rolling(span * 10, min_periods=span * 5).std()
W = (np.sign(z) * (z.abs() > z0)).fillna(0.0).astype(float)
W = W.div(W.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
out = {}
for nm, cc in {"base": c, "zero": c * 0}.items():
    r = pf.run(W, R, FR, cc)
    for sp, (a, b) in {"train": (P.index.min(), t_tr), "valid": (t_tr, t_va), "holdout": (t_va, P.index.max())}.items():
        m = (r["net"].index >= a) & (r["net"].index < b)
        d = r["net"][m].resample("1D").sum()
        out[f"{nm}_{sp}"] = dict(ann=stats.annualized(d, 365), sharpe=stats.sharpe(d, 365),
                                 price=float(r["price"][m].sum()), cost=float(r["cost"][m].sum()), funding=float(r["funding"][m].sum()))
for k, v in out.items(): print(k, {a: round(b, 3) for a, b in v.items()})
(ROOT / "validation_audit" / "c_tsmr_inverted.json").write_text(json.dumps(out, indent=1, default=float))
