"""Audit E: impact of reconstructed (flagged) Nov-2026 funding on the always-on carry holdout (project kernel)."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_funding_carry as R
from qal.backtest import carry
from qal.data import panel
from qal.validation import stats
T_VA, T1, TREC = pd.Timestamp("2026-02-27 18:15"), pd.Timestamp("2026-11-28 01:00"), pd.Timestamp("2026-11-01 00:00")
res = {}
for s in R.UNIVERSE:
    p = panel.carry_panel(s); res[s] = carry.run(p, np.ones(len(p)), R.cost_series(p, s, R.SIZE_PER_ASSET), lev=2.0)
def port(a, b, drop_rec_funding=False):
    d = []
    for s, r in res.items():
        pnl = r["pnl"].copy()
        if drop_rec_funding: pnl[pnl.index >= TREC] -= r["funding"][pnl.index >= TREC]
        d.append(carry.daily(pnl[(pnl.index >= a) & (pnl.index < b)]))
    return pd.concat(d, axis=1).fillna(0).mean(axis=1)
out = {"holdout_all": stats.annualized(port(T_VA, T1), 365),
       "holdout_excluding_recon_period": stats.annualized(port(T_VA, TREC), 365),
       "holdout_recon_funding_zeroed": stats.annualized(port(T_VA, T1, True), 365),
       "recon_period_funding_total_equalweight": float(np.mean([r["funding"][r["funding"].index >= TREC].sum() for r in res.values()])),
       "panel_flag_rows_in_holdout": int(panel.carry_panel("BTC").reconstructed.sum())}
print(json.dumps(out, indent=1))
(ROOT / "validation_audit" / "e_recon_impact.json").write_text(json.dumps(out, indent=1))
