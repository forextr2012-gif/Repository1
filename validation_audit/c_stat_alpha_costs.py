"""Audit C: would cheaper execution (VIP/maker/BNB discount, or zero cost) flip any rejected
stat-alpha family? Uses the TRAIN-selected params from results/stat_alpha/report.json and the
project's own weight constructions (copied verbatim from scripts/research_stat_alpha.py main())."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "scripts"))
import research_stat_alpha as S
from qal.backtest import portfolio as pf
from qal.validation import stats

rep = json.loads((ROOT / "results/stat_alpha/report.json").read_text())
P, FR, QV = S.load_panel(); R = P.pct_change()
t_tr, t_va = stats.chrono_split(P.index, 0.5, 0.25)
c = S.costs(QV)
fee = 0.0005
Pd = P.resample("1D").last(); FRd = FR.resample("1D").sum(); Rd = Pd.pct_change()
def mom(L, H, frac): return pf.xs_rank_weights(Pd.pct_change(L), frac, H)
def rev(L, H, frac): return -mom(L, H, frac)
def fcarry(L, H, frac): return pf.xs_rank_weights(-FRd.rolling(L).sum(), frac, H)
def tsmr(span, z0):
    dev = np.log(P / P.ewm(span=span).mean()); z = dev / dev.rolling(span * 10, min_periods=span * 5).std()
    W = (-np.sign(z) * (z.abs() > z0)).fillna(0.0).astype(float)
    return W.div(W.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
def leadlag(win, thr):
    rb = R["BTC"]; W = pd.DataFrame(0.0, index=R.index, columns=R.columns)
    for a in [x for x in R.columns if x != "BTC"]:
        cov = (R[a] * rb.shift(1)).rolling(win).mean(); beta = cov / (rb.shift(1) ** 2).rolling(win).mean()
        sig = beta * rb; W[a] = np.sign(sig) * (sig.abs() > thr)
    return W.div(W.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
fams = {"xs_momentum": (mom, Rd, FRd), "xs_reversal": (rev, Rd, FRd), "xs_funding_carry": (fcarry, Rd, FRd),
        "ts_meanrev_1h": (tsmr, R, FR), "lead_lag_btc": (leadlag, R, FR),
        "pairs_coint": (lambda form_days, z_in: S.pairs_walk_forward(P, FR, c, form_days, 30, z_in), R, FR)}
# cost scenarios (one-way, per unit traded): base; VIP/maker-ish: perp fee 5bp -> 1.5bp (maker 2bp*0.6 fill + taker rest ~ 2.6bp; VIP3+BNB maker ~1.4bp) keep slippage; zero.
scen = {"base": c, "fee_1.5bp_same_slippage": c - fee + 0.00015, "half_base": c * 0.5, "zero": c * 0}
out = {"one_way_cost_bps_base": (c * 1e4).round(2).to_dict()}
for name, (fn, RR, FF) in fams.items():
    prm = rep[name]["best_params"]
    W = fn(**prm)
    out[name] = {"params": prm}
    for sk, cc in scen.items():
        net = pf.run(W, RR, FF, cc)["net"].resample("1D").sum()
        out[name][sk] = {sp: stats.annualized(net[(net.index >= a) & (net.index < b)], 365) for sp, (a, b) in
                         {"train": (net.index.min(), t_tr), "valid": (t_tr, t_va), "holdout": (t_va, net.index.max() + pd.Timedelta(days=1))}.items()}
    print(name, prm, {sk: {k: round(v * 100, 1) for k, v in d.items()} for sk, d in out[name].items() if sk != "params"})
(ROOT / "validation_audit" / "c_stat_alpha_costs.json").write_text(json.dumps(out, indent=1, default=float))
