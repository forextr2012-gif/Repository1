"""Audit F (stats module checks) + claim 5 (DVOL timestamp alignment)."""
import sys, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats as sps
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from qal.validation import stats
from qal.data import panel, store
out = {}
rng = np.random.default_rng(0)
# 1. PSR / DSR vs independent implementation (Bailey & Lopez de Prado 2012/2014)
x = pd.Series(rng.standard_t(5, 500) * 0.01 + 0.001)
sr = x.mean() / x.std(ddof=1); g3 = sps.skew(x); g4 = sps.kurtosis(x, fisher=False)
psr_ind = sps.norm.cdf(sr * math.sqrt(len(x) - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
N = 65; V = 1 / len(x); g = 0.5772156649
sr0 = math.sqrt(V) * ((1 - g) * sps.norm.ppf(1 - 1 / N) + g * sps.norm.ppf(1 - 1 / (N * math.e)))
dsr_ind = sps.norm.cdf((sr - sr0) * math.sqrt(len(x) - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2))
out["psr_module_vs_indep"] = [stats.psr(x), float(psr_ind)]
out["dsr_module_vs_indep"] = [stats.deflated_sharpe(x, N), float(dsr_ind)]
# 2. carry train DSR with the EMPIRICAL dispersion of the 65 trial Sharpes (instead of the 1/sqrt(T) null SE)
g_ = pd.read_csv(ROOT / "results/funding_carry/train_grid.csv")
sr_daily = g_.train_sharpe / math.sqrt(365)  # rf-adjusted, per-day
port = pd.read_csv(ROOT / "results/funding_carry/best_daily_train.csv", index_col=0).iloc[:, 0]
out["carry_train_dsr_module"] = stats.deflated_sharpe(port, 65)
out["carry_train_dsr_empirical_trial_std"] = stats.deflated_sharpe(port, 65, float(sr_daily.std()))
out["carry_train_trial_sr_std_daily"] = float(sr_daily.std()); out["null_se"] = 1 / math.sqrt(len(port))
# 3. bootstrap p-value calibration under the null (mean=0, AR(1)=0.3 daily, n=275)
ps = []
for i in range(300):
    e = rng.standard_normal(275); y = np.zeros(275)
    for t in range(1, 275): y[t] = 0.3 * y[t - 1] + e[t]
    ps.append(stats.bootstrap_ci(pd.Series(y), lambda z: z.mean(), block=21, n_boot=300, seed=i)[2])
ps = np.array(ps)
out["bootstrap_null_rejection_rate_at_5pct"] = float((ps < 0.05).mean())
# 4. Holm / BH sanity
pv = {"a": 0.001, "b": 0.012, "c": 0.03, "d": 0.2}
out["holm"] = stats.holm(pv); out["bh"] = stats.benjamini_hochberg(pv)
# 5. Sharpe-with-rf pathology: near-riskless 3.9%/yr stream
r = pd.Series(0.039 / 365 + rng.normal(0, 1e-5, 275))
out["sharpe_rf_of_3.9pct_riskless"] = stats.sharpe(r, 365, 0.04)
# 6. DVOL alignment (claim 5): Deribit 1D candle ts = day start, close = end of day.
dv = store.load("dvol_1d", "deribit", "BTC").set_index("ts")
out["dvol_open_equals_prev_close_frac"] = float((dv.open.iloc[1:].values == dv.close.iloc[:-1].values).mean())
sp = panel.price_at(store.load("kline_1h", "binance_spot", "BTC")); dpx = sp[sp.index.hour == 0]
lr = np.log(dpx).diff()
absmove_same_day = lr.shift(-1).abs()  # move over [D, D+1]
d_iv = dv.close.diff()
j = pd.DataFrame({"div": d_iv, "move_D": absmove_same_day.reindex(d_iv.index), "move_Dm1": lr.abs().reindex(d_iv.index)}).dropna()
out["corr(dDVOL_close_D, |ret over day D|)"] = float(j["div"].corr(j.move_D))
out["corr(dDVOL_close_D, |ret over day D-1|)"] = float(j["div"].corr(j.move_Dm1))
# recompute vol-premium monthly P&L with strike lagged one day (known at entry)
res = {}
for cur in ["BTC", "ETH"]:
    dvc = store.load("dvol_1d", "deribit", cur).set_index("ts")["close"]
    spc = panel.price_at(store.load("kline_1h", "binance_spot", cur)); dp = spc[spc.index.hour == 0]
    l = np.log(dp).diff()
    rv = l[::-1].rolling(30).apply(lambda z: np.sqrt((z ** 2).mean() * 365) * 100, raw=True)[::-1].shift(-1)
    for lag in [0, 1]:
        iv = dvc.shift(lag).reindex(dp.index).ffill()
        df = pd.DataFrame({"iv": iv, "rv": rv}).dropna()
        pnl = (df.iv ** 2 - df.rv ** 2) / (2 * df.iv) - 1.5
        res[f"{cur}_lag{lag}_mean_pnl_vega_monthly"] = float(pnl.iloc[::30].mean())
        res[f"{cur}_lag{lag}_mean_pnl_vega_alldays"] = float(pnl.mean())
out["vol_premium_strike_lag"] = res
(ROOT / "validation_audit" / "f_stats_and_vol.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out, indent=1, default=float))
