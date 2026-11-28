"""Performance metrics and statistical validation.

All functions take a pandas Series of *periodic* returns on committed capital (e.g. daily),
indexed by timestamp. `ppy` = periods per year.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def equity(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def max_drawdown(r: pd.Series) -> float:
    e = equity(r)
    return float((e / e.cummax() - 1).min()) if len(e) else 0.0


def sharpe(r: pd.Series, ppy: float, rf_annual: float = 0.0) -> float:
    ex = r - rf_annual / ppy
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(ppy)) if sd > 1e-12 else np.nan


def sortino(r: pd.Series, ppy: float, rf_annual: float = 0.0) -> float:
    ex = r - rf_annual / ppy
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / dd * math.sqrt(ppy)) if dd > 1e-12 and r.std() > 1e-12 else np.nan


def annualized(r: pd.Series, ppy: float) -> float:
    n = len(r)
    if n == 0:
        return np.nan
    g = float(equity(r).iloc[-1])
    return g ** (ppy / n) - 1 if g > 0 else -1.0


def var_es(r: pd.Series, q: float = 0.05) -> tuple[float, float]:
    """Historical VaR / Expected Shortfall at level q (as positive loss fractions)."""
    if len(r) == 0:
        return np.nan, np.nan
    v = -np.quantile(r, q)
    es = -r[r <= -v].mean() if (r <= -v).any() else v
    return float(v), float(es)


def profit_factor(pnl: pd.Series) -> float:
    g, l = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    return float(g / l) if l > 0 else np.inf


def stationary_bootstrap_idx(n: int, block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (geometric block lengths, mean=block)."""
    idx = np.empty(n, dtype=np.int64)
    p = 1.0 / block
    idx[0] = rng.integers(n)
    jumps = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if jumps[t] else (idx[t - 1] + 1) % n
    return idx


def bootstrap_ci(r: pd.Series, stat, block: float = 21, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 7) -> tuple[float, float, float]:
    """Block-bootstrap CI for an arbitrary statistic of the return series + one-sided p(stat<=0)."""
    x = np.asarray(r, dtype=float)
    if len(x) < 10:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        vals[b] = stat(x[stationary_bootstrap_idx(len(x), block, rng)])
    lo, hi = np.nanquantile(vals, [alpha / 2, 1 - alpha / 2])
    p_le0 = float(np.mean(vals <= 0))
    return float(lo), float(hi), p_le0


def psr(r: pd.Series, sr_benchmark: float = 0.0) -> float:
    """Probabilistic Sharpe Ratio (per-period SR), Bailey & Lopez de Prado (2012)."""
    x = np.asarray(r, dtype=float)
    n = len(x)
    if n < 10 or x.std(ddof=1) == 0:
        return np.nan
    sr = x.mean() / x.std(ddof=1)
    g3, g4 = sps.skew(x), sps.kurtosis(x, fisher=False)
    denom = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(sps.norm.cdf((sr - sr_benchmark) * math.sqrt(n - 1) / denom))


def deflated_sharpe(r: pd.Series, n_trials: int, sr_trials_std: float | None = None) -> float:
    """Deflated Sharpe Ratio: PSR against the expected max SR of n_trials unskilled strategies."""
    x = np.asarray(r, dtype=float)
    if len(x) < 10 or n_trials < 1:
        return np.nan
    if sr_trials_std is None:
        sr_trials_std = 1 / math.sqrt(len(x))  # SE of per-period SR under null
    em = 0.5772156649
    if n_trials == 1:
        sr0 = 0.0
    else:
        sr0 = sr_trials_std * ((1 - em) * sps.norm.ppf(1 - 1 / n_trials) + em * sps.norm.ppf(1 - 1 / (n_trials * math.e)))
    return psr(r, sr0)


def holm(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, stop = len(items), {}, False
    for i, (k, p) in enumerate(items):
        if stop or p > alpha / (m - i):
            stop = True
            out[k] = False
        else:
            out[k] = True
    return out


def benjamini_hochberg(pvals: dict[str, float], alpha: float = 0.05) -> dict[str, bool]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    kmax = 0
    for i, (_, p) in enumerate(items, 1):
        if p <= alpha * i / m:
            kmax = i
    return {k: (i < kmax) for i, (k, _) in enumerate(items)}


def summarize(r: pd.Series, ppy: float, rf_annual: float = 0.0, n_trials: int = 1, block: int = 21,
              n_boot: int = 2000) -> dict:
    r = r.dropna()
    if len(r) < 5:
        return {"n": len(r)}
    mdd = max_drawdown(r)
    ann = annualized(r, ppy)
    v, es = var_es(r)
    lo, hi, p = bootstrap_ci(r, lambda x: x.mean(), block=block, n_boot=n_boot)
    return {
        "n": int(len(r)), "total_return": float(equity(r).iloc[-1] - 1), "ann_return": ann,
        "ann_vol": float(r.std(ddof=1) * math.sqrt(ppy)), "sharpe": sharpe(r, ppy, rf_annual),
        "sharpe_raw": sharpe(r, ppy), "sortino": sortino(r, ppy, rf_annual), "max_dd": mdd,
        "calmar": ann / abs(mdd) if mdd < 0 else np.nan, "var95": v, "es95": es,
        "hit_rate": float((r > 0).mean()), "profit_factor": profit_factor(r),
        "mean_ci_lo": lo * ppy, "mean_ci_hi": hi * ppy, "p_mean_le_0": p,
        "psr": psr(r), "dsr": deflated_sharpe(r, n_trials), "n_trials": n_trials,
    }


def chrono_split(index: pd.DatetimeIndex, train=0.5, valid=0.25):
    """Chronological train / validation / untouched-holdout boundaries."""
    t0, t1 = index.min(), index.max()
    span = t1 - t0
    a = t0 + span * train
    b = t0 + span * (train + valid)
    return a, b


def walk_forward(index: pd.DatetimeIndex, train_days: int, test_days: int, step_days: int | None = None):
    step = pd.Timedelta(days=step_days or test_days)
    tr, te = pd.Timedelta(days=train_days), pd.Timedelta(days=test_days)
    s = index.min()
    while s + tr + te <= index.max() + pd.Timedelta(days=1):
        yield (s, s + tr, s + tr + te)
        s += step
