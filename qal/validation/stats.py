"""Performance metrics and statistical validation.

All functions take a pandas Series of *periodic* P&L on a FIXED committed capital of 1 (all backtests in
this project are non-compounding by construction), indexed by timestamp. `ppy` = periods per year.
Annual return is therefore arithmetic (mean * ppy) and drawdown is measured on 1 + cumsum(P&L);
compounded CAGR is reported separately for reference.

Significance (audit fix G4): `excess_test` tests mean excess return over the risk-free rate with a
BATCH-MEANS t-test (10 contiguous batches, t with 9 df). Monte-Carlo (scripts/check_test_size.py) shows
it holds ~5% size under AR(1) rho<=0.6 for n>=90, whereas the old percentile-bootstrap p-value rejected
~9% and a null-centred bootstrap / Newey-West HAC still ~7-8% at n=275. The bootstrap and HAC p-values
are reported as diagnostics only. rf is charged only on DEPLOYED capital (audit fix G5):
idle capital of a timed strategy is assumed to earn rf, so timing rules are not penalised for being flat.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps


def equity(r: pd.Series) -> pd.Series:
    return (1 + r).cumprod()


def equity_additive(r: pd.Series) -> pd.Series:
    return 1 + r.cumsum()


def max_drawdown(r: pd.Series, compounding: bool = False) -> float:
    e = equity(r) if compounding else equity_additive(r)
    return float((e / e.cummax() - 1).min()) if len(e) else 0.0


def sharpe(r: pd.Series, ppy: float, rf_annual: float = 0.0) -> float:
    ex = r - rf_annual / ppy
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * math.sqrt(ppy)) if sd > 1e-12 else np.nan


def sortino(r: pd.Series, ppy: float, rf_annual: float = 0.0) -> float:
    ex = r - rf_annual / ppy
    dd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return float(ex.mean() / dd * math.sqrt(ppy)) if dd > 1e-12 and r.std() > 1e-12 else np.nan


def annualized_arith(r: pd.Series, ppy: float) -> float:
    return float(r.mean() * ppy) if len(r) else np.nan


def annualized(r: pd.Series, ppy: float) -> float:
    """Compounded CAGR (reference only; P&L here is non-compounding)."""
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


def stationary_bootstrap_matrix(n: int, block: float, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Vectorised Politis-Romano indices, shape (n_boot, n). Same distribution as the scalar version."""
    jumps = rng.random((n_boot, n)) < 1.0 / block
    jumps[:, 0] = True
    starts = rng.integers(n, size=(n_boot, n))
    pos = np.arange(n)
    last_jump = np.maximum.accumulate(np.where(jumps, pos, 0), axis=1)   # index of current block start
    start_val = np.take_along_axis(starts, last_jump, axis=1)
    return (start_val + (pos - last_jump)) % n


def bootstrap_ci(r: pd.Series, stat, block: float = 21, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 7) -> tuple[float, float, float]:
    """Block-bootstrap CI for an arbitrary statistic of the return series + one-sided p(stat<=0)."""
    x = np.asarray(r, dtype=float)
    if len(x) < 10:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    I = stationary_bootstrap_matrix(len(x), block, n_boot, rng)
    vals = np.array([stat(x[i]) for i in I])
    lo, hi = np.nanquantile(vals, [alpha / 2, 1 - alpha / 2])
    p_le0 = float(np.mean(vals <= 0))
    return float(lo), float(hi), p_le0


def _hac_pvalue(x: np.ndarray, lags: int) -> float:
    """One-sided p-value for H1: mean(x) > 0, Newey-West (Bartlett) standard error."""
    n = len(x)
    e = x - x.mean()
    gamma0 = (e @ e) / n
    lrv = gamma0
    for L in range(1, min(lags, n - 1) + 1):
        w = 1 - L / (lags + 1)
        lrv += 2 * w * (e[L:] @ e[:-L]) / n
    se = math.sqrt(max(lrv, 1e-300) / n)
    return float(1 - sps.t.cdf(x.mean() / se, df=n - 1)) if se > 0 else np.nan


def _batch_means_pvalue(x: np.ndarray, k: int = 10) -> float:
    """One-sided p for H1: mean > 0 using k contiguous batch means and a t(k-1) reference."""
    m = np.array([b.mean() for b in np.array_split(x, k)])
    sd = m.std(ddof=1)
    if sd <= 0:
        return float(m.mean() <= 0)
    return float(1 - sps.t.cdf(m.mean() / (sd / math.sqrt(k)), k - 1))


def excess_test(r: pd.Series, ppy: float, rf_annual: float = 0.0, deployed=None, block: float = 21,
                n_boot: int = 2000, seed: int = 7) -> dict:
    """Test H0: mean excess return <= 0 against H1: > 0.

    excess_t = r_t - rf/ppy * deployed_t   (deployed_t in [0,1]: fraction of capital at work).
    p      : batch-means t-test (primary; size-validated)
    p_boot : null-centred stationary bootstrap  P*( mean(x* - xbar) >= xbar )   (diagnostic)
    p_hac  : one-sided Newey-West t-test with `block` lags                    (diagnostic)
    CI     : percentile bootstrap of the (uncentred) mean excess, annualised.
    """
    x = np.asarray(r, dtype=float)
    if deployed is None:
        d = np.ones_like(x)
    else:
        d = np.clip(np.broadcast_to(np.asarray(deployed, dtype=float), x.shape), 0, 1)
    ex = x - rf_annual / ppy * d
    n = len(ex)
    if n < 10 or ex.std() < 1e-15:
        m = float(ex.mean()) if n else np.nan
        return {"excess_ann": m * ppy if n else np.nan, "excess_ci_lo": np.nan, "excess_ci_hi": np.nan,
                "p_excess_boot": np.nan if n < 10 else float(m <= 0), "p_excess_hac": np.nan,
                "p_excess_batch": np.nan if n < 10 else float(m <= 0),
                "p_excess": np.nan if n < 10 else float(m <= 0)}
    rng = np.random.default_rng(seed)
    xbar = ex.mean()
    c = ex - xbar
    I = stationary_bootstrap_matrix(n, block, n_boot, rng)
    boot_c = c[I].mean(axis=1)
    boot_u = ex[I].mean(axis=1)
    p_boot = float((1 + np.sum(boot_c >= xbar)) / (n_boot + 1))
    p_hac = _hac_pvalue(ex, int(round(block)))
    p_batch = _batch_means_pvalue(ex, 10)
    lo, hi = np.quantile(boot_u, [0.025, 0.975])
    return {"excess_ann": float(xbar * ppy), "excess_ci_lo": float(lo * ppy), "excess_ci_hi": float(hi * ppy),
            "p_excess_boot": p_boot, "p_excess_hac": p_hac, "p_excess_batch": p_batch, "p_excess": p_batch}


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


def holm_adjusted(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (FWER)."""
    items = sorted(((k, p) for k, p in pvals.items() if p == p), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def bh_adjusted(pvals: dict[str, float]) -> dict[str, float]:
    """Benjamini-Hochberg adjusted p-values (FDR)."""
    items = sorted(((k, p) for k, p in pvals.items() if p == p), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        run = min(run, p * m / (i + 1))
        out[k] = min(run, 1.0)
    return out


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


MIN_VOL_FOR_SHARPE = 0.005  # annual vol below 0.5%: an rf-Sharpe is numerically meaningless (audit G5)


def summarize(r: pd.Series, ppy: float, rf_annual: float = 0.0, n_trials: int = 1, block: int = 21,
              n_boot: int = 2000, deployed=None, sr_trials_std: float | None = None) -> dict:
    """`deployed`: per-period fraction of capital at work (Series aligned to r, or scalar); rf is charged
    only on deployed capital. Default 1 (always fully deployed)."""
    mask = r.notna()
    r = r[mask]
    if len(r) < 5:
        return {"n": len(r)}
    if isinstance(deployed, pd.Series):
        deployed = deployed.reindex(r.index).fillna(0.0).to_numpy()
    mdd = max_drawdown(r)
    ann = annualized_arith(r, ppy)
    v, es = var_es(r)
    lo, hi, _ = bootstrap_ci(r, lambda x: x.mean(), block=block, n_boot=n_boot)
    t0 = excess_test(r, ppy, 0.0, None, block, n_boot)
    tx = excess_test(r, ppy, rf_annual, deployed, block, n_boot)
    vol = float(r.std(ddof=1) * math.sqrt(ppy))
    d_mean = float(np.mean(deployed)) if deployed is not None else 1.0
    ex_series = r - rf_annual / ppy * (deployed if deployed is not None else 1.0)
    sr_x = sharpe(pd.Series(ex_series), ppy) if vol >= MIN_VOL_FOR_SHARPE else np.nan
    return {
        "n": int(len(r)), "total_return": float(r.sum()), "ann_return": ann, "cagr": annualized(r, ppy),
        "ann_vol": vol, "sharpe": sr_x, "sharpe_raw": sharpe(r, ppy), "sharpe_reliable": vol >= MIN_VOL_FOR_SHARPE,
        "sortino": sortino(r, ppy, rf_annual) if vol >= MIN_VOL_FOR_SHARPE else np.nan, "max_dd": mdd,
        "calmar": ann / abs(mdd) if mdd < 0 else np.nan, "var95": v, "es95": es,
        "hit_rate": float((r > 0).mean()), "profit_factor": profit_factor(r),
        "mean_ci_lo": lo * ppy, "mean_ci_hi": hi * ppy, "p_mean_le_0": t0["p_excess"],
        "deployed_mean": d_mean, **tx,
        # fixed committed capital: cumulative losses >= 100% mean the strategy was wiped out (ruin)
        "ruined": bool(equity_additive(r).min() <= 0),
        "psr": psr(r), "dsr": deflated_sharpe(r, n_trials, sr_trials_std), "n_trials": n_trials,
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
