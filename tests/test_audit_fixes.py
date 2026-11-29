"""Regression tests for the independent-audit findings G4-G11."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from qal.backtest import carry, portfolio as pf
from qal.data import binance_vision as bv
from qal.data.store import quality_report
from qal.validation import stats


def _ar1(n, rho, mu, rng):
    e = rng.normal(0, 1, n); x = np.empty(n); x[0] = e[0]
    for t in range(1, n):
        x[t] = rho * x[t - 1] + e[t]
    return x + mu


def test_g4_excess_test_size_close_to_nominal():
    rng = np.random.default_rng(0)
    rej = np.mean([stats.excess_test(_ar1(275, 0.3, 0, rng), 365, n_boot=99)["p_excess"] < 0.05 for _ in range(400)])
    assert rej < 0.085  # old percentile-bootstrap p rejected ~9%; batch means ~5% (MC noise at 400 reps ~1.1%)


def test_g4_excess_test_has_power_and_uses_rf():
    rng = np.random.default_rng(1)
    x = rng.normal(0.10 / 365, 0.001, 1000)  # 10%/yr, low vol
    assert stats.excess_test(x, 365, 0.0)["p_excess"] < 0.01
    assert stats.excess_test(x, 365, 0.15)["p_excess"] > 0.5   # below a 15% hurdle -> not significant


def test_g5_rf_only_on_deployed_capital():
    x = pd.Series(np.full(365, 0.0), pd.date_range("2025-01-01", periods=365))
    idle = stats.summarize(x, 365, 0.04, deployed=0.0)
    full = stats.summarize(x, 365, 0.04, deployed=1.0)
    assert idle["excess_ann"] == pytest.approx(0.0)           # flat & idle: cash earns rf -> no penalty
    assert full["excess_ann"] == pytest.approx(-0.04)
    riskless = stats.summarize(x + 0.039 / 365 + np.random.default_rng(2).normal(0, 1e-7, 365), 365, 0.04)
    assert np.isnan(riskless["sharpe"]) and not riskless["sharpe_reliable"]  # no -113 style Sharpes


def test_g5_additive_accounting():
    r = pd.Series([0.1, -0.1, 0.1, -0.1], pd.date_range("2025-01-01", periods=4))
    s = stats.summarize(r.repeat(3).reset_index(drop=True).set_axis(pd.date_range("2025", periods=12)), 12)
    assert s["total_return"] == pytest.approx(0.0)
    assert s["ann_return"] == pytest.approx(0.0)


def test_g6_adjusted_pvalues():
    p = {"a": 0.01, "b": 0.02, "c": 0.04, "d": 0.5}
    h = stats.holm_adjusted(p)
    assert h["a"] == pytest.approx(0.04) and h["b"] == pytest.approx(0.06) and h["d"] == pytest.approx(0.5)
    q = stats.bh_adjusted(p)
    assert q["a"] == pytest.approx(0.04 * 1) or q["a"] <= q["b"]
    assert all(q[k] <= h[k] + 1e-12 for k in p)  # FDR never stricter than FWER


def test_g8_time_varying_costs_in_portfolio():
    idx = pd.date_range("2025-01-01", periods=10, freq="D")
    R = pd.DataFrame(0.0, idx, ["A", "B"])
    W = pd.DataFrame(0.0, idx, ["A", "B"]); W.iloc[3:, 0] = 0.5; W.iloc[7:, 0] = 0.0
    C = pd.DataFrame(0.001, idx, ["A", "B"]); C.iloc[7:] = 0.01
    res = pf.run(W, R, None, C)
    assert res["cost"].sum() == pytest.approx(0.5 * 0.001 + 0.5 * 0.01)
    assert res["gross"].iloc[4] == pytest.approx(0.5) and res["gross"].iloc[0] == 0


def test_g10_terminal_exit_cost():
    idx = pd.date_range("2025-01-01", periods=50, freq="h")
    p = pd.DataFrame({"pa": 100.0, "pb": 100.0, "fra": 0.0, "frb": 0.0}, index=idx)
    r = carry.run(p, np.ones(len(p)), 0.001, lev=2.0)
    assert r["cost"].sum() == pytest.approx(2 * 0.001 / 1.5)  # entry + forced exit at end of data


def test_g7_intercept_calibration_is_causal():
    ts = pd.date_range("2026-01-01", periods=400, freq="8h")
    true = pd.DataFrame({"ts": ts, "rate": 0.0001})
    rec = pd.DataFrame({"ts": ts, "rate": 0.0003})          # reconstruction biased by +2bp
    t0 = ts[300]
    out, d = bv.calibrate_reconstruction(true[true.ts < t0], rec, t0)
    assert d["applied"] and out.ts.min() == t0
    assert out.rate.mean() == pytest.approx(0.0001)
    # future true values must not influence the correction
    true2 = true.copy(); true2.loc[true2.ts >= t0, "rate"] = 0.05
    out2, _ = bv.calibrate_reconstruction(true2[true2.ts < t0], rec, t0)
    assert out2.rate.equals(out.rate)


def test_g11_quality_premium_vs_price():
    ts = pd.date_range("2025-01-01", periods=5, freq="h")
    prem = pd.DataFrame({"ts": ts, "close": [-0.0005, -0.0003, 0.0002, -0.0001, 0.0]})
    assert quality_report(prem, "premium_1h")["ok"]
    px = pd.DataFrame({"ts": ts, "close": [0.0, 100, 101, 100, 99]})
    assert not quality_report(px, "kline_1h")["ok"]


def test_g9_carry_costs_are_causal():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from research_funding_carry import cost_series
    idx = pd.date_range("2025-01-01", periods=24 * 40, freq="h")
    rng = np.random.default_rng(3)
    p = pd.DataFrame({"pa": 100 * np.exp(np.cumsum(rng.normal(0, 0.003, len(idx)))), "fra": 0.0, "frb": 0.0,
                      "qv_spot": 2e6, "qv_perp": 5e6}, index=idx)
    p["pb"] = p.pa
    a = cost_series(p, "BTC", 100_000)
    q = p.copy(); q.loc[q.index[500:], ["qv_spot", "qv_perp"]] = 1e3  # future liquidity collapse
    b = cost_series(q, "BTC", 100_000)
    assert np.allclose(a[:500], b[:500])
    assert a[0] > a[100]  # before 24h of history the cost is conservatively high (no bfill)
