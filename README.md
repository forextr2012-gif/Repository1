# Quantitative Alpha Lab

An evidence-driven research platform for crypto trading strategies. It downloads real historical and live
market data, backtests with realistic execution costs, validates out-of-sample with multiple-testing
corrections, and forward-tests in paper trading. **No real orders are ever sent.**

> **Current headline finding (2026-11-28):** none of the 20 strategies across 6 families has passed the promotion
> rule. Funding/basis carry was a genuine, sizeable edge in 2024 (≈10%/yr net) that decayed to roughly 0–1%/yr
> in 2026, below the 4% risk-free rate. See `reports/RESEARCH_REPORT.md` and `reports/dashboard.html`.

## Install

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Python 3.11 or newer. Only public endpoints are used, so no API keys are needed.

## Run

```bash
python scripts/run_pipeline.py            # full checkpointed pipeline; completed stages are skipped
python scripts/run_pipeline.py --force funding_carry   # re-run one stage
python -m pytest -q tests                 # automated tests
python scripts/paper_trade.py --loop 900  # paper-trade loop (15 min ticks; state persists)
python -m qal.dashboard.build             # rebuild reports/dashboard.html
```

## Architecture

| Module | Role (the "research agents" are code modules unless stated otherwise) |
|---|---|
| `qal/core.py` | Config, operating modes (RESEARCH / BACKTEST / PAPER_TRADING / LIVE_TRADING), JSON logging, **LIVE guard** |
| `qal/data/` | *Market Data agent*: rate-limited, retrying HTTP client; Binance archive (data.binance.vision), OKX archive and REST, Hyperliquid, Deribit, Bitget, Gate, KuCoin, MEXC, Kraken, Coinbase; parquet store and DuckDB; data-quality reports |
| `qal/costs.py` | *Execution & Microstructure agent*: fees, half-spread, square-root impact, latency drift, maker fill probability and adverse selection, stress multipliers |
| `qal/backtest/carry.py` | Numba kernel for delta-neutral carry: funding, basis mark-to-market, margin, rebalancing, liquidation flags |
| `qal/backtest/portfolio.py` | Weights-based multi-asset perp backtester (funding charged on every position, turnover costs) |
| `qal/validation/stats.py` | *Validation toolkit*: Sharpe, Sortino, Calmar, max drawdown, VaR/ES, profit factor, stationary block bootstrap, PSR/DSR, Holm/BH, chronological splits, walk-forward |
| `qal/risk/manager.py` | *Portfolio & Risk agent*: leverage, liquidation distance, venue exposure, drawdown halt |
| `qal/paper/engine.py` | *Paper trading*: live OKX books, book-walking fills, latency between legs, contract rounding, realised funding |
| `qal/registry.py` | SQLite registry of every experiment (for trial counting) and the strategy table (status and reasons) |
| `qal/dashboard/build.py` | *Infrastructure & Monitoring*: static HTML dashboard with labelled data kinds |
| `scripts/research_*.py` | *Arbitrage / Statistical-alpha research agents*: one script per strategy family |
| `scripts/summarize.py` | *Research Director*: applies the promotion rule and ranks strategies |
| `reports/VALIDATION_AUDIT.md` | *Independent Validation agent*: written by a separately run LLM subagent that audited the code and results |

### Promotion rule (all required)
1. Out-of-sample (holdout or walk-forward) mean excess return over the 4% risk-free rate > 0, with rf charged only on deployed capital.
2. Batch-means p(excess ≤ 0) < 0.05 (size-validated: `scripts/check_test_size.py`).
3. That p-value survives an experiment-wide Holm correction across all strategies (BH q-values reported too).
4. Excess still > 0 at 1.5× costs, no ruin (cumulative loss ≥ committed capital).
5. Deflated Sharpe > 0.95 given the family's trial count and empirical trial-Sharpe dispersion.

### Operating modes and the LIVE safeguard
`assert_mode("LIVE_TRADING")` raises unless **all three** conditions hold: `live_trading.enabled=true` in config,
env `QAL_LIVE_AUTHORIZED=I_ACCEPT_REAL_LOSSES`, and a file `config/LIVE_AUTHORIZATION`. Even then it raises,
because no order-submission code exists in this phase. This is covered by a test.

## Data access notes (from the research container, US egress)
* Binance REST returns **HTTP 451** and Bybit returns **403** (geo-blocked). Binance history therefore comes from the public S3 archive
  `data.binance.vision`. The in-progress month's funding is reconstructed from the premium index and flagged
  `reconstructed=True`. From a non-restricted location the REST APIs would work.
* CoinEx returned 503. All other listed venues are reachable.

## Resuming research
See `RESEARCH_LOG.md` (chronological log and next steps) and `CHECKPOINT.json` (pipeline stage status).
Raw data is not committed (≈190 MB). `python scripts/download_data.py` rebuilds it reproducibly, and it is idempotent.
