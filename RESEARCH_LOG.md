# Research Log (append-only; newest at bottom)

## Session 1, 2026-11-28 (cloud container, US egress)

**Environment**
- `~/ai-arb-agent` was **not accessible** from this container (it lives on the user's machine). Its components
  could not be reused. The prior conclusions given in the brief (cross-exchange, triangular, stablecoin and spot
  arbitrage unprofitable after costs; CoinEx triangular failed live) were re-tested independently where data allowed.
- Venue access: Binance REST 451 and Bybit 403 (geo-blocked); CoinEx 503. OK: data.binance.vision archive, OKX
  (REST + static archive), Deribit, Hyperliquid, Bitget, Gate, KuCoin, MEXC, Kraken, Coinbase.

**Data built** (Dec 2023 → Nov 2026, 36 months, 20 assets): Binance spot / USD-M perp / premium-index 1h klines,
Binance funding (archive; Nov 2026 reconstructed and flagged), OKX funding (archive + REST) and OKX perp 1h klines,
Hyperliquid hourly funding, Deribit BTC/ETH perp funding and perp klines, 40 Deribit dated futures per coin, Deribit
DVOL, and short-history funding for Bitget (~3 months), Gate (180 days), KuCoin (6 months) and MEXC (~18 months).

**Preliminary screen verification (Binance, Oct 30 → Nov 28 2026).** Reproduced with Oct 30–31 from true data and
Nov from a premium-index reconstruction (true Nov data is not yet published, and REST is blocked):
BTC 0.458% (brief: 0.472%), XRP 0.310% (0.411%), SOL 0.129% (0.222%), DOGE 0.128% (0.279%), ETH 0.097% (0.186%),
BNB 0.858% (0.216%). Reconstruction error measured on Aug–Oct true settlements: BTC/ETH/XRP/DOGE −2 to −5%,
SOL −9%, BNB +216% (unreliable). **Conclusion: BTC is consistent; the alts cannot be verified to better than
~±50% until Binance publishes the Nov archive (early Dec). Re-run `download_data.py --refresh-recent` then.**
Either way, gross funding for one month (0.1–0.5%) is about the same size as the measured 0.31% round-trip cost (live
OKX paper fill), so a one-month hold is roughly breakeven. That is consistent with the brief's 0.36% assumption.

**Results (all net of modelled costs; OOS = data never used for selection)**
| Family | Train (2023-12 → 2025-05) | OOS / holdout (2026-02 → 11) | Verdict |
|---|---|---|---|
| Spot-perp funding carry (Binance, 20 assets) | always-on +10.8%/yr | always-on −0.12%/yr; walk-forward +0.06%/yr | REJECTED (edge decayed below rf) |
| Cross-venue funding Binance/OKX | −0.5%/yr | −0.8%/yr | REJECTED |
| Cross-venue funding CEX/Hyperliquid | +10.5%/yr | +0.6 to 0.9%/yr | REJECTED (< rf, basis risk understated) |
| Deribit dated-future cash & carry | BTC +6.8%, ETH +9.1%/yr | no entries (basis 1–5%/yr) | DORMANT (re-check if basis > 8%) |
| XS momentum (perps) | +25.9%/yr (Sharpe 0.9) | −14.8%/yr | REJECTED |
| XS reversal | −17%/yr | −25%/yr | REJECTED |
| XS funding factor | +44.7%/yr | −18.5%/yr | REJECTED (classic regime overfit) |
| Hourly TS mean reversion | −83%/yr | −68%/yr | REJECTED (negative gross) |
| Cointegration pairs (walk-forward) | +4.9%/yr | −12.6%/yr | REJECTED |
| BTC→alt lead-lag (1h) | −65%/yr | −41%/yr | REJECTED (negative gross) |
| Short variance (DVOL approximation) | BTC +10%/yr (first half) | −33%/yr (second half) | REJECTED (tail risk, approximation) |

**Bugs found and fixed during the session (before verdicts were recorded):**
1. Sharpe on zero-variance series exploded (calendar basis) → guard `sd > 1e-12`.
2. Hourly mean-reversion z-score scaling meant positions on only 7 hours in 3 years → normalised by the
   rolling std of the deviation itself.
3. Pairs stop-loss allowed hourly re-entry while |z| > 4 (3.25×/day turnover) → stop disables the pair for the rest of the window.

**Protocol note (honesty):** for funding carry, the first protocol (select on train only) picked always-on, and its
holdout was viewed. Walk-forward variant selection was then added; that holdout is therefore a second look.
WF selection is mechanical (trailing 180 days → next 30), so this cannot have inflated it, and it came out worse.

## Session 1b, 2026-11-29: independent audit and corrections
An independent validation subagent audited every claim (`reports/VALIDATION_AUDIT.md`, scripts in `validation_audit/`).
It **confirmed every out-of-sample rejection** and reproduced the numbers exactly, and it found these bugs:
- **G1 (High), fixed:** the carry kernel kept base quantity fixed, so notional and leverage drifted with price and
  in-sample carry was overstated about 2×. It now resizes both legs to target notional when the drift exceeds 10%, charging cost. Regression test added.
- **G2 (Medium), fixed:** calendar basis entered on stale zero-volume futures bars. Entries now require traded volume.
- **G3 (Medium), fixed:** DVOL strike used the same-day close (one-day look-ahead). It now uses the prior day.
- **Open (Low/Medium):** the bootstrap p-value is anti-conservative (9.7% size at nominal 5%) and tests against 0, not rf.
  Holm/BH are implemented but not applied experiment-wide. rf-adjusted Sharpe is meaningless for low-time-in-market streams. There are
  small look-aheads in the cost inputs (full-sample ADV in stat_alpha; bfill in carry costs). Walk-forward has no switching cost.
  The ETH calendar stress window does not match the holdout window (1.5× shows a higher return than 1×).

**Corrected results after the G1–G3 fixes** (net; OOS = holdout 2026-02-27 → 2026-11-28):
| Strategy | Train ann. | OOS ann. | Status |
|---|---|---|---|
| Spot-perp carry (best train variant / walk-forward) | 4.1% / — | 0.02% / 0.05% | REJECTED |
| Spot-perp carry always-on | 3.8% | −1.5% | REJECTED |
| CEX/Hyperliquid funding spread | 6.8–7.3% | 0.2–0.7% | REJECTED |
| Binance/OKX funding spread | −1.1% | −0.9% | REJECTED |
| Deribit cash & carry ETH / BTC | 10.8% / 6.8% | 1.2% / 0% | DORMANT |
| Short variance BTC / ETH (approx.) | 7.9% / −50% (1st half) | −48% / −34% | REJECTED |
| Stat-alpha families, live arbitrage scans, OBI | unchanged | all negative | REJECTED |
The auditor also tried 6 causal concentrated-carry variants (e.g. BTC+ETH only). None beat 4% rf in the holdout (best 1.74%).
Zero-cost holdout carry is only +0.30%/yr, so **fee reduction alone cannot rescue carry in the current regime.**

## Session 1c, 2026-11-29: remaining audit items G4–G11 fixed
All open audit items are fixed with regression tests (27 tests pass). See the remediation table in `reports/VALIDATION_AUDIT.md` §7.
- **Statistics:** the primary p-value is now a size-validated batch-means test of excess return over rf (5.7% size at nominal 5%
  vs 8.7% before). rf is charged only on deployed capital. Holm (FWER) and BH (FDR) are applied across all 14 strategies with an OOS test.
  P&L is treated as non-compounding (arithmetic annual return, additive drawdown, ruin flag). DSR uses the empirical dispersion of trial Sharpes.
- **Look-aheads removed:** stat-alpha cost ADV (now trailing), carry cost bfill, vol-study capital buffer.
- **Walk-forward** now pays the cost of switching variants (21 switches) and of the terminal exit.
- **Reconstruction:** causal intercept-only calibration (OOS error −26%; BNB 326 → 49 bps) plus a per-symbol reliability flag.
  Screen now: BTC 0.471% (brief 0.472%), BNB 0.252% (0.216%), XRP 0.318% (0.411%), SOL 0.157% (0.222%), DOGE 0.154% (0.279%), ETH 0.108% (0.186%).
- **Results (OOS excess over rf on deployed capital):** carry WF −0.09%/yr; CEX/HL funding −0.03 to +0.07%/yr (p 0.33–0.65);
  Deribit ETH carry −0.08%/yr; all stat-alpha families −15 to −105%/yr. Experiment-wide Holm p = 1.0 for every strategy.
  **No verdict changed.**

## Session 1d, 2026-12-01: preliminary screen verified against the official Binance archive
Binance published the Nov-2026 monthly funding archive. Official sums for the brief's window (Oct 30 00:00 → Nov 28 16:00 UTC,
90 settlements × 6 assets = 540, matching the brief's count):

| Asset | Official | Brief | Brief − official | Calibrated reconstruction error | Raw reconstruction error |
|---|---:|---:|---:|---:|---:|
| BTC | 0.5131% | 0.4717% | −4.1 bp | −4.2 bp | −5.5 bp |
| XRP | 0.4371% | 0.4111% | −2.6 bp | −11.5 bp | −12.4 bp |
| DOGE | 0.2936% | 0.2792% | −1.4 bp | −15.2 bp | −17.9 bp |
| SOL | 0.2208% | 0.2224% | +0.2 bp | −6.1 bp | −8.9 bp |
| BNB | 0.2224% | 0.2164% | −0.6 bp | +3.4 bp | +65.6 bp |
| ETH | 0.2041% | 0.1856% | −1.8 bp | −9.7 bp | −10.9 bp |

- **The brief's screen is confirmed** (total |difference| 10.8 bp). Its window is right: shifting by ±1–6 settlements fits worse.
  The small, mostly negative residual is likely rounding or a slightly different source; it is not a window error.
- The reconstruction was the weak link: the calibrated version erred by 50 bp in total (raw: 121 bp). The calibration did fix BNB (+66 → +3 bp).
- All reconstructed rows are replaced by official settlements (0 remain). Funding carry, cross-venue funding and stat-alpha
  were re-run on fully official data: no verdict changed, and OOS figures moved by ≤ 0.3 pp.
- The economics stand: one month of gross funding (0.20–0.51%) is about the same as the 0.31% measured round-trip cost.

## Next steps (priority order)
1. **Funding regime monitor**: the carry edge is regime-dependent (2024: ~10%/yr). Run `paper_trade.py --loop 900`
   continuously; it enters automatically if trailing funding exceeds 10% APR. Re-run `research_funding_carry.py` monthly.
2. ~~Re-verify the Nov 2026 Binance screen~~ (done 2026-12-01: confirmed within 10.8 bp in total).
3. (Revised by audit) Cost reduction can NOT rescue carry now (zero-cost holdout +0.3%/yr). Model it only for when funding regimes return: VIP tiers, BNB discount, maker entry on the
   spot leg, and portfolio margin (spot as collateral → notional/committed ≈ 0.9 instead of 0.67). Model each explicitly.
4. Dated-future basis: alert when Deribit/OKX/Binance quarterly annualised basis exceeds 8%.
5. Market making requires tick-level queue modelling. Record L2 via WebSocket for weeks before any claim.
6. Options: a real chain backtest needs historical option quotes (Tardis.dev / Deribit history, paid). The DVOL proxy only says the premium is not robust.
