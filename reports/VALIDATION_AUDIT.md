# Independent Strategy Validation Audit

Date: 2026-11-28. Auditor: independent validation agent.
Scope: claims 1–6 in `RESEARCH_LOG.md` / `results/*/report.json`.
Method: I re-read the code and recomputed the numbers from the raw parquet files under `data/parquet` using my own scripts. All scripts are in `validation_audit/` and each writes a JSON or CSV file next to itself. I did not modify anything under `qal/` or `scripts/`. Total compute was about 2 minutes.

## 1. Executive verdicts

| # | Claim | Verdict | One-line reason |
|---|---|---|---|
| 1 | Spot-perp funding carry: always-on train +10.8%/yr, valid +2.35%, holdout −0.12%, walk-forward holdout +0.06%; rejected | **CONFIRMED WITH CAVEATS** (OOS rejection confirmed, train figure **DISPUTED**) | The kernel reproduces exactly, and I independently matched its funding to the last digit. But the kernel keeps a fixed base quantity, so notional and leverage drift with price. With constant-notional accounting, train is **+5.2%/yr** rather than 10.8%, and valid/holdout are **−0.4%/yr**. The holdout stays below rf even at zero cost (+0.30%/yr). |
| 1b | "Cost reduction is the only lever for carry" (next step 3) | **DISPUTED** | At zero cost the 20-asset holdout earns +0.30%/yr, and BTC+ETH gross funding is about 2.9%/yr on full notional. No fee tier or margin mode reaches 4%. |
| 2 | Cross-venue funding: CEX/Hyperliquid ~10.5%/yr train → 0.6–0.9%/yr holdout; Binance/OKX negative | **CONFIRMED WITH CAVEATS** | The holdout reproduces (0.63% and 0.91%). Train is inflated by ~2.5–3 pp by the same fixed-quantity drift: constant notional gives 7.1% and 7.6%. Basis risk on the Hyperliquid leg is zero by construction, because both legs use Binance prices. |
| 3 | Deribit cash-and-carry worked in 2024 and has been dormant since (basis 1–5%) | **CONFIRMED WITH CAVEATS** | ETH train is inflated by **stale-price entries**: 2–3 entries were taken on zero-volume bars, one at 20.4% "basis" when the true basis was 7–8%. "1–5%" is only true from Nov 2025 on; the basis was 5–8% from Mar to Oct 2025. Lower thresholds would have traded in valid/holdout, but at only 0.6–3.2%/yr, still below rf. |
| 4 | Stat-alpha families (XS momentum/reversal/funding, TS mean reversion, pairs, lead-lag) all rejected OOS | **CONFIRMED** | I reproduced every train/valid/holdout figure exactly. Every family's holdout is negative even at **zero cost**. The sign-flipped hourly MR (a post-hoc check) has zero-cost holdout +3.2%/yr with Sharpe 0.32, and −54%/yr at base cost. |
| 5 | DVOL variance-swap short vol rejected | **CONFIRMED WITH CAVEATS** | There is a **1-day look-ahead** in the strike: the DVOL daily close is the end-of-day value and is used at 00:00 of the same day. It biases results *in favour* of short vol (BTC monthly P&L 0.64 → 0.37 vol pts). The rejection stands, and is strengthened. The sample is only 36 monthly observations. |
| 6 | Nov-2026 Binance funding reconstruction from the premium index | **CONFIRMED WITH CAVEATS** | Over 12 months of true settlements: median correlation 0.77, MAE 0.55 bp per settlement, sign agreement 76%. **BNB is biased** (+0.78 bp per settlement; 12-month sum 11.0% vs a true 2.5%). The effect on the holdout is negligible (≤0.1 pp/yr). |

None of the rejected strategies flips to "accept" after any correction, cost reduction or simple concentrated variant I tried. The overall research conclusion is confirmed: nothing beats the 4% risk-free rate out of sample. The *in-sample* carry and cross-funding numbers that motivate the "regime monitor" next step are overstated by roughly 2x and ~30% respectively.

## 2. Reproduced vs claimed numbers

### Claim 1: spot-perp carry, always-on, 20 assets, equal weight

| Split | Claimed | Reproduced (project kernel) | Independent constant-notional accounting | Zero cost (constant notional) |
|---|---|---|---|---|
| train (→2025-05-30) | +10.84%/yr | +10.84% (geometric) / funding 11.0%/yr | **+5.15%/yr** (funding 6.37%, cost 1.18%) | +6.33% |
| valid (→2026-02-27) | +2.35% | +2.35% | **−0.42%** (funding 0.26%, cost 0.66%) | +0.24% |
| holdout (→2026-11-28) | −0.12% | −0.12% | **−0.41%** (funding 0.34%, cost 0.71%) | +0.30% |

Per-asset check for BTC/ETH, from raw funding × raw perp close (`validation_audit/b_accounting.py`):

| | BTC train | BTC valid | BTC holdout | ETH train | ETH valid | ETH holdout |
|---|---|---|---|---|---|---|
| Σ raw rate | 0.1555 | 0.0361 | 0.0261 | 0.1674 | 0.0315 | 0.0173 |
| my funding, fixed q (kernel convention) | 0.19019 | 0.06861 | 0.03338 | 0.16839 | 0.03710 | 0.01276 |
| kernel funding component | 0.19019 | 0.06861 | 0.03338 | 0.16839 | 0.03710 | 0.01276 |
| my funding, constant notional 0.667 | 0.10365 | 0.02407 | 0.01742 | 0.11157 | 0.02097 | 0.01156 |
| perp price at split end / entry price | 2.81x | 1.74x | 1.59x | 1.28x | 0.94x | 0.81x |
| kernel basis MTM / mine | 0.00064 / 0.00079 | −0.00041 / −0.00048 | ≈0 / ≈0 | 0.0002 / 0.0 | 0 / −0.0001 | −0.00014 / −0.00014 |
| kernel cost | 0.0021 | 0.0005 | 0.0007 | 0.0036 | 0.0011 | 0.0009 |

What this table shows:
- Funding is computed on the correct notional (perp price × quantity) and with correct timing. The kernel matches my code exactly.
- The basis MTM is tiny and plausible.
- The entry cost is 0.145% (BTC) and 0.178% (ETH) one side, i.e. a 0.29–0.36% round trip, consistent with the claim.
- BTC train funding is overstated by 83% because BTC rose 2.8x while the quantity stayed fixed.

### Claim 1, walk-forward

Holdout +0.06%/yr. I did not reimplement this independently: it is built on the same kernel, so it inherits the notional drift. It also ignores the cost of switching between variants, which makes it optimistic. Neither issue can turn +0.06% into more than 4%.

### Claim 2: cross-funding, best variant from train (`validation_audit/b_cross_funding_notional.py`)

| Pair | Train claimed / kernel / const-notional | Valid kernel / const | Holdout claimed / kernel / const |
|---|---|---|---|
| Binance–OKX | −0.46 / −0.46 / −0.56 | −0.54 / −0.45 | −0.80 / −0.81 / −0.71 |
| Binance–HL | 10.46 / 9.96 (simple) / **7.10** | 2.71 / 2.48 | 0.63 / 0.63 / 0.42 |
| OKX–HL | 10.62 / 10.11 / **7.63** | 2.16 / 2.18 | 0.91 / 0.91 / 0.97 |

Kernel figures are simple annualised (%/yr); the claimed figures are geometric. Holdout gross funding is 1.8–2.4%/yr against costs of 1.4%/yr. Even at zero cost and L=5 (notional 2.5x capital), holdout net is about 1.5–3.3%/yr, which is below rf.

### Claim 3: calendar basis (`validation_audit/c_calendar_basis.py`, DTE window 20–120 days)

| Coin / threshold | Train orig → stale-filtered | Valid | Holdout | Stale entries |
|---|---|---|---|---|
| BTC 0.12 (selected) | 6.84 → 6.84 | 0 | 0 | 0 |
| ETH 0.12 (selected) | 7.40 → **4.98** | 0 | 0 | 2 |
| ETH 0.08 | 8.41 → 6.23 | 0.58 | 0 | 2 |
| ETH 0.04 | 7.48 → 5.87 | 3.24 → 2.78 | 2.27 → 1.30 | 3 |
| BTC 0.04 / 0.06 | 6.99 / 7.19 | 2.46 / 3.19 | 1.33 / 1.22 | 0 |

Example of a stale entry: ETH-25APR25 entered on 2025-03-01 08:00 at F=2297.75. That price comes from 3 consecutive zero-volume hours. The real basis was 7–8%, not 20.4%; the next bar traded at 2264.75.

### Claim 4: stat alpha, train-selected params, annualised net (`validation_audit/c_stat_alpha_costs.py`)

| Family | Holdout base (claimed = reproduced) | Fee 1.5 bp | ½ cost | **Zero cost** |
|---|---|---|---|---|
| XS momentum | −14.8% | −13.1% | −12.2% | −9.5% |
| XS reversal | −24.7% | −20.5% | −18.3% | −11.4% |
| XS funding factor | −18.5% | −17.7% | −17.3% | −16.1% |
| Hourly TS mean reversion | −68.5% | −58.2% | −52.4% | −28.3% |
| Pairs (cointegration) | −12.6% | −10.8% | −10.0% | −7.3% |
| BTC→alt lead-lag | −40.8% | −30.7% | −24.1% | −2.7% |

### Claim 5: vol premium (`validation_audit/f_stats_and_vol.py`)

- Mean P&L per unit vega, monthly entries, BTC: 0.64 with the project's (look-ahead) strike, 0.37 with the strike lagged one day.
- ETH: −4.09 → −4.34.
- Evidence the strike is end-of-day: corr(ΔDVOL close of day D, |return over day D|) = +0.26, versus −0.13 for day D−1.

### Claim 6: funding reconstruction (`validation_audit/e_data_quality.py`, `e_recon_impact.py`)

Method: run `reconstruct_funding_from_premium` over Nov 2025 – Oct 2026 and compare it with the true settlements (1,092 per asset). The stored reconstructed rows for Nov 2026 match the function's output exactly (max diff 0).

| Metric | Median across 20 assets | Worst |
|---|---|---|
| Correlation with true rate | 0.77 | ARB 0.50, LINK 0.53 |
| MAE per settlement | 0.55 bp | ATOM 0.96 bp, APT 0.94 bp |
| Bias per settlement | −0.03 bp | **BNB +0.78 bp** (12-month sum: reconstructed 11.0% vs true 2.5%) |
| Sign agreement | 76% | BNB 43% |
| Effect on always-on holdout (kernel) | −0.12%/yr as reported; −0.10% with the reconstructed period excluded; −0.22% with reconstructed funding zeroed | |

## 3. Audit task findings

### A. Look-ahead / leakage
`validation_audit/test_a_leakage.py` holds 7 tests and all pass. Run it with `python -m pytest validation_audit/test_a_leakage.py`. The tests check:
- Funding settled at T is earned only by a position decided at T−1 or earlier. A position decided at T earns exactly 0. This test fails if the kernel uses `frb[t]` instead of `frb[t+1]`.
- Price P&L over (t, t+1] goes to the position decided at t.
- `portfolio.run` weights earn only the next period's return.
- `research_funding_carry.signal` is unchanged up to t when future funding is perturbed.
- `panel.price_at` returns the close of the bar ending at the label. It matches the next bar's open (median relative difference < 1 bp) and not that bar's close.
- Funding timestamps sit on 00/08/16 UTC, so rounding never moves a settlement by an hour.
- A deliberately leaky t+1 signal beats the causal one, which shows the harness is sensitive.

Leakage found elsewhere, all minor and none in the carry P&L path:
1. Vol premium strike look-ahead (bug G3).
2. `research_stat_alpha.costs` uses the *last* 90 days of ADV for the whole sample (`scripts/research_stat_alpha.py:55`).
3. `cost_series` back-fills the trailing vol/ADV into the first 48 hours (`scripts/research_funding_carry.py:59-61`).
4. `cap_per_vega` is estimated on the first half and then applied in-sample to that same half (`scripts/research_vol_premium.py:68`).

### B. Accounting
- Funding is computed on perp price × quantity with correct timing, and I reproduced it exactly.
- The basis MTM and the costs are plausible.
- **Main bug (G1):** the base quantity `q` is fixed at entry and never re-sized (`qal/backtest/carry.py:41`). The rebalance branch at lines 54–55 charges a cost but leaves `q` unchanged. With committed capital fixed at 1, a 2.8x BTC rally pushes perp notional from 0.67 to 1.87 against equity of about 1. That would need about 2.8 of capital at L=2, so the position is infeasible, and the reported return on capital is inflated. The same issue affects the perp/perp runs.
- The always-on run is never charged an exit cost at the end of the sample. This is minor: about −0.12 pp.

### C. Cost realism
- Carry assumptions are fair to conservative for a retail VIP0 taker: one side is 10 + 5 bp fees plus 0.5–1.5 bp half-spread, so a 0.29–0.36% round trip. Live BTC/ETH spreads are well under 0.5 bp. VIP, BNB discount and maker execution could plausibly cut this to about 0.06–0.10% round trip.
- **None of this flips anything.** Zero-cost holdouts are:
  - carry: +0.30%/yr
  - CEX/HL: ~2%
  - every stat-alpha family: negative
  - calendar basis at any threshold: ≤ 3.2%
- Cost assumptions in the stat-alpha script: impact uses a fixed 3% daily vol and a $50k ticket (`scripts/research_stat_alpha.py:57`). This is reasonable.

### D. Simple concentrated variants (`validation_audit/d_carry_variants.py`)
I tried **6 pre-specified causal variants**. The trailing 30-day APR uses only settlements at or before t. Constant-notional accounting, project costs. Holdout from 2026-02-27, annualised:

| Variant | Holdout net | Avg capital deployed | Net if idle capital earns rf |
|---|---|---|---|
| V1 BTC+ETH always-on | **+1.74%** (funding 1.96%) | 1.00 | 1.74% |
| V2 trailing-30d APR > 10%, 1/N sleeves | −0.01% | 0.00 | 3.99% |
| V3 same, concentrated in qualifying assets | −0.16% | 0.02 | 3.78% |
| V4 BTC/ETH only, APR > 10% | 0.00% (never in) | 0.00 | 4.00% |
| V5 top-3 trailing APR, weekly | −2.81% (funding 2.69%) | 1.00 | −2.81% |
| V6 APR > 5%, concentrated | −13.2% (high turnover) | 0.80 | −12.4% |

- **No variant beats 4% rf.** With the kernel's own accounting, BTC+ETH always-on holdout is about 2.9%/yr, still below rf.
- The 10% APR entry rule, which is what `paper_trade.py` uses, was essentially never triggered after May 2025.
- Trial count for this audit: 6 carry variants, 2 zero-cost diagnostics, 1 inverted TS-MR, 8 calendar threshold/filter combinations, and 4 stat-alpha cost scenarios. Nothing came close to the bar, so no multiple-testing adjustment was needed to reject.

### E. Data quality (`validation_audit/e_data_quality.py`, `e_recon_impact.py`)
- **Duplicates and ordering:** 0 duplicates and no non-monotonic series in the 80 Binance files used.
- **Gaps:** klines and funding have no gaps. The premium index is missing **2026-06-29 (24 hours)** for all 20 assets; that day falls outside the reconstruction window, so it is harmless.
- **Deribit futures:** two contracts (ETH-25OCT24, ETH-27FEB26) have a **zero-price first bar** at listing. It is harmless to entries because the bar lands at 09:00, but it should be cleaned.
- **Manifest false alarms:** every `premium_1h` entry is flagged `ok: False` because the premium index can legitimately be ≤ 0 (`qal/data/store.py:72-73`). Its `abs_ret_gt_25pct` count is meaningless for a premium series.
- **TRX negative funding: CONFIRMED.** Holdout Σ rate = −7.8%, i.e. −10.4% APR, with 60% of settlements negative. Monthly APR fell to −31% in Jun 2026 and −21% in Sep 2026.
- **Funding interval:** every Binance funding row has `interval_h = 8`. I cannot verify this offline. Binance has moved some alt contracts to 4h intervals in the past, so it is worth re-checking when the archive is refreshed.
- **Reconstructed rows:** 82 settlements per asset (from 2026-11-01) enter the holdout and are flagged in the panel but not excluded. Impact on the always-on holdout:
  - −0.12% as reported
  - −0.10% with the reconstructed period excluded
  - −0.22% with reconstructed funding zeroed

  Negligible. Reconstruction accuracy is under claim 6.

### F. Statistical methodology (`validation_audit/f_stats_and_vol.py`)
- **PSR and DSR formulas are correct.** The module matches my independent implementation to 1e-16. The expected-max-SR term is the standard Bailey–López de Prado form.
- The DSR uses `1/sqrt(T)` as the trial-SR dispersion (`stats.py:103`). That is an approximation; the empirical dispersion of the 65 carry trial Sharpes is 3x larger (0.134 vs 0.043 per day). Carry train DSR stays about 1.0 either way, because train SR is huge.
- **Bootstrap "p_mean_le_0" is anti-conservative.** It is a percentile-bootstrap probability, not a null-centred test. Under a true null (AR(1) ρ=0.3, n=275, block 21) it rejects at a **9.7%** rate for a 5% nominal level (`stats.py:81`). It also tests mean ≤ 0, not mean ≤ rf.
- **Sharpe vs rf is pathological on low-volatility streams:** a riskless 3.9%/yr series scores Sharpe −3.5. That is why the reports show −14, −23 and −113. Report the excess return and its CI instead. For timed strategies (low time in market), idle capital should be credited with rf, or rf should be subtracted only while capital is deployed. Without that, the rf-Sharpe penalises timing rules unfairly. In D I report both conventions; neither changes a verdict.
- **Holm and BH are implemented correctly but never called anywhere.** The trial count is per family: carry 65, cross-funding 54, calendar 20, stat alpha 6–16 each, vol 2. No experiment-wide count exists (it would be about 230 or more, plus the unrecorded preliminary screen and the second look at the carry holdout noted in the log). This is adequate only because every family fails OOS anyway.
- `annualized` compounds daily P&L that is non-compounding by construction. Minor.

## 4. Bug list

| ID | File:line | Severity | Description | Changes a conclusion? |
|---|---|---|---|---|
| G1 | `qal/backtest/carry.py:41`, `:54-55` | **High** | Base quantity fixed at entry and never re-sized, while P&L is measured on fixed capital 1. Leverage and notional drift with price. Overstates carry train by about 2x (10.8% → 5.2%) and HL cross-funding train by ~3 pp. The rebalance only charges a cost. | Not the OOS verdicts; it does invalidate the "2024 regime ≈10%/yr" motivation, the capacity table and the in-sample DSR magnitudes. |
| G2 | `scripts/research_calendar_basis.py:107-109` | **Medium** | Entry decided on the last traded price of possibly zero-volume (stale) futures bars. ETH train inflated by ~1.5–2.4 pp. | No (holdout dormant either way). |
| G3 | `scripts/research_vol_premium.py:59` | Medium | DVOL daily *close* (end of day D) used as the strike at D 00:00: a 1-day look-ahead in favour of short vol. Use `dv.shift(1)` or the DVOL open. | No (strengthens the rejection). |
| G4 | `qal/validation/stats.py:81` | Medium | Bootstrap p-value is anti-conservative (9.7% actual vs 5% nominal) and tests 0, not rf. | No. |
| G5 | `qal/validation/stats.py:24` (usage in all reports) | Low–Med | Sharpe net of rf is meaningless for near-riskless streams (values like −113), and no rf credit is given on idle capital for timed strategies. | No. |
| G6 | `qal/validation/stats.py:113-131` | Low | Holm/BH never used; no experiment-wide multiple-testing control. | No. |
| G7 | `qal/data/binance_vision.py:118-134` | Low | Reconstruction is biased for BNB (+0.78 bp per settlement, ~4x the 12-month sum). Already noted as "unreliable" in the log. | No. |
| G8 | `scripts/research_stat_alpha.py:55` | Low | Cost ADV taken from the last 90 days (future data). | No. |
| G9 | `scripts/research_funding_carry.py:59-61` | Low | `.bfill()` of rolling vol/ADV uses future data for the first 48 hours. | No. |
| G10 | `scripts/research_funding_carry.py:219` + kernel | Low | Walk-forward ignores the cost of switching variants; always-on has no terminal exit cost. | No. |
| G11 | `qal/data/store.py:72-73` | Low | Quality check flags every premium-index file as not ok (negative values are legitimate); `abs_ret_gt_25pct` is meaningless for premiums. Zero-price listing bars in 2 Deribit contracts go uncleaned. | No. |

## 5. Recommended fixes
1. **Carry kernel:** re-size `q = notional / pb` at each rebalance, charging the cost of the actual quantity change on both legs. Alternatively, keep notional as a constant fraction of current equity. Re-run claims 1 and 2 and the capacity table. My constant-notional implementation (`validation_audit/d_carry_variants.py::unit_series`) can serve as a reference.
2. **Calendar basis:** require positive volume in the entry bar, or use the mark/mid or a VWAP over the last N bars. Clean zero-price listing bars at ingestion.
3. **Vol premium:** lag DVOL by one day, or use the DVOL open. Estimate capital only on data before each entry.
4. **Statistics:**
   - replace `p_mean_le_0` with a null-centred block bootstrap, or HAC t-test, of the mean excess over rf;
   - report excess return and its CI rather than rf-Sharpe for low-volatility carry;
   - credit rf on idle capital for timed strategies;
   - keep an experiment-wide trial registry (`registry.sqlite` already logs runs) and apply Holm/BH across families.
5. **Paper-trading rule and next step 3:** the 10% APR entry rule never fired after May 2025, and a zero-cost carry still earned below rf. Drop "cost reduction" as the lever and keep only the regime monitor, with constant-notional accounting.
6. **Data refresh:** replace the reconstructed Nov-2026 funding with the official archive when it is published. Verify `interval_h` for alt contracts, which may have moved to 4h.

## 6. What I could not verify
- Whether the parquet data matches the real exchange archives: there is no network access, so I could only check internal consistency.
- The walk-forward figure, beyond the code review: I did not reimplement it.
- Live fee tiers and spreads.
- The OKX live paper-fill cost (0.31%).
- Hyperliquid leg prices: there are no Hyperliquid candles, so basis risk on that leg cannot be measured.

## 7. Remediation status (added by the research team, 2026-11-29; not part of the independent audit)

| ID | Status | What changed | Evidence |
|---|---|---|---|
| G1 | Fixed | Carry kernel resizes both legs to target notional when drift > 10%, charging the traded quantity | `tests/test_core.py::test_constant_notional_resize_audit_g1` |
| G2 | Fixed | Calendar-basis entries require a traded (volume > 0), positive-price futures bar | `scripts/research_calendar_basis.py` |
| G3 | Fixed | DVOL strike lagged one day | `scripts/research_vol_premium.py` |
| G4 | Fixed | Primary test is a batch-means t-test of mean excess over rf (10 batches, t₉). Monte-Carlo size under AR(1) ρ=0.3, n=275: old percentile bootstrap 8.7%, null-centred bootstrap 8.6%, HAC 7.8%, **batch means 5.7%** (2,000 reps). Bootstrap and HAC kept as diagnostics | `scripts/check_test_size.py`, `results/test_size_check.txt`, `tests/test_audit_fixes.py` |
| G5 | Fixed | rf charged only on deployed capital (idle earns rf); excess return and CI are primary; rf-Sharpe suppressed below 0.5% annual vol; arithmetic annualisation and additive drawdown (P&L is non-compounding); explicit ruin flag | `qal/validation/stats.py`, tests |
| G6 | Fixed | Experiment-wide Holm (FWER) and BH (FDR) across all strategies with an OOS test; Holm < 0.05 required for promotion; unlogged looks listed | `results/multiple_testing.json`, `scripts/summarize.py` |
| G7 | Fixed (partly) | Causal intercept-only bias correction, chosen out of sample over a linear fit and a gated shift: total monthly-sum error 1227 → 909 bps, BNB 326 → 49 bps. Per-symbol reliability flag from past OOS error (APT, ARB, BCH, DOT, OP unreliable). It is still an approximation; replace with the official archive | `scripts/check_reconstruction.py`, `results/reconstruction_check.csv`, `results/reconstruction_reliability.json` |
| G8 | Fixed | Stat-alpha costs use trailing 90-day ADV up to t (1% impact fallback before 24h of history); `portfolio.run` accepts time-varying costs | `tests/test_audit_fixes.py::test_g8_*` |
| G9 | Fixed | No backward fill in carry cost inputs; conservative defaults until history exists | `tests/test_audit_fixes.py::test_g9_*` |
| G10 | Fixed | Walk-forward re-runs stitched per-hour targets through the kernel, so switching pays real costs (21 switches); positions open at end of data pay an exit cost | `tests/test_audit_fixes.py::test_g10_*` |
| G11 | Fixed | Quality checks are dataset-aware (premium index is signed); zero-price Deribit listing bars dropped at ingestion and in the two stored contracts; all 303 datasets pass | `qal/data/store.py`, `tests/test_audit_fixes.py::test_g11_*` |
| Other | Fixed | DSR uses the empirical dispersion of trial Sharpes (carry train DSR ≈ 1.0 → ≈ 0); vol-study capital buffer is causal (expanding prior-worst); calendar stress and holdout use one shared window; `interval_h` verified (all 20 contracts on 8h throughout per the archive) | |

**No out-of-sample verdict changed** after these fixes. The audit's conclusion stands: no strategy beats the risk-free rate.
