## Lab memory (as of 2026-12-16, analyst session 4)
### Integrity / tooling (unresolved, needs a human)
- Equity is -19.7%. R and P&L disagree: meanrev_bb#2 shows +1.06R from a +196R outlier, but its PF is 0.83 and P&L is -224. R accounting needs an audit.
- Walk-forward segment 1 is ALWAYS empty (n=0), so passing needs both remaining segments positive. This probably explains the filter rejections (#39, #42, #43, maybe #45).
- The backtester covers about 45 days. `--markets` is ignored with `--variant`.
- The allocator needs a min-sample gate (crypto_mtf#1 had 0.08 allocation at n=4).
- Run single plain backtest commands, one at a time.
### Controls
- The equities-only random control is noisy (±0.5R at n≈70). The live all-market control is -0.34R (n=214).
### Evidence (12/16)
- trend_ema#5 is +0.73R (CI +0.26..+1.24, n=38), the only CI excluding zero, but last-30 is +0.02R. It overlaps #1's trades.
- breakout_orb#1 is +0.39R (CI +0.03..+0.75, n=73), last-30 -0.04R. Likely beta.
- trend_ema#6, #7 and #8 are negative at n=19–24. Review at n≥30. Retire if still negative.
- meanrev_bb#5 is +0.39R (n=37, PF 2.09), GLD/AVGO-concentrated. vwap_revert#2 is +0.16R at n=15 (one outlier). Retire it if negative at n≥20.
- vwap_revert (-0.29R, n=137) and squeeze (-0.57R, n=46): no edge.
- Crypto is -0.52R vs equities +0.06R, the most consistent signal. Shorts +0.41R vs longs -0.29R (regime-confounded).
- Exit mix: stop -0.94R (8% win), time +0.76R, target +1.95R.
- mkt_dist_sma50 importance is non-monotonic (-0.59R below -7.16%, +0.58R next bucket). Treat as noise. The market SMA50 filter hurt trend (#40); don't retry.
### Rejected
- #44 retire trend_ema#2 (no evidence). #43 filter on trend_ema#1 (1/3 segments). #45 filter on trend_ema#3 (-0.06R expectancy).
### Hypotheses
- H1 (crypto exclusion helps): attribution OOS +0.04R. #45 was rejected on trend_ema#3. Proposed 12/16 on trend_ema#1, pending.
- H7 (edge is regime/beta-driven): strongly supported.
- H5 (atr_pct filter: high atr_pct +0.27R) and H8 (long holds): watch live until n≥30.
### Next session
- No new variants until accounting and walk-forward are fixed. Check the #1 filter result. Review the incubating variants at n≥30.
