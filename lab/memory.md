## Lab memory (as of 2026-12-13, analyst session 2)
### Integrity / tooling (unresolved, needs a human)
- Equity is -18.9%. R and P&L disagree: meanrev_bb#2 shows +1.06R from a +196R outlier, but its PF is 0.83 and P&L is negative. R accounting needs an audit.
- Walk-forward segment 1 is ALWAYS empty (n=0), so "≥2/3 segments positive" really requires both remaining segments to be positive. This explains the rejections of #39, #42 and #43. Needs fixing.
- The backtester covers about 45 days. `--markets` is ignored with `--variant`.
- The allocator needs a min-sample gate.
- Bash may be denied in don't-ask mode. Run single plain backtest commands, one at a time.
### Controls (important)
- The equities-only random control is NOISY. 12/13 gave +0.48R (n=70). The same command on 12/13 later gave -0.15R (CI -0.47..+0.20, n=72). The noise band is about ±0.5R at n≈70.
- Do not conclude anything from a single backtest where the variant sits within ±0.5R of the control. The live all-market control is -0.33R (n=203) and is dragged down by crypto.
### Evidence
- breakout_orb#1: live +0.47R (CI +0.03..+0.90, n=61). Walk-forward backtest +0.02R (CI -0.30..+0.33, n=76), segments 0, +0.27 and -0.22. Not confirmed, so treat the live edge as probably small-sample or beta.
- trend_ema#1: backtest walk-forward +0.31R (CI crosses 0). Live last-30 is -0.27R. trend_ema#5 (+0.80R, n=32, graduated) overlaps #1's trades. #3 is +0.39R with a CI crossing 0. #6, #7 and #8 are negative at n=13–17.
- meanrev_bb#5 +0.57R (n=24) is GLD/AVGO-concentrated, so unproven. meanrev_bb#3 shows no edge.
- vwap_revert (-0.27R, n=150) and squeeze (-0.52R, n=64): no edge. Retire vwap_revert#2 if it is negative at n≥20.
- Crypto -0.49R (n=250) against equities +0.07R, the most consistent signal. Shorts +0.44R against longs -0.27R (regime-confounded: SPY -6.8% over 20 days).
- Exit mix: stop -0.94R, time +0.69R, target +1.91R.
- Market SMA50 filter hurts trend (#40); don't retry. Dow/hour slices are noise.
### Rejected
- #44 retire trend_ema#2 (n=32, +0.01R): rejected, no evidence.
- #43 filter on trend_ema#1: rejected, 1/3 segments positive.
### Hypotheses
- H1 (crypto exclusion helps trend/all): attribution OOS +0.07R. Parked until walk-forward segment 1 is fixed.
- H7 (edge is regime/beta-driven): strongly supported, since the random control swings +0.48R to -0.15R and breakout_orb#1 does not beat random.
- H5 (atr_pct filter, #6) and H8 (long holds, #8): watch live until n≥30.
### Next session
- No new variants until accounting and walk-forward are fixed or a variant beats the live control with a non-overlapping CI.
- Review #6, #7 and #8 at n≥30. Revisit meanrev_bb#2 on probation. Check whether the crypto exclusion can be proposed as a filter once walk-forward is repaired.
- Prefer live data accumulation over repeated backtests (budget use is about $0.2 per run).
