## Lab memory (as of 2026-12-14, analyst session 3)
### Integrity / tooling (unresolved, needs a human)
- Equity is -20.3%. R and P&L disagree: meanrev_bb#2 shows +1.06R from a +196R outlier, but its PF is 0.83 and P&L is negative. R accounting needs an audit.
- Walk-forward segment 1 is ALWAYS empty (n=0), so "≥2/3 segments positive" really requires both remaining segments to be positive. This explains earlier filter rejections (#39, #42, #43). Needs fixing.
- The backtester covers about 45 days. `--markets` is ignored with `--variant`.
- The allocator needs a min-sample gate: crypto_mtf#1 has 0.08 allocation at n=4 and -0.85R.
- Bash may be denied in don't-ask mode. Run single plain backtest commands, one at a time.
### Controls
- The equities-only random control is noisy: the noise band is about ±0.5R at n≈70. Do not conclude anything from a single backtest within ±0.5R of the control.
- The live all-market control is -0.34R (n=208) and is dragged down by crypto.
### Evidence (12/15)
- breakout_orb#1 is +0.52R (CI +0.11..+0.94, n=65) but last-30 is +0.10R. The earlier walk-forward did not confirm it. Probably small-sample or beta.
- trend_ema#5 is +0.75R (CI +0.23..+1.30, n=33), but it overlaps #1's trades. #3 is +0.37R with a CI crossing 0. #6, #7 and #8 are negative at n=13–19. Review them at n≥30.
- meanrev_bb#5 is +0.41R (n=31, PF 2.09) and GLD/AVGO-concentrated. vwap_revert#2 is +0.08R at n=14, driven by one outlier win. Retire it if it is negative at n≥20.
- vwap_revert (-0.30R, n=136) and squeeze (-0.53R, n=56): no edge.
- Crypto is -0.48R against equities +0.07R, the most consistent signal. Shorts +0.45R against longs -0.28R (regime-confounded: SPY down 6.8% over 20 days).
- Exit mix: stop -0.94R, time +0.70R, target +1.94R. Dow/hour slices are noise. The market SMA50 filter hurts trend (#40); don't retry.
### Rejected
- #44 retire trend_ema#2: rejected, no evidence. #43 filter on trend_ema#1: rejected, 1/3 segments positive.
### Hypotheses
- H1 (crypto exclusion helps): attribution OOS +0.05R. Proposed 12/14 as a filter on trend_ema#3, pending the result. Watch for rejection caused by the walk-forward segment 1 bug.
- H7 (edge is regime/beta-driven): strongly supported.
- H5 (atr_pct filter) and H8 (long holds): watch live until n≥30.
### Next session
- No new variants until accounting and walk-forward are fixed. Prefer live data to backtests (about $0.2 per run). Check the outcome of the crypto filter proposal.
