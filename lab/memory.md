## Lab memory (as of 2026-12-13, strategist session)
### Integrity / tooling (unresolved, needs a human)
- Equity is -18.9%. R and P&L disagree: meanrev_bb#2 shows +1.06R from a +196R outlier while its PF is 0.83 and P&L is negative. R accounting needs an audit.
- Walk-forward segment 1 is ALWAYS empty (n=0), so "≥2/3 segments positive" really means both remaining segments must be positive. This explains part of the rejections of #39, #42 and #43. Needs fixing.
- The backtester covers about 45 days. `--markets` is ignored with `--variant`.
- The allocator needs a min-sample gate.
- Bash was denied mid-session on both 12/10 and 12/13 (don't-ask mode, probably triggered by piped or looped commands). Run single plain backtest commands, one at a time, and run the most important ones first.
### Controls (important)
- 12/13 backtest, equities-only random control: **+0.48R (CI +0.11..+0.87, n=70, win rate 63%)**. The falling, trending tape (SPY -6.8% over 20 days) rewards the standard exits for any entry. Equity variants must beat THIS, not the live all-market random result (-0.33R, which crypto drags down).
### Evidence
- trend_ema#1 backtest walk-forward: +0.31R (CI -0.11..+0.75, n=86), with segments 0, +1.02R and -0.29R. Live last-30 is -0.27R. It does not beat the equities control, so its edge is decaying or was beta.
- trend_ema#3 live +0.39R (CI crosses 0). #5 live +0.80R (CI +0.28..+1.39, n=32), but it overlaps #1's trades. #6, #7 and #8 are negative at n=12–17.
- breakout_orb#1 live +0.47R (CI +0.03..+0.90, n=61) is the only live CI that excludes 0, but it is roughly equal to the equities control. An earlier backtest gave -0.05R and has not been reconciled.
- meanrev_bb#5 +0.57R at n=24, GLD/AVGO-concentrated, unproven. meanrev_bb#3 shows no edge (+0.06R, n=106).
- vwap_revert -0.19R (n=161) and squeeze -0.49R: no edge.
- Crypto -0.48R (n=248) against equities +0.06R. Shorts +0.40R against longs -0.26R (regime-confounded).
- Exit mix: target +1.91R, time +0.71R, stop -0.95R.
- The market SMA50 filter hurts trend (#40); don't retry. Dow/hour/dist_sma50 slices are noise.
### Proposals in flight
- 12/13: retire trend_ema#2 (n=32, +0.01R, PF 0.69, drawdown 42%).
### Hypotheses
- H1 (crypto exclusion helps trend): attribution shows +0.11R OOS, but walk-forward kept rejecting it, partly because of the segment-1 bug. Parked until walk-forward is fixed.
- H7 (edge is regime/beta-driven): STRENGTHENED, since the equities random control is +0.48R. Next, test whether variants beat random within regime buckets.
- H5 (atr_pct filter, #6) and H8 (long holds, #8): watch live until n≥30.
### Next session
- First run `--family random_entry --markets equities` and `--variant breakout_orb#1 --walk-forward 3`, one command each.
- Check the outcome of the trend_ema#2 retirement.
- Revisit meanrev_bb#2 if probation has not resolved it.
- Retire vwap_revert#2 if it is negative at n≥20. Review #6, #7 and #8 at n≥30.
- No new families or variants until a variant beats the equities control and accounting is fixed.
