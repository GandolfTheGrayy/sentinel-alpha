## Lab memory (as of 2026-12-10, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -19.6%. R and P&L disagree (meanrev_bb#2 +1.06R but PF 0.83 and negative P&L, from a +196R NVDA outlier). Stops below -1R, positive "stop" exits and 9000+ min holds appear. R accounting needs an audit.
- breakout_orb#1 live +0.50R (CI +0.09..+0.89, n=58) against an earlier backtest of -0.05R. Don't add orb variants until reconciled.
- Backtester covers ~45 days. Walk-forward segment 1 is always empty. `--markets` is ignored with `--variant`.
- The allocator needs a min-sample gate: tiny-n variants got large allocations.
- The Bash tool was denied mid-session on 12/10 (don't-ask mode). Only one backtest ran.
### Controls
- Live random: -0.36R (n=189), dominated by crypto. The equities-only backtest random control is +0.05R. Judge equity variants against the equity control.
### Evidence
- trend_ema equities is the core edge (45d +0.16R family; #1 backtest +0.38R, CI +0.02..+0.77, n=99, DD 16%). #3 live +0.40R (CI -0.11..+0.90). The market SMA50 filter on trend HURTS (#40 rejected); don't retry.
- #42 (crypto filter on #3) was rejected on walk-forward, with 1/3 segments positive.
- trend_ema#4 was retired 12/10.
- trend_ema#5 +0.91R n=27 overlaps #1 trades, so it is not independent.
- trend_ema#6/#7/#8 are negative at n of 8 to 13, which is too few to act on.
- meanrev_bb#5 +0.76R (CI +0.02..+1.65), n=21, is GLD/AVGO-concentrated and promising but unproven.
- vwap_revert has no edge (-0.19R, n=161). squeeze is retired.
- Crypto -0.48R against equities +0.07R. Shorts +0.42R against longs -0.26R (regime-confounded).
- Exit mix: time +0.71R, target +1.90R, stop -0.94R.
- Dow/hour and dist_sma50 bucket slices are likely noise; don't act on them.
### Hypotheses
- H1: crypto exclusion helps trend. Attribution OOS +0.11R. Proposed 12/10 as a filter on trend_ema#1. The backtest is still missing.
- H5: atr_pct>0.2 (trend_ema#6): watch live.
- H8: longer trend holds (trend_ema#8): watch live.
- H7: edge is regime-dependent. Open.
### Next session
- Check the outcome of the #1 crypto filter.
- Run walk-forward on the crypto exclusion for trend_ema.
- Check meanrev_bb#5 and trend_ema#5-#8 at n>=20.
- Retire vwap_revert#2 if negative at n>=20.
- Consider retiring meanrev_bb#2 (probation, DD 43%) and trend_ema#2 (DD 38%, PF 0.69).
- No new families until accounting is fixed.
