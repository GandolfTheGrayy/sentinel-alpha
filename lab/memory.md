## Lab memory (as of 2026-12-09, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -19%. R and P&L disagree (meanrev_bb#2 +1.06R but PF 0.83, negative P&L, due to a +196R NVDA outlier). Stops below -1R, positive "stop" exits and 9000+ min holds appear. R accounting needs an audit.
- breakout_orb#1 live +0.49R (CI +0.07..+0.93, n=55) vs earlier backtest -0.05R. Don't add orb variants until reconciled.
- Backtester has ~45 days; walk-forward segment 1 is always empty. `--markets` is ignored with `--variant`.
- Allocator needs a min-sample gate (tiny-n variants got large alloc).
### Controls
- Live random: -0.36R (n=188), dominated by crypto. Equities-only backtest random: +0.05R. Judge equity variants against the equity control.
### Evidence
- trend_ema (equities) is the core edge (45d +0.20R, n=300). #3 live +0.44R (CI -0.09..+1.02). The market SMA50 filter on trend HURTS (#40 rejected 12/08); don't retry.
- trend_ema#5 +1.04R n=25 but overlaps #1 trades (a single META trade); not independent.
- trend_ema#4 -0.02R n=76: retire proposed 12/09.
- trend_ema#6,#7,#8 n<=11, no information yet. meanrev_bb#5 +0.86R n=17 (CI +0.06..+1.71, GLD-heavy), promising.
- vwap_revert no edge (-0.19R n=161); vwap_revert#2 n=13 +0.19R, driven by a single GLD win. squeeze is retired.
- Crypto -0.48R vs equities +0.07R. Shorts +0.41R vs longs -0.25R (regime-confounded).
- Exit mix: time +0.71R, target +1.91R, stop -0.95R.
- Dow/hour slices are likely noise; do not act on them.
### Hypotheses
- H1: crypto exclusion helps trend: supported by attribution (OOS +0.11R). Proposed 12/09 on trend_ema#3 as a filter; untested by backtest.
- H5: atr_pct>0.2 (trend_ema#6): watch live.
- H8: longer trend holds (trend_ema#8): watch live.
- H7: edge is regime-dependent. Open.
### Next session
- Check outcome of the #3 crypto filter and the #4 retire.
- Backtest the crypto exclusion on trend_ema#1 if budget allows.
- Check live trend_ema#5-#8 and meanrev_bb#5 at n>=20.
- Retire vwap_revert#2 if negative at n>=20.
- No new families until accounting is fixed.
