## Lab memory (as of 2026-12-07, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -18.75%. R and P&L disagree (meanrev_bb#2 shows +1.06R expectancy but PF 0.83 and negative P&L, due to a +196R NVDA outlier). Stops below -1R, positive "stop" exits and 9000+ min holds appear. R accounting needs an audit.
- breakout_orb#1 live +0.55R (CI +0.16..+0.93, n=51) vs earlier backtest -0.05R. Don't add orb variants until reconciled.
- Backtester has ~45 days; walk-forward segment 1 is always empty. `--markets` is ignored with `--variant`.
- Allocator needs a min-sample gate (breakout_donchian#2 has alloc 0.11 on n=1).
### Controls
- Live random: -0.41R (n=175), dominated by crypto. Equities-only backtest random: +0.05R. Judge equity variants against the equity control.
### Evidence
- trend_ema (equities) is the core edge (45d +0.28R, n=238). #3 live +0.50R (CI -0.08..+1.04). Adding mkt_dist_sma50>-6 filter to trend HURTS; don't retry.
- trend_ema#5's +1.49R (n=17) is mostly one META trade shared with #1; not independent.
- trend_ema#6,#7,#8 have n≤3 (incubating, no information yet). meanrev_bb#5 n=5.
- vwap_revert has no edge (-0.25R, n=155); vwap_revert#2 -0.79R n=7. squeeze is retired.
- Crypto -0.50R vs equities +0.06R; BTC down 28% in 20d. Shorts +0.45R vs longs -0.30R (regime-confounded).
- Exit mix: time +0.74R, target +1.84R, stop -0.99R.
- Dow/hour slices are likely noise; do not act on them.
### Hypotheses
- H1: crypto exclusion helps trend: supported by attribution; proposed 12/07 as a filter on trend_ema#4 (untested; #32 earlier failed 1/3 segments).
- H5: atr_pct>0.2 (trend_ema#6): watch live.
- H8: longer trend holds (trend_ema#8): watch live.
- H7: edge is regime-dependent. Open.
### Next session
- No backtests were run 12/06 or 12/07 (budget); check the outcome of the #4 filter proposal.
- Check live performance of trend_ema#5-#8 and meanrev_bb#5 at n≥20.
- Retire vwap_revert#2 if still negative at n≥20.
- No new families until accounting is fixed.
