## Lab memory (as of 2026-12-08, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -18.7%. R and P&L disagree (meanrev_bb#2 shows +1.06R but PF 0.83 and negative P&L, due to a +196R NVDA outlier). Stops below -1R, positive "stop" exits and 9000+ min holds appear. R accounting needs an audit.
- breakout_orb#1 live +0.58R (CI +0.18..+0.98, n=52) vs earlier backtest -0.05R. Don't add orb variants until reconciled.
- Backtester has ~45 days; walk-forward segment 1 is always empty. `--markets` is ignored with `--variant`.
- Allocator needs a min-sample gate (breakout_donchian#2 got alloc 0.11 on n=1; crypto_mtf#1 has 0.11 on n=2).
### Controls
- Live random: -0.37R (n=183), dominated by crypto. Equities-only backtest random: +0.05R. Judge equity variants against the equity control.
### Evidence
- trend_ema (equities) is the core edge (45d +0.27R, n=252). #3 live +0.52R (CI -0.04..+1.20). Adding the mkt_dist_sma50>-6 filter to trend HURTS; don't retry.
- trend_ema#5's +1.48R (n=18) is mostly one META trade shared with #1; not independent.
- trend_ema#6,#7,#8 have n≤4 (no information yet). meanrev_bb#5 n=9.
- vwap_revert has no edge (-0.23R, n=156); vwap_revert#2 -0.44R n=8. squeeze is retired.
- Crypto -0.48R vs equities +0.07R; BTC down 27% in 20d. Shorts +0.46R vs longs -0.28R (regime-confounded).
- Exit mix: time +0.73R, target +1.84R, stop -0.99R.
- Dow/hour slices are likely noise; do not act on them.
### Hypotheses
- H1: crypto exclusion helps trend: supported by attribution. #39 (trend_ema#4 filter) rejected 1/3 segments. Proposed again 12/08 on trend_ema#1, untested.
- H5: atr_pct>0.2 (trend_ema#6): watch live.
- H8: longer trend holds (trend_ema#8): watch live.
- H7: edge is regime-dependent. Open.
### Next session
- No backtests were run 12/06-12/08 (budget); check the outcome of the #1 filter proposal.
- Check live performance of trend_ema#5-#8 and meanrev_bb#5 at n≥20.
- Retire vwap_revert#2 if still negative at n≥20.
- No new families until accounting is fixed.
