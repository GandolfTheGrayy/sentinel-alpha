## Lab memory (as of 2026-12-06, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -17.7%. R and P&L disagree for meanrev_bb#2 (a +196R NVDA outlier). Positive "stop" exits appear, stop exits fall below -1R, and holds run 9000+ min. R accounting needs an audit.
- Live vs backtest mismatch on breakout_orb#1 (live +0.58R vs backtest -0.05R). Don't add orb variants until reconciled.
- Backtester has ~45 days; walk-forward segment 1 is always empty. `--markets` is ignored with `--variant`.
- Allocator needs a min-sample gate.
### Controls
- Live random: -0.42R (n=173), dominated by crypto. Equities-only backtest random: +0.05R. Judge equity variants against the equity control.
### Evidence
- trend_ema (equities) is the core edge (45d attribution +0.35R, n=224). #3 backtest +0.46R. Adding a mkt_dist_sma50>-6 filter to trend HURTS; don't retry.
- trend_ema#5's +1.64R (n=16) is mostly one META trade shared with #1. It is not independent evidence.
- Accepted 12/04: trend_ema#6 (atr_pct filter), #7, #8 (longer hold), meanrev_bb#5. #1 retired. #2's retirement was rejected (+1.06R live, wide CI).
- #32 (trend_ema#4 crypto filter) was rejected with 1/3 segments positive.
- vwap_revert has no edge (-0.25R); squeeze is retired.
- Crypto is -0.52R vs equities +0.08R; BTC is in a deep downtrend. Shorts +0.46R vs longs -0.29R (regime-confounded).
- Time exits average +0.75R and target exits +1.84R; stop exits are -0.99R.
### Hypotheses
- H1: crypto exclusion helps trend: supported.
- H5: atr_pct>0.2 (trend_ema#6): watch live.
- H8: longer trend holds capture more (trend_ema#8): watch live.
- H7: edge is regime-dependent. Open.
### Next session
- No backtests were run 12/06 (budget); no proposals made.
- Check live performance of trend_ema#5-#8 and meanrev_bb#5 at n≥20.
- Retire vwap_revert#2 if still negative at n≥20.
- No new families until accounting is fixed.
