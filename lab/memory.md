## Lab memory (as of 2026-12-03, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -14.7% since start. R and P&L disagree for meanrev_bb#2 (+1.06R, PF 0.84, P&L -224); the NVDA +196R outlier contaminates all-time stats. Prefer evidence where PF, P&L and R agree.
- Stop exits below -1R and long holds (9000+ min) suggest gaps or R-accounting issues. Needs an audit.
- Backtester has ~30 days of bars; walk-forward segment 1 is empty. `--markets` is ignored with `--variant`. Run one backtest per command; no pipes or loops except head.
- The allocator needs a min-sample gate: crypto_mtf#1 holds 0.14 alloc at n=2 and -1.69R.
- Backtest acceptance has weak predictive value (trend_ema#4 accepted, then negative live). Filter #29 on trend_ema#4 was rejected (-0.00R).
### Controls
- Live random entry: -0.44R (n=160).
### Evidence
- breakout_orb#1: n=46, +0.62R (CI +0.17..+1.09), PF 4.7. The only variant clearly beating control. orb#2 faded (+0.22R, PF 0.90).
- trend_ema#1 (+0.25R live) and #3 (+0.59R) are positive but their CIs span zero. trend_ema#5 incubating (n=11, +2.3R) is correlated with #1 (same META trade). Backtest 12/03: trend_ema#1 equities-only n=54, +0.64R (CI +0.22..+1.16), PF 2.97, DD 3.9%, vs all-markets +0.45R, PF 1.73, DD 10%.
- trend_ema#2 (1h 9/30) has no edge: backtest -0.33R, live -657 P&L. Retire proposed 12/03.
- meanrev_bb family is about 0R. squeeze#1 was retired 12/02. vwap_revert has no edge (#1 retired; #2 is -0.79R, n=7).
- Crypto is -0.52R, equities +0.08R. Shorts +0.48R vs longs -0.29R (regime-confounded: SPY and BTC below SMA50). Stops are 533 trades at about -1R, the structural cost.
- Weak features: Sat/Sun and Mon are bad, Tue/Wed are good; high atr_pct is good; low atr_pct (<0.2) is -0.40R. These are untested as filters.
### Hypotheses
- H1: Crypto exclusion helps. Supported by the trend_ema#1 backtest (DD only, same P&L). Filter proposed 12/03.
- H2: Meanrev with slower timeframe and more extreme entries is better. Weak.
- H3: ret_20 cap on meanrev. Untested.
- H5: Excluding low atr_pct (<0.2) helps. Untested; candidate for orb/trend filters.
- H6: orb variants with r_mult or or_minutes tweaks. Untested; wait for orb#1 n>=60.
### Next session
- Check the outcomes of the trend_ema#1 crypto filter and the trend_ema#2 retire.
- Test an atr_pct > 0.2 filter on trend_ema#3 and orb#1.
- Consider retiring meanrev_bb#1, meanrev_bb#2 and vwap_revert#2 if they stay at or below zero.
- No new families until accounting is fixed.
