## Lab memory (as of 2026-12-04, analyst session)
### Integrity / tooling (unresolved, needs a human)
- Equity -17.2% since start. R and P&L disagree for meanrev_bb#2 (+1.06R, PF 0.84, P&L -224); an NVDA +196R outlier contaminates all-time stats. Prefer evidence where PF, P&L and R agree.
- Stop exits below -1R and 9000+ min holds suggest gaps or R-accounting issues. Needs an audit.
- Live vs backtest mismatch: breakout_orb#1 is live +0.58R (n=50, PF 4.4) but the 45d backtest gives n=85, -0.05R, PF 0.85. Do not trust orb until reconciled.
- Backtester has ~30-45 days of bars; walk-forward segment 1 is empty. `--markets` is ignored with `--variant`. Run one backtest per command; no pipes except head.
- The allocator needs a min-sample gate (crypto_mtf#1 holds 0.05 alloc at n=2, -1.69R).
- Backtest acceptance has weak predictive value. Filter acceptance bar is relative to the incumbent, so small, noisy differences get rejected (#30, #31).
### Controls
- Live random entry: -0.44R (n=167).
### Evidence
- trend_ema family: +0.36R over 45d (n=218). #3 (equities-only via is_crypto filter) is the best: live +0.57R, backtest +0.33R (CI -0.04..+0.71), PF 2.0, DD 3.9%. #1 +0.23R. #5 correlates with #1 (same META trades). #2 (1h 9/30) has no edge (+0.02R, n=28); the retire was rejected 12/03.
- Crypto -0.53R vs equities +0.08R (OOS filter delta +0.16R). Shorts +0.47R vs longs -0.30R, regime-confounded.
- meanrev_bb is about 0R; vwap_revert has no edge (#1 retired, #2 -0.79R n=7); squeeze is retired.
- Weak/untested features: low atr_pct (<0.2) is -0.36R; Sat/Sun/Mon are bad; Tue/Wed are good; mkt_dist_sma50 < -6% is -0.42R.
### Hypotheses
- H1: Crypto exclusion helps trend variants. Supported. Proposed 12/04 for trend_ema#4.
- H5: atr_pct>0.2 filter helps. Proposed 12/04 for trend_ema#3 (untested in backtest).
- H6: orb tweaks. On hold until live vs backtest is reconciled.
- H7: Edge is regime-dependent (market weakness). Needs more days of data.
### Next session
- Check the outcomes of the trend_ema#4 crypto filter and the trend_ema#3 atr_pct filter.
- Revisit meanrev_bb#1/#2 and vwap_revert#2 retirements when vwap_revert#2 has n≥20.
- No new families until accounting is fixed.
