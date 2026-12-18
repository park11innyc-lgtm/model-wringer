# Model wringer: method reference

Enough detail to rebuild every test. The reference implementation is https://github.com/park11innyc-lgtm/model-wringer (MIT).

## Data and walk-forward

- Defaults: 5 liquid tickers (for example AAPL, MSFT, SPY, JPM, XOM), daily bars, lookback 90, horizon 5 bars, 50 sampled paths per forecast, 252 test origins, step 2.
- At each origin `t`: give the model bars `[t-lookback+1 .. t]` only. Realized return = close[t+h] / close[t] - 1.
- Per row store: ticker, date, horizon, `p_up` (share of sampled terminal returns > 0), `exp_ret` (mean sampled return), `hist_ret` (return over the lookback window), `act_ret` (realized), and the samples if scoring density.
- Verify alignment at score time: each row's origin close must match the stored close. A mismatch is an error, never a silent refit.
- Score one horizon at a time.

## Directional battery

- **AUC**: Mann-Whitney AUC of a score against `act_ret > 0`.
- **Within-ticker rank**: rank `p_up` within each ticker, scaled to (rank - 0.5) / n, so tickers pool fairly. Compute AUC on these ranks.
- **Circular-shift null**: within each ticker, roll `p_up` by k*3 rows for k = 1..60 and recompute within-ticker AUC. This keeps autocorrelation intact. Null = mean and sd of those 60 AUCs. Beats null = observed AUC > mean + 2 sd.
- **Free rules**: reversal scores each row by -`hist_ret`; momentum by +`hist_ret`. They are mirror images, so the better free rule AUC = max(a, 1 - a) of the reversal AUC.
- **Paired edge**: AUC(model ranks) - AUC(better free rule ranks). Date-block bootstrap: pick random contiguous runs of `block` dates (n = 800 replicates, number of blocks = dates // block), recompute the paired difference, take the 2.5/97.5 percentiles. Do this at block lengths 5, 10 and 20; the gate is the lowest lower bound across all three. Need at least 2 blocks of dates, otherwise the CI is undefined (report it, don't pass it).
- **Calibration bias**: (mean `exp_ret` - mean `act_ret`) in bps.

## Density battery

- **Fair CRPS** for samples x and outcome y: mean|x - y| - (1 / (2m(m-1))) * sum over i≠j of |x_i - x_j|.
- **Baselines**: EWMA volatility (lambda 0.94, scaled by sqrt(horizon)) as a normal; GARCH(1,1) fitted on the lookback returns in percent; trailing histogram of past h-bar returns. Report the share of failed GARCH fits; above 10%, don't call GARCH "competitive".
- **Centered density**: subtract the sample mean before scoring so a directional miss isn't counted twice.
- **PIT**: share of samples below y; a calibrated model gives a flat PIT histogram (check with a KS statistic).
- **80% coverage**: share of outcomes inside the 10th to 90th percentile of samples. Expect about 0.80.
- **Paired CRPS difference** model minus baseline, with a date-block CI. Losing to any baseline = density FAIL.

## Known-answer checks (run before any real model)

- Noise model (random `p_up`): must FAIL at several seeds.
- Oracle that peeks at a noisy version of the realized return: must PASS.
- In a synthetic world where reversal works, a pure reversal model and a clone of it must come out ATTRIBUTED, not PASS.
- Hardcode a verdict in your scorer and confirm these checks then fail. A test suite that can't fail proves nothing.
