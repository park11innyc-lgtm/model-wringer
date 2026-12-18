---
name: model-wringer
description: Test whether an AI price-forecasting or trading-signal model has real predictive edge, using a walk-forward battery with no-skill nulls and free baseline rules. Use when asked to evaluate a price model, check whether a model "has edge", vet a repo or paper claiming market prediction, or judge a backtest that looks too good. Research only, never trading advice.
---

# Model wringer

Most "AI price models" lose to a one-line rule once you test them honestly. This skill runs the battery that found a published candlestick foundation model had no detectable edge, and reports the verdict as it comes out, FAIL included.

This is research tooling. Never turn a verdict into a buy, sell or position recommendation.

## Two routes

1. **Package route (preferred).** With the user's OK to install a package, clone the MIT-licensed reference implementation at https://github.com/park11innyc-lgtm/model-wringer into a virtual environment and use its CLI:
   - `python -m wringer.cli run --adapter noise --out noise.csv` then `score --csv noise.csv` must say FAIL. If noise passes, stop: the setup is broken.
   - Wire the model: subclass `wringer.adapters.ModelAdapter`, implement `sample_terminal_returns(hist, horizon, n_samples, rng)` returning terminal simple returns versus the last close in `hist`, using only `hist`.
   - `run --adapter mymod:MyAdapter --out run.csv`, then `score --csv run.csv --density`.
2. **Rebuild route.** If installing is not allowed, rebuild each test from `reference.md` in this skill. Before trusting your rebuild, run it on pure noise (must FAIL) and on a known-answer oracle (must PASS).

## Procedure

1. **Pin the claim.** What does the model say it predicts: direction, return size, or a distribution? Over what horizon and universe?
2. **Walk forward with no lookahead.** At each test date the model sees only data up to that close. Record the forecast and the realized forward return.
3. **Score direction** against the circular-shift null and against the free reversal and momentum rules (see `reference.md`).
4. **Score density** if the model outputs paths or a distribution: fair CRPS, PIT and 80% coverage against EWMA, GARCH(1,1) and a trailing histogram.
5. **Report the verdict** with the numbers behind it.

## Verdicts

- **FAIL**: within-ticker AUC is not above null mean + 2 sd. No signal.
- **ATTRIBUTED**: beats the null but not the better free rule. The model repackages a one-line baseline. Not worth using.
- **PASS**: beats the null AND the paired AUC(model) minus AUC(better free rule) has a date-block CI above 0 at block lengths 5, 10 and 20. PASS is necessary, not sufficient: next come more tickers, longer windows and costs.
- **Density FAIL**: the model's centered density loses fair CRPS to any free baseline. Not usable as a scenario generator either.
- **Calibration warning**: mean predicted minus realized return beyond 100 bps. Probabilities can't be taken at face value.

## Discipline

- Report ATTRIBUTED as ATTRIBUTED. Never soften it into "encouraging" or "worth watching".
- Pooled AUC lies when tickers have level offsets. Rank within ticker first.
- Overlapping forecast windows inflate naive significance. Trust the permutation and date-block numbers, not an iid bootstrap.
- One eye-catching configuration out of many is multiple-comparison noise. Demand consistency across sibling configurations.
- A backtest with fees, slippage or position sizing chosen after seeing results is not evidence.
