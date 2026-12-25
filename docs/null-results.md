# Market models that didn't beat the market, and how I proved it

> **Prove it before you trust it.** Each of four trading ideas looked like it had an edge: a foundation model, an intraday strategy, a memecoin trader and a research loop.
> I put all four through the same tests: walk-forward data, a no-skill null, a free baseline rule, costs, and honest error bars.
> None survived. This note covers how each one failed and what would have fooled me otherwise.

Each number is followed by its source file in brackets. "(log)" marks a figure quoted from a research log rather than a raw output file.

**The tests.** Every forecast uses only data from before its timestamp. The signal has to beat a shuffled or time-shifted copy of itself, not just zero. It also has to beat one-line rules such as reversal, momentum or always-long. Fees and slippage are included. Confidence intervals come from date-block bootstraps, because overlapping returns make t-stats look too sure.

---

## 1. Kronos, an open-source candlestick foundation model

**Claim.** Kronos predicts the direction of the next 1 to 10 bars well enough to trade US equities.

**Method.** I scored 3,767 walk-forward out-of-sample forecasts across 8 configurations: two model sizes, three lookbacks, daily and hourly bars, five US tickers plus BTC. [row counts of the 8 `kronos-eval/results_*.csv` files] The score was within-ticker AUC with date-block 95% intervals, compared against a circular-shift null and momentum and reversal rules.

**Result.**
- AUC ranged from **0.453 to 0.555**, and **no configuration's interval excluded 0.5**. [`kronos-eval/analyze_report_blocks.txt`]
- In the 5-day run, always-long was right **56.6%** of the time and Kronos was right **47.7%**. [`kronos-eval/baselines_report_blocks.txt`]
- The probabilities were badly miscalibrated. The mean p(up) was **0.259** while stocks rose 56.6% of the time, and the mean forecast was **−445 bps** against a realized **+18 bps**. All 8 configurations were biased bearish. [recomputed from `kronos-eval/results_*.csv`]
- Fine-tuning left directional skill unchanged: paired ΔAUC −0.013 [−0.072, +0.038]. [`kronos-eval/README.md`, finetune addendum]

**What would have fooled me.** The authors' own recipe scored **AUC 0.552 with a t = +2.32 spread**. [`analyze_report_blocks.txt`] Its date-block interval, [0.483, 0.625], still includes 0.5. The signal is also short-term reversal in disguise: Kronos scored 0.576 and reversal alone scored 0.575, with correlation 0.468. Once reversal is controlled for, z = +1.15. [`kronos-eval/incremental_report_blocks.txt`] My first bootstrap had its own flaw. On pure noise it rejected 0.5 in **12%** of runs when it should have been 5%. Date blocks brought that to **5.7%**. [`kronos-eval/README.md`, uncertainty correction] This battery became **model-wringer**.

## 2. A VWAP/EMA intraday strategy on SPY

**Claim.** A VWAP-trend entry with an ATR stop and a VIX filter makes money on SPY 30-minute bars.

**Method.** The test covered 499 sessions and 6,457 bars, with entries at the next bar's open and costs of 0 to 2 bps per side. It added a 200-shift session null, one-at-a-time parameter changes, a concentration check, and model-wringer on every eligible bar. [`vwap_project/edge_report.txt`, all figures here]

**Result.**
- At 1 bps per side: **22 trades, +393 bps, profit factor 2.42**, t = +1.45. The per-session interval is [−0.19, +2.02].
- **Three trades carry it.** Remove the best trade and the total is +199 bps. Remove the best two and it is +85. Remove the best three and it is **+8**. Longs averaged +1.1 bps, so the shorts did all the work.
- Moving the signals to other sessions gave **p = 0.050**, and that is before accounting for the parameters I tried.
- model-wringer over 4,462 bars: AUC **0.500**, which loses to a free momentum rule (ΔAUC −0.039 [−0.068, −0.003]). **Verdict: FAIL.**

**What would have fooled me.** A profit factor of 2.42 looks strong, and every single-parameter change stayed positive. With n = 22, though, the neighbouring settings mostly trade the same few days, so they are not independent confirmation. *(That last point is my inference, not a reported figure.)*

## 3. fomo-tracker, a Solana memecoin paper trader

**Claim.** Buying freshly graduated memecoins on momentum and riding a trailing stop is profitable after slippage.

**Method.** It traded on paper only, with small fixed-size stakes. Slippage was scaled to each pool, and exit proceeds were capped at half the pool's liquidity. I set kill clocks in advance at 100 and 300 closed trades, split the trades by time, reported means with the single best trade removed ("body"), and used Wilson bounds on rare events.

**Result.**
- Trial 1: the simulated book ended **−10.1%** after **124 trades**, with a **10% win rate**. [`fomo-tracker/research/trial1-final.json`]
- Main lane, n = **311**: mean **−3.1% per stake** [−10.0, +6.5], body **−6.5%** [−10.9, −0.6], win rate 22%. [`fomo-tracker/research/q136_out_2026-10-17.txt`; recomputed from `q136_eps.json`]
- This is a tail bet, and it is losing. **0.96%** of trades returned 3× or more, and breakeven needs **1.41%**. At that rate it would take about **2,700** trades to rule out breakeven. [same file]

**What would have fooled me.**
- **A phantom +555% on the whole book.** A bad price print in a thin pool booked a fake 11,000× exit. Capping marks and proceeds fixed it. [`fomo-tracker/research/COUNCIL-BRIEF.md`, item 4]
- **A positive later half made of one trade.** At 100 trades, the later half showed **+5.3%**. A single verified 15× trade produced all of it, and without that trade the half was **−9.2%** [−13.6, −4.3]. [`fomo-tracker/research/BACKLOG.md` Q134 (log)]
- **Data bugs that faked results in both directions.** Missing liquidity fields were recorded as −100% "rugs". Zero proceeds were written as null. [`BACKLOG.md` Q38/Q57 (log)]

## 4. EDGELAB, the research loop behind fomo-tracker

**Claim.** A disciplined question queue can find a repeatable edge in memecoin microstructure.

**Method.** The backlog held **148** numbered questions. [distinct `Q` IDs in `fomo-tracker/research/BACKLOG.md`] The rules were: report only the test half; fewer than 40 test observations counts as "insufficient"; record negative results; ship only what beats the current setup out of sample. Larger ideas were pre-registered with a kill rule. [`fomo-tracker/research/trials.json`]

**Result.** The liquidity-provider idea was killed at its pre-registered test. Across 42 stakes fees covered only **2.4%** of impermanent loss, for a net of **−11.8%** of capital staked. [`BACKLOG.md` ROLE-2 kill (log); stake size from `trials.json`, lpsim_registration] No entry or exit rule cleared the out-of-sample bar, so I paused the loop.

**What would have fooled me.** The liquidity-provider idea began with a **+300% median** backtest, drawn from a single pool that had survived. [`trials.json`, lpsim_registration] A feature study found **15 of 15** correlations significant after Benjamini–Hochberg correction (n = 7,023). [`trials.json`, ic_study_v1] A correlation across a population is not an entry rule, so each finding became a trial with a kill rule instead.

---

## Lessons for evaluating trading signals

1. **Beat a free rule, not zero.** Kronos's best run was reversal in disguise.
2. **Overlapping returns make error bars falsely narrow.** Check your bootstrap on pure noise first: mine gave 12% false positives, and block bootstraps cut that to 5.7%.
3. **Remove the best trade.** If one to three trades carry the result, it is a lottery ticket.
4. **Distrust your best number first.** The +555% book gain and the +300% backtest were both artifacts.
5. **Register the kill rule before you see the data.** That turns "no edge" into a conclusion rather than an opinion.

*Research and paper trading only; no real capital was traded on any of these signals. Bracketed paths are relative to private research repos (kronos-eval, vwap_project, fomo-tracker), and the files are available on request.*
