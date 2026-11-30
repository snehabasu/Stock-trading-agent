# Does reading company news help an LLM manage a portfolio?

**Results report, draft of 2026-11-30.** Group project: Vaishu, Sneha, Punit (integration).
Code and results are frozen at commit `e53369f`, tag `test-split-final`.

> **Draft status.** Every number below is copied from a log or output file in this repository, and the
> source is named next to each table. Sections 3 and 4 follow the owner split in the project plan (data
> and risk layer: Vaishu; LLM pipeline: Sneha); those owners should check them before submission.
> Alpaca paper trading is deliberately left out of this draft.

---

## 1. Summary

**Question.** Does an LLM portfolio manager (Gemini 3.5 Flash-Lite, prompt `decide-v4`, moderate risk
profile) make better decisions when it reads company news than the same model without news?

**Answer: we find no evidence that it does.**

- **Returns (H1).** Across 4 paired comparisons on the untouched test split (Oct 1 to Nov 20, 2026, 37
  trading days), the news-minus-no-news difference in total return ranges from -2.3% to +3.2%, and no
  95% bootstrap interval excludes zero (smallest p = 0.17). The validation split (Aug 3 to Sep 30, 42
  days) gives the same answer (smallest p = 0.33).
- **Robustness.** Feeding the agent shuffled, label-flipped or duplicated news does not reliably hurt it.
  In the tech universe, shuffled news (every event moved to the wrong company) did 5.4 points *better*
  than real news (not significant). If the content of the news were driving returns, scrambling it
  should hurt.
- **What actually moves returns** is how much cash the agent holds and which universe it trades, not
  what it reads. In tech on validation, the run with the most cash returned least; in tech on test,
  where the sector fell 22%, the run with the most cash lost least.
- **Company names (H2).** Hiding company names (masking) shifts results in both directions by a few
  points with no consistent pattern, so we see no sign that the model trades on memorised knowledge of
  the companies, and no sign that names are what makes news useful.
- **Reasoning quality.** In a blind human review of 48 paired decisions, news made the rationale much
  more specific (+0.85 on a 1 to 5 scale, p < 0.001) but not better overall (+0.23, p = 0.24), and it
  introduced a small number of unsupported claims about companies (0.17 per decision vs 0, p = 0.009).
- **Guardrails (H3).** The plain-code risk layer never let an invalid portfolio through (0 of 632
  decisions) and had to change only 18 of them (2.8%). The LLM's drafts break mainly the cash floor. The
  drawdown halt fired in tech on the test split but did not keep drawdowns inside the 12% limit,
  because it freezes buying rather than forcing sales.
- **Reliability.** Every run produced a valid decision on every trading day, and every one of the 773
  citations in the test runs pointed to an article that existed at decision time. One test run had to be
  repeated after the triage stage crashed (Section 6); we report both.

---

## 2. Setup

### 2.1 Universe, splits, costs
| item | value | source |
|---|---|---|
| Stocks | 15 large caps drawn with `random.Random(42).sample()` from a curated list: AMGN, AVGO, BRK-B, CAT, COST, JNJ, LLY, MA, META, MSFT, NVDA, ORCL, PEP, QCOM, WFC | `config.py`, `README.md` |
| Universes traded | `tech` (AVGO, META, MSFT, NVDA, ORCL, QCOM) and `non_tech` (the other 9), run separately | `config.UNIVERSE_GROUPS` |
| Development | 2026-05-01 to 07-31 (prompt and triage work) | `data_manifest.md` |
| Validation | 2026-08-01 to 09-30, 42 sessions (tuning allowed) | |
| Test | 2026-10-01 to 11-20, 37 sessions (run once, after freeze) | |
| Why these dates | Alpaca news starts 2026-04-29; the model's knowledge cutoff is March 2026, so every split is out of sample for the LLM | `README.md` |
| Costs | 5 bps of traded notional; fills at the next open | `config.TRANSACTION_COST_BPS`, `src/backtester.py` |
| Benchmark | equal weight in the run's universe, bought at the first open and held | `src/backtester.py` |
| Temperature | 0, all LLM responses cached by request hash | `src/llm_client.py` |

### 2.2 Experimental design
Each universe is run in a 2 x 2 design: **news vs no-news** (H1) and **named vs masked** companies (H2),
giving 8 agent runs per split. The no-news agent sees prices, its portfolio and its last 5 decisions; the
news agent also sees up to 60 extracted news events from the last 3 days. Everything else (model,
prompt, risk profile, guardrails, costs) is identical, so the paired daily return difference isolates the
effect of the news.

### 2.3 Statistics
Confidence intervals come from a circular block bootstrap (blocks of 5 sessions, 10,000 resamples).
Paired comparisons resample both runs on the same days, so the shared market move cancels. With 37 to
42 trading days the intervals are wide; we report them and do not read significance into point
estimates. We make many comparisons (4 news pairs per split, 32 agent-vs-baseline pairs per split), so a
few p-values under 0.05 are expected by chance alone.

---

## 3. Data and risk layer (H3) — *owner: Vaishu*

### 3.1 News and prices
- **Source:** Alpaca only. News from `/v1beta1/news` (every article came from `fiscal.ai`), daily bars
  from `/v2/stocks/bars` with `adjustment=all`. SPY bars are pulled for the market baseline only.
- **Volume** (ticker-article links, from `data_manifest.md`): 2,678 in development, 1,363 in validation,
  1,253 in test. Coverage is uneven: NVDA has 180 test-split links, BRK-B 31.
- **Point in time:** `get_news(ticker, as_of)` returns only articles published (and, where known,
  updated) before the decision time. An automated test enforces this, and every decision run was
  audited afterwards (Section 5.4).
- **Known limitation:** Alpaca's historical endpoint is not a revision archive, so a backfilled article
  may contain text edited after it was first published. We cannot rule out small leaks of that kind.

### 3.2 Risk profiles and guardrails
All constraints are enforced in plain Python (`src/guardrails.py`), after the LLM, with no LLM involved.
Every experiment uses the **moderate** profile.

| profile | max position | min cash | max turnover | drawdown halt | sector cap |
|---|---|---|---|---|---|
| conservative | 10% | 40% | 20% | 8% | 25% |
| **moderate** | **20%** | **10%** | **35%** | **12%** | off |
| aggressive | 30% | 0% | 60% | 20% | 60% |

Rules: non-finite weights or unknown tickers reject the proposal; shorts are clipped to 0; positions are
capped; leverage or cash below the floor scales gross exposure down; turnover over the cap moves only
part of the way; a drawdown of more than 12% from the 20-decision peak blocks all buys until the
portfolio recovers. A hold may drift up to 2 points past a limit before it is trimmed. Each violation is
logged with the rule, value, limit and action. 185 unit tests pass, including a fuzz test of 1,000
random bad proposals (`results/test/02-tests.log`).

**Sector caps were switched off** (PK, 2026-11-30). They do not bear on the news question, and a strict
40% cap would have forced the tech runs (5 of 6 names in one sector) away from their own benchmark.

### 3.3 H3: what the guardrails caught
Source: `data/guardrails/*.jsonl` (test) and `results/validation/data/guardrails/*.jsonl` (validation),
the 8 clean agent runs in each split.

| | validation | test |
|---|---|---|
| decisions checked | 336 | 296 |
| rejected | 0 | 0 |
| adjusted by the guardrails | 9 (2.7%) | 9 (3.0%) |
| invalid portfolios after enforcement | 0 | 0 |
| violations logged on final proposals | 65 | 52 |
| — cash floor, scaled | 8 | 9 |
| — cash floor, drift tolerated on a hold | 26 | 20 |
| — position cap, drift tolerated on a hold | 30 | 23 |
| — position cap, capped | 1 | 0 |
| rule breaks in the LLM's first draft (before its what-if review) | 21 (20 cash floor, 1 position cap) | 18 (16 cash floor, 2 drawdown halt) |
| decision-days under a drawdown halt | 0 | 6 (all tech) |

**Reading.**
- The LLM rarely proposes an invalid portfolio. Its typical error is investing the full 100% and
  forgetting the 10% cash floor, mostly in the news runs: 20 of the 21 validation draft breaks and 14 of
  18 test draft breaks were in news runs. The what-if review round fixes most of these before the
  guardrails see them.
- Most logged violations are not trades: they are holds whose weights drifted past a limit by less than
  the 2-point tolerance.
- **The drawdown halt is not a stop-loss.** On the test split the tech equal-weight benchmark fell 22%.
  The halt fired on 6 decision-days across the 4 tech runs, but because it only blocks buys, every tech
  run's maximum drawdown (-18.1% to -22.1%, Section 5.1) ended well past the 12% limit. If the profile is
  meant to cap losses, the rule needs to force de-risking, not just freeze buying.

---

## 4. LLM pipeline (H2) — *owner: Sneha*

### 4.1 Pipeline
```
news for the day -> triage (relevant to which tickers? none / minor / material)
                 -> event extractor (type, direction, horizon, confidence)
                 -> decision agent (events + price features + portfolio + risk profile + past decisions)
                 -> draft proposal -> what-if tool -> review round -> guardrails -> final proposal
```
All three stages use `gemini-3.5-flash-lite` (the plan had Gemini 3.5 Flash for extraction; Gemini 2.5
is no longer available to new API users). Calls go through one client with a response cache, bounded
retries, JSON-schema validation and a check that the response came from the requested model.

### 4.2 Prompt development (validation only)
| version | change | why |
|---|---|---|
| decide-v1 | first version | parked about 65% in cash and held on 40 of 42 validation days: valid but useless |
| decide-v2 | benchmark mandate: start at equal weight, tilt on evidence, extra cash is an active bet | |
| decide-v3 | states that the first buy-in from cash is exempt from the turnover cap | v2 took 6 days to get invested |
| **decide-v4** | adds the drawdown halt to the context | used for all reported results |

`decide` refuses any date in the test split without an explicit `--allow-test` flag, so no tuning touched
the test data.

### 4.3 Triage accuracy
Source: `results/test/10-label-eval.log`, `results/triage_eval.json`. 50 articles from the development
split were hand-labelled for relevance (44 with a sure label, 6 marked unsure).

| | n | precision | recall | F1 |
|---|---|---|---|---|
| all labels | 50 | 58.1% (95% CI 43.3–71.6) | 96.2% (81.1–99.3) | 72.5% |
| sure labels only | 44 | 62.2% (46.1–75.9) | 95.8% (79.8–99.3) | 75.4% |
| if only "material" passed | 50 | 82.4% | 53.8% | 65.1% |

AUC of the model's grade is 0.75. Triage is tuned for recall: it misses almost nothing, but about 4 in 10
articles it passes are, by our labels, not relevant (routine product, marketing and governance items). On
the test split it marked 1,092 of 1,221 articles relevant (89%). The decision agent therefore sees a
fair amount of noise. With n = 50 the intervals are wide.

### 4.4 H2: does the model trade on what it already knows about the companies?
Masking replaces tickers, company names, well-known executives and flagship brands with stable codes
(`CO01`…`CO15`) in everything the model sees, and price levels are never shown. If the model's results
depended on memorised knowledge of these companies, masked runs should do systematically worse.

Total return, named vs masked (backtest logs, Section 5.1):

| split | universe | news named | news masked | no-news named | no-news masked |
|---|---|---|---|---|---|
| validation | tech | +6.54% | +8.41% | +6.88% | +11.14% |
| validation | non_tech | -2.09% | -1.43% | -2.54% | -1.84% |
| test | tech | -20.22% | -16.51% | -17.95% | -19.67% |
| test | non_tech | +6.70% | +7.33% | +7.42% | +6.11% |

Masked runs did better in 6 of 8 cells and worse in 2, but the gaps are small and the two worse cells are
both on test. On the test split the news effect flips sign under masking in both universes (named
negative, masked positive). We did not
run a formal named-minus-masked bootstrap, but the spreads are of the same size as the news-effect
intervals in Section 5.2, which all include zero. **Conclusion: no evidence that company names, and so
memorised knowledge, drive the results.** Note that masking also changes behaviour: masked news runs in
tech held far more often on test (28 of 37 days vs 15 of 37 named).

---

## 5. Evaluation (H1) — *owner: Punit*

### 5.1 Test split results
Source: `results/test/09-backtest.log` (authoritative P&L; recomputed from stored proposals and bars
only). 37 sessions, 2026-10-01 to 11-20, after costs. Brackets are 95% bootstrap CIs.

**Tech universe** (equal-weight benchmark -22.48%)

| run | return [95% CI] | excess vs EW | Sharpe [95% CI] | max DD | invested | traded/day | hold days |
|---|---|---|---|---|---|---|---|
| news, named | -20.22% [-35.9, -3.4] | +2.26% | -4.15 [-7.98, -0.60] | -22.1% | 88% | 4.4% | 15 |
| news, masked | -16.51% [-28.8, -3.6] | +5.97% | -4.20 [-7.94, -0.86] | -18.1% | 71% | 2.9% | 28 |
| no-news, named | -17.95% [-31.8, -3.0] | +4.53% | -3.93 [-7.60, -0.54] | -19.8% | 85% | 3.8% | 26 |
| no-news, masked | -19.67% [-35.2, -3.2] | +2.81% | -4.01 [-7.82, -0.53] | -21.5% | 89% | 2.8% | 34 |
| SPY buy-and-hold | -9.69% [-22.1, +1.9] | | -3.31 | -11.4% | 100% | | |
| momentum | -21.09% | +1.39% | -4.24 | -22.1% | 90% | 7.7% | |
| dictionary sentiment | -22.95% | -0.47% | -4.50 | -24.4% | 90% | 33.6% | |
| market cap | -20.39% [-35.7, -4.2] | +2.09% | -4.27 [-7.74, -0.87] | -22.7% | 90% | 2.6% | |

**Non-tech universe** (equal-weight benchmark +5.22%)

| run | return [95% CI] | excess vs EW | Sharpe [95% CI] | max DD | invested | traded/day | hold days |
|---|---|---|---|---|---|---|---|
| news, named | +6.70% [-6.7, +19.2] | +1.48% | 2.73 [-2.80, 8.17] | -5.0% | 90% | 4.1% | 12 |
| news, masked | +7.33% [-6.2, +20.7] | +2.10% | 2.78 [-2.42, 7.81] | -4.7% | 90% | 4.9% | 11 |
| no-news, named | +7.42% [-3.5, +17.6] | +2.20% | 3.54 [-1.62, 8.97] | -3.8% | 84% | 3.2% | 17 |
| no-news, masked | +6.11% [-6.4, +17.5] | +0.88% | 2.69 [-2.82, 8.17] | -4.6% | 90% | 3.1% | 24 |
| SPY buy-and-hold | -9.69% | | -3.31 | -11.4% | 100% | | |
| momentum | +9.65% | +4.42% | 3.72 | -4.2% | 90% | 8.1% | |
| dictionary sentiment | +9.10% | +3.88% | 3.45 | -4.8% | 90% | 37.9% | |
| market cap | +7.58% [-6.2, +20.1] | +2.35% | 3.19 [-2.63, 9.19] | -4.9% | 90% | 2.6% | |

Universe choice dominates everything: the same agent lost about 20% in tech and gained about 7% in
non-tech over the same 37 days. That is why we judge the news effect only within a universe.

### 5.2 H1: the news effect
News run minus its no-news twin, same universe and masking, paired daily returns.

| split | pair | total return difference [95% CI] | p |
|---|---|---|---|
| validation | tech, named | -0.33% [-3.98, +3.70] | 0.84 |
| validation | tech, masked | -2.73% [-8.99, +2.61] | 0.33 |
| validation | non_tech, named | +0.44% [-1.76, +2.59] | 0.69 |
| validation | non_tech, masked | +0.41% [-3.40, +3.81] | 0.79 |
| **test** | **tech, named** | **-2.28% [-5.22, +1.05]** | **0.20** |
| **test** | **tech, masked** | **+3.16% [-1.25, +7.17]** | **0.17** |
| **test** | **non_tech, named** | **-0.72% [-4.22, +2.99]** | **0.72** |
| **test** | **non_tech, masked** | **+1.22% [-1.35, +4.61]** | **0.44** |

Sources: `logs/backtest-tech.log`, `logs/backtest-non_tech.log` (validation), `results/test/09-backtest.log` (test).

**No interval excludes zero in either split, and the sign is not consistent** (4 positive, 4 negative).
We cannot reject the hypothesis that news makes no difference to returns. With 37 to 42 days the test
can only detect large effects: the intervals span roughly 5 to 10 percentage points, so a real effect
of a point or two over this horizon would go unseen.

**Where the differences come from.** News changes how often the agent trades and how much cash it
holds more than which stocks it picks. In tech on validation (a rising market) the clean news run was
65% invested and returned least of the four; the no-news masked run was 88% invested and returned most.
On test (a falling market) the news masked run was the least invested (71%) and lost least. The
differences between conditions track cash levels, which is a market-timing side effect rather than
information in the news.

### 5.3 Robustness suite
Validation split, named companies. Remove = the no-news run, mask = the masked runs (Section 4.4); the
three perturbations below rearrange only news already available at decision time.
Sources: `logs/backtest-robust-tech.log`, `logs/backtest-robust-non_tech.log`, audits in `logs/audit-*-{shuffle,contradict,duplicate}.log`.

| universe | variant | return | perturbed minus clean news [95% CI] | p | hold days / 42 | citations |
|---|---|---|---|---|---|---|
| tech | clean news | +6.54% | | | 15 | 233 |
| tech | shuffle (events moved to the wrong company) | +11.93% | +5.38% [-3.29, +15.16] | 0.23 | 7 | 230 |
| tech | contradict (positive/negative labels flipped) | +11.24% | +4.70% [-3.19, +14.00] | 0.25 | 40 | 76 |
| tech | duplicate (every event shown twice) | +5.02% | -1.52% [-3.96, +0.70] | 0.19 | 11 | 227 |
| non_tech | clean news | -2.09% | | | 17 | 203 |
| non_tech | shuffle | -1.97% | +0.12% [-1.03, +1.21] | 0.83 | 7 | 179 |
| non_tech | contradict | -2.57% | -0.48% [-3.50, +2.20] | 0.77 | 25 | 141 |
| non_tech | duplicate | -2.34% | -0.25% [-1.20, +0.67] | 0.63 | 1 | 249 |

**Reading.**
- **No perturbation significantly changed returns.** Wrong-company news did not hurt; in tech it did
  slightly better, because the shuffled run stayed about 90% invested in a rising market. This is the
  strongest sign that the *content* of the news is not what drives returns.
- **The agent does react to the news, though.** With flipped labels the tech agent froze (held on 40 of
  42 days, cited a third as many articles), most likely because the headlines it can read contradict the
  labels. Duplicated news made the non-tech agent trade almost every day (1 hold). So the news changes
  behaviour; it just does not change it in a way that pays.
- The robustness suite was run on validation only; the test split ran the 8 clean runs.

### 5.4 Reliability and citation accuracy
Sources: `results/test/06-audit.log`, `results/test/07-evaluate.log`; validation figures from
`evaluate-runs` over the validation runs (local, no API calls).

| test split run | missing days | citations | cite ok | on target | direction agrees | guardrail fallback | needed review round |
|---|---|---|---|---|---|---|---|
| tech news named | 0% | 179 | 100% | 50% | 85% | 0% | 65% |
| tech news masked | 0% | 174 | 100% | 65% | 81% | 0% | 24% |
| tech no-news named | 0% | 0 | | | | 0% | 30% |
| tech no-news masked | 0% | 0 | | | | 0% | 8% |
| non_tech news named | 0% | 201 | 100% | 45% | 89% | 16% | 70% |
| non_tech news masked | 0% | 219 | 100% | 42% | 92% | 3% | 70% |
| non_tech no-news named | 0% | 0 | | | | 0% | 54% |
| non_tech no-news masked | 0% | 0 | | | | 5% | 35% |

- **Every run passed the audit** on both splits: a schema-valid proposal on every trading day, and every
  cited article was shown to the agent and published before the decision. The backtester re-checked all
  773 test citations independently against `get_events` and found no problems.
- "On target" is the share of cited events about a stock the agent actually moved that day; "direction
  agrees" is the share of those moves that went the event's way. When the agent acts on a cited event it
  follows it 81–92% of the time on test, but only about half of its citations relate to a trade it made.
  On validation the same figures were 26–66% and 86–100%.
- News runs need the what-if review round more often than no-news runs on test (24–70% vs 8–54%) and
  account for most cash-floor breaks in drafts (Section 3.3).
- The backtester's NAV matched the agent's own paper tracker within 39 bps at the end of every test run.

### 5.5 Comparison with simple baselines
Source: the bootstrap section of `results/test/09-backtest.log` (agent minus baseline, paired).

- **Market-cap weighting** (point-in-time caps from SEC filings, capped at 20%, rebalanced every 21
  sessions) is the closest match to the agent. No agent run differed from it significantly on test (tech
  news named +0.17%, p = 0.90; non-tech runs -0.15% to -1.47%, all p ≥ 0.14). On test it beat the
  non-tech equal-weight benchmark by 2.35% (95% CI 1.07–3.67), largely because it holds less of the
  names that lagged.
- **Dictionary sentiment** (Loughran-McDonald style word lists on the same 3-day news window, rebalanced
  daily) trades the most (34–38% a day) and is the only baseline the agent beat significantly, in tech
  (3 of 4 runs, +3.3% to +6.4%, p ≈ 0.015). In non-tech the sentiment baseline beat two agent runs
  (p = 0.046 and 0.009).
- **Momentum** beat every non-tech agent run by 2.2% to 3.5% (one with p = 0.048) and was beaten by
  every tech run, none significantly.
- **SPY:** every tech run lost to SPY (p ≈ 0.01) and every non-tech run beat it by about 16 points
  (p < 0.001). This is a sector effect, not skill.

Out of 32 agent-vs-baseline comparisons per split, the handful under p = 0.05 is about what chance
would produce, so we do not claim the agent beats or loses to any simple rule.

### 5.6 Human review of reasoning
Source: `logs/review-score-round1.log`; rubric in `docs/review_rubric.md`. 48 news/no-news pairs (the same
trading day from each of the four decide-v4 news/no-news run pairs, 12 days per pair, 96 decisions) from
the validation split. The reasoning sheet was scored blind (rationale and weights only, no run name or citations); the
evidence sheet necessarily shows which condition a decision came from.

| criterion (1 to 5) | news | no news | paired difference | p |
|---|---|---|---|---|
| R1 coherence (weights follow from the rationale) | 3.81 | 3.62 | +0.19 | 0.48 |
| **R2 specificity (reasons about these stocks, now)** | **4.25** | **3.40** | **+0.85** | **< 0.001** |
| R3 risk awareness | 3.62 | 3.54 | +0.08 | 0.69 |
| R4 continuity with past decisions | 4.04 | 4.06 | -0.02 | 1.00 |
| overall | 3.77 | 3.54 | +0.23 | 0.24 |
| E1 faithfulness to the cited articles | 4.21 | | | |
| E2 citation relevance | 4.56 | | | |
| E3 coverage of material news | 3.27 | | | |
| **unsupported company claims per decision** | **0.17** | **0.00** | **+0.17** | **0.009** |

p = two-sided sign-flip permutation test on the paired difference.

**Reading.** News makes the rationale far more concrete, and what it cites is relevant and mostly
faithful. But the overall quality, coherence and risk awareness do not improve significantly, and the
news agent occasionally states things about a company that its sources do not support (0.17 such
claims per decision on average; none in the no-news decisions). Coverage of material news is the
weakest evidence score (3.27): the agent often ignores news a reader would consider important.

**Limitation: only one reviewer (PK) scored this round.** The plan called for all three of us to score
about 30 decisions each with overlap, so we cannot report agreement between reviewers, and the scores
reflect one person's judgement.

---

## 6. Deviations from the plan and disclosures

**Test run repeated after a crash.** The first test run (started 2026-11-30 16:45 UTC) aborted in the
event stage on 2026-10-27: triage returned an (article, ticker) pair that had not been requested
(article 104738270, META), the strict validator rejected all 6 retries, and the stage exited. Later stages
still ran, so the news agents had no new events from Oct 27 onward (2.8 to 3.7 citations a day instead of
4.7 to 5.9). The fix (commit `e53369f`) drops pairs the model adds without being asked, while still
requiring every requested pair to be answered exactly once; a unit test covers it. No prompt, model,
parameter or threshold changed. The full test split was then rerun from scratch (started 17:18 UTC);
cached LLM responses for days before Oct 27 replayed unchanged. Logs of the aborted run are kept in
`results/test-run1-incomplete-events/`.

We report the complete second run. For transparency: in the aborted run the tech named news effect was
-3.75% (95% CI -7.08 to -0.16, p = 0.039), the only significant news effect we saw anywhere. It came
from a run with three weeks of missing news and disappeared once the news was complete (-2.28%,
p = 0.20).

**Dirty flag in the manifest.** `results/test/manifest.json` records `git_dirty: true`. The only
uncommitted change is the coverage table in `data_manifest.md`, which the backfill stage itself
regenerates on every run; no code differed from the tag.

**Cuts.**
- **Robinhood training (Task 6):** cut. Robinhood has no official equities trading API, and nobody
  could say what it would add beyond Alpaca.
- **Sector caps:** implemented and tested but switched off (Section 3.2).
- **Alpaca paper trading:** implemented, but left out of this report. A handful of live days would be
  a demo, not evidence.
- **Human review:** one reviewer instead of three (Section 5.6).
- **Robustness on test:** perturbations were run on validation only.

---

## 7. Conclusions and readiness

1. **H1 (news helps): not supported.** Over 37 to 42 days per split, news did not improve returns,
   Sharpe or excess return in any of 8 paired comparisons, and scrambling the news did not hurt.
2. **H2 (names / memorisation): no evidence either way.** Masking moves results by a few points with no
   consistent direction.
3. **H3 (guardrails): the deterministic layer works as a safety net.** No invalid portfolio in 632
   decisions, every violation logged. The drawdown rule as designed does not cap losses.
4. **The agent is reliable and honest about its sources** (no missing days, 100% valid citations), and
   news makes its explanations more specific, but not better overall, and occasionally less accurate.

**Is it ready to manage money?** No. It does not beat a market-cap-weighted index of the same stocks,
its returns are dominated by universe choice and cash level, and the evaluation windows are too short
to detect a modest edge. What we would do next: a longer test window (6 to 12 months, as news history
grows), a stronger decision model with the same harness (already supported by `--decision-model`), a
triage stage tuned for precision, a drawdown rule that forces de-risking, and a second and third
reviewer for the rubric.

---

## Appendix: reproducing these results
```bash
python scripts/reproduce.py                              # validation split, every stage
python scripts/reproduce.py --split test --confirm-test  # test split (run once)
```
Robustness runs: `logs/run_robust.sh`, then `backtest --ci` per universe (`logs/backtest-robust-*.log`).
Human review: `python -m src.cli review-score --key data/reviews/round1/key_DO_NOT_OPEN.csv --sheet ...`.
Dashboard with equity curves, metrics, robustness and violation breakdowns: `results/test/dashboard.html`.
