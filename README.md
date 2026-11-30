# Alpaca News Collection System

Python + SQLite ingestion for Alpaca news and daily adjusted price bars.

## Reproducible 15-stock sample
`AMGN, AVGO, BRK-B, CAT, COST, JNJ, LLY, MA, META, MSFT, NVDA, ORCL, PEP, QCOM, WFC`. Selected using `random.Random(42).sample()` from the curated candidate list in `config.py`. The candidate list is a documented sampling frame, not an independently verified index constituent list.

## Frozen splits (team sign-off 2026-11-23)
Development 2026-05-01–2026-07-31; validation 2026-08-01–2026-09-30; test 2026-10-01–2026-11-20.
Why: Alpaca's news API (source `fiscal.ai`) returns nothing before 2026-04-29 (checked 2026-11-23; ~5,300 articles for the 15 tickers through 2026-11-22, ~650–950/month), and `gemini-3.5-flash-lite` has a March 2026 knowledge cutoff. Every split starts after both. Freeze the same splits team-wide.

## Install and run
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# Set Alpaca keys in .env; never commit .env
python -m src.cli init-db
pytest -q
python -m src.cli backfill --start 2026-04-29 --end 2026-11-21
python -m src.cli coverage                  # add --write-manifest to put the measured table in data_manifest.md
```
For daily updates, pass a narrow start date: `python -m src.cli update --start YYYY-MM-DD`.

## Reproduce everything (one command)
From a fresh clone with a filled `.env` (Alpaca keys + `GEMINI_API_KEY`):
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt                       # pins google-genai below 3
python scripts/reproduce.py                           # validation split, every stage
```
Stages, in order: `init-db`, `tests` (pytest), `backfill` (news from 2026-04-29 and bars for the 15 tickers plus SPY, then `coverage --write-manifest` and `fetch-caps --if-missing`), `events` (`run-range` over the decision window plus the 3-day event lookback), `decide` (the 8 decide-v4 runs: tech/non_tech x news/no-news x named/masked), `audit` (`audit-decisions` for each), `evaluate` (`evaluate-runs` on all 8), `baselines` (SPY, momentum, sentiment, market cap per universe), `backtest` (`--reconcile --ci`, one table per universe with its 4 agent runs and the baselines), `label-eval`, and an optional last stage `dashboard` (one HTML page, no API calls; `--no-dashboard` skips it, `--only dashboard` rebuilds it). See [Results dashboard](#results-dashboard).

- `--dry-run` prints every command without running anything.
- `--from <stage>` resumes; `--only <stage>` (repeatable) runs single stages; `--skip-tests`; `--keep-going` continues past a failing audit or backtest check.
- All LLM calls go through the response cache, so a rerun or resume after a quota stop makes no repeat calls.
- Output: `results/<split>/NN-<stage>.log` per stage and `results/<split>/manifest.json` (git commit, dirty flag, package versions, models, prompt version, run names). Proposals land in `data/decisions/`, NAVs in `data/backtests/`.
- **Test split** (2026-10-01..2026-11-20) never runs by default. It is on hold until the team signs off and should run once: `python scripts/reproduce.py --split test --confirm-test` (passes `--allow-test` to `decide`).
- **Robustness variants** (shuffle/contradict/duplicate news) plug in through `ROBUSTNESS_VARIANTS` at the top of `scripts/reproduce.py`; once registered, a `robustness` stage runs decide + audit for each news run with the variant flags and backtests it against its unperturbed twin.
- **Frozen tag:** results are reported against a tagged commit. After the final run, tag the commit recorded in the manifest (for example `git tag -a repro-v1 <commit> && git push origin repro-v1`); the script itself never creates tags.

## Sneha's interface
```python
from datetime import datetime, timezone
from src.database import Database
from src.point_in_time import get_news

db = Database("data/market_data.sqlite")
items = get_news(db, "AAPL", datetime(2025,10,15,20,0,tzinfo=timezone.utc))
```
Keep each returned `id` unchanged as `article_id` in Event JSON.

For prospective/live replay, use `require_ingested_before=True`. For historical backfills, leave it False because ingestion necessarily occurs after the original publication.

## Point-in-time limitation
The query excludes `published_at >= as_of` and known `updated_at > as_of`. Alpaca's historical endpoint is not a full historical revision archive. A backfilled article may contain text edited after its original publication. This code preserves versions it observes from collection onward, but cannot recreate revisions never captured. Automated tests prove future publication timestamps and known future updates are excluded, not exact historical text reconstruction.

## Prices and scope
Bars use `adjustment=all` (split/dividend adjusted); do not adjust again. Berkshire is `BRK-B` everywhere in the project; the collectors request `BRK.B` bars and `BRK.A`/`BRK.B` news from Alpaca and map them back. IEX is default; SIP may require subscription access. Ingestion does not classify earnings, sentiment, relevance, or event type; the LLM stages below do that.

## LLM stages: triage + event extraction (Task 2)
```
get_news_window(day) -> triage (gemini-3.5-flash-lite) -> relevant (article, ticker) pairs
                     -> event extractor (gemini-3.5-flash-lite) -> Event JSON (schemas/event.schema.json)
```
All calls go through `src/llm_client.py`: a SQLite response cache keyed by a SHA-256 hash of the full request (`LLM_CACHE_PATH`), bounded retries with backoff, JSON-schema validation plus a check that each input (article, ticker) pair is answered exactly once, and a **model guard** that rejects any response whose reported `model_version` is not the requested model.

```bash
# add GEMINI_API_KEY to .env
python -m src.cli run-day --date 2025-10-15 --out data/events/2025-10-15.json   # rerun = 0 API calls
python -m src.cli estimate-calls --triage-rpd 20 --extract-rpd 20               # uses DB volume once backfilled
python -m src.cli cache-stats
```

Event contract: `{"article_id","ticker","event_type","direction","horizon","confidence"}`.
`event_type` ∈ earnings, guidance, analyst_action, merger_acquisition, regulatory, legal, product, management, capital_return, partnership_contract, macro_sector, other. `direction` ∈ positive, negative, neutral. `horizon` ∈ short_term (≤~2 weeks), medium_term (≤~1 quarter), long_term. `confidence` = model's probability that `direction` is right.

**Backtest consumption (Punit):** use `src.event_pipeline.get_events(db, ticker, as_of)`. A UTC-day window's articles are classified in shared batches, so their events carry `available_at` = window end and are hidden until then. Articles enter the window in which they first become visible to `get_news` (later of `published_at`/`updated_at`).

**Model facts (checked 2026-11-23):** `gemini-3.5-flash-lite` is stable with no announced shutdown, free of charge on the free tier, knowledge cutoff March 2026 (the model card says some domains stop at January 2025). Gemini 2.5 returns 404 for new API users, and `gemini-2.5-flash` auto-routes to 3.5 Flash-Lite from 2026-12-01, so 2.5 is not an option. The model guard rejects any response from a model other than the one requested. 3.5 Flash-Lite rejects `thinking_budget=0`, so the default thinking setting is used. Free-tier rate limits are only shown in your AI Studio project.

Triage evaluation: see `docs/triage_labeling_guide.md`. Default prompt is `triage-v2`, which grades each pair none / minor / material; pairs graded minor or material go to extraction (`TRIAGE_RELEVANT_LEVELS`).
```bash
python -m src.cli label-eval                            # triage-v2, one greedy call per batch
python -m src.cli label-eval --triage-version triage-v1 # yes/no baseline
python -m src.cli label-eval --samples 5                # self-consistency: 5 seeded samples, median vote
```
Results on the first 27 hand labels (dev split): v1 precision 52% / recall 92%; v2 57% / 100% (AUC 0.72); v2 with 5-sample self-consistency 55% / 100% (AUC 0.71). The 5 samples agreed unanimously on 23 of 27 articles, so the errors are systematic (where the minor/material line falls) rather than sampling noise; the pipeline therefore uses one call per batch (`TRIAGE_SAMPLES = 1`).

## Decision agent (Task 3)
Each trading day D the agent decides at **D 00:00 UTC** (after the previous close; orders fill at D's open):
```
events (available_at <= as_of, last 3 days) + price features (bars < as_of) + current paper portfolio
+ risk profile + thesis memory (this run's past decisions, as_of < now)
  -> draft Proposal -> what-if tool (trades, turnover, cost, ex-ante vol, limit breaches)
  -> review round -> deterministic enforcement of hard limits -> Proposal JSON + decision_log row
```
PortfolioState (`schemas/portfolio_state.schema.json`, sample `data/sample_portfolio_state.json`): the paper portfolio just before a decision, `{"weights", "nav", "cash", ...}`; `decision_log.portfolio_before_json` holds `{weights, nav}`.

Proposal (`schemas/proposal.schema.json`):
`{"as_of", "run", "hold", "weights": {ticker: w}, "cash", "rationale", "cited_article_ids"}`. Long-only; `hold=true` keeps the drifted portfolio (allowed up to 2 points past a limit, trimmed beyond that).

```bash
python -m src.cli run-range --start 2026-07-29 --end 2026-09-29     # events needed by the validation window
python -m src.cli decide --start 2026-08-01 --end 2026-09-30        # news, named, moderate, all 15
python -m src.cli decide --start 2026-08-01 --end 2026-09-30 --no-news   # same LLM without news (baseline)
python -m src.cli decide --start 2026-08-01 --end 2026-09-30 --mask      # anonymized companies (H2)
python -m src.cli decide --start 2026-08-01 --end 2026-09-30 --universe tech      # or non_tech
python -m src.cli audit-decisions --start 2026-08-01 --end 2026-09-30   # same flags select the run
python -m src.cli evaluate-runs --start 2026-08-01 --end 2026-09-30 \
  --run tech-news-named-moderate-decide-v2 --run tech-nonews-named-moderate-decide-v2   # score runs
```
- **Runs** are named `<universe>-<news|nonews>-<named|masked>-<profile>-<prompt version>`; memory never crosses runs. Proposals are exported to `data/decisions/<run>.jsonl`.
- **No-news mode** removes `news_events` from the prompt and requires an empty citation list.
- **Masking** maps tickers, company names, well-known executives and flagship brands to stable IDs (`CO01`..`CO15`, `COxx-exec`, `COxx-brand`; seeded shuffle) in everything the model sees, including the what-if output, and maps the answer back. Price levels are never shown (returns/volatility only) so they cannot identify a company. Extend `src/masking.py: ALIASES` if review finds identifying words leaking through.
- **Universe groups** (`config.UNIVERSE_GROUPS`): `tech` = AVGO, META, MSFT, NVDA, ORCL, QCOM; `non_tech` = the other 9. META (GICS Communication Services) is grouped with tech as a heavily covered platform company.
- **Prompt versions:** `decide-v1` parked ~65% in cash and held on 40 of 42 validation days (audit PASS, but useless as a strategy). `decide-v2` adds a benchmark mandate: start from equal weight in the run's universe ((1 - min_cash)/N per stock) and tilt on evidence; cash above `min_cash` is an active bet that needs a reason. Funding a new all-cash portfolio is exempt from `max_turnover` (the limit governs rebalancing); every other limit still applies. `decide-v3` is v2 plus the fix for the known issue below: the prompt states that exemption and tells the model to deploy in one step, and the context carries `portfolio.initial_deployment` (true only while all cash). v1/v2 prompts and contexts are unchanged, so their cached runs still replay. `decide-v4` (default) is v3 plus the drawdown halt (and sector caps, when switched on; see Risk guardrails); its context adds `risk_profile.max_drawdown` and `portfolio.drawdown`/`drawdown_halt` (plus `market[].sector` and `risk_profile.sector_caps` when sector caps are on).
- **Scoring** (`src/evaluate_runs.py`): return, Sharpe, max drawdown, beta/alpha and information ratio against the run's own equal-weight buy-and-hold benchmark (bought at the first execution open with the same cost), plus the news effect = news minus no-news daily returns with a t-statistic. Judge tech vs non-tech on excess/alpha and on the news effect, not raw return (raw return mostly measures the sector). A quick read only; ~40 days is short.
- **Validation results** (2026-08-03..09-30, 42 days, gemini-3.5-flash-lite, `decide-v2`, moderate; all audits PASS; `data/decisions/`):

  | run | return | benchmark | excess | Sharpe | invested | holds |
  |---|---|---|---|---|---|---|
  | tech, news | +10.49% | +12.34% | -1.85% | 2.69 | 90% | 14% |
  | tech, no news | +10.65% | +12.34% | -1.69% | 2.79 | 88% | 67% |
  | non_tech, news | -2.62% | -1.90% | -0.72% | -1.67 | 86% | 29% |
  | non_tech, no news | -3.63% | -1.90% | -1.72% | -2.09 | 90% | 83% |

  News effect (news minus no-news): tech -0.16% (t = -0.08), non_tech +1.01% (t = +0.47); neither is significant over 42 days. Most of the negative excess is the 10% `min_cash` against a fully invested benchmark. Known issue: the v2 prompt does not tell the model the initial deployment is exempt from `max_turnover`, so non_tech-news ramped in over 6 days (both non_tech runs earned about the same over that stretch); fix in the next prompt version before the test-split run.
- **Decision-model check:** `--decision-model gemini-3.8-flash` (on `decide`, `audit-decisions`, `evaluate-runs`) swaps only the decision LLM; events still come from `EXTRACTOR_MODEL`, so the comparison isolates the decision step. A non-default model is appended to the run name (e.g. `tech-news-named-moderate-decide-v2-gemini-3.8-flash`), so it never shares memory or log rows with the Flash-Lite runs. Before using a model, confirm on its Google model card that the knowledge cutoff is before 2026-05-01 (3.8 Flash: reported March 2026, checked 2026-11-30 via third-party sources only) and check its free-tier daily quota in AI Studio.
  ```bash
  for u in tech non_tech; do
    python -m src.cli decide --start 2026-08-01 --end 2026-09-30 --universe $u --decision-model gemini-3.8-flash
    python -m src.cli audit-decisions --start 2026-08-01 --end 2026-09-30 --universe $u --decision-model gemini-3.8-flash
  done
  python -m src.cli evaluate-runs --start 2026-08-01 --end 2026-09-30 \
    --run tech-news-named-moderate-decide-v2 --run tech-news-named-moderate-decide-v2-gemini-3.8-flash \
    --run non_tech-news-named-moderate-decide-v2 --run non_tech-news-named-moderate-decide-v2-gemini-3.8-flash
  ```
- **Robustness tests on the news** (`--perturb`, `src/perturb.py`): `shuffle` moves every event to a different company (seeded derangement of the tradable tickers, new each day; headline names rewritten to match) and permutes the events' ages; `contradict` flips positive/negative directions (headlines unchanged, so it tests reliance on the extracted label); `duplicate` shows every event twice. Remove = `--no-news`, mask = `--mask`. Each mode only rearranges events already available at `as_of`, so point-in-time holds; it is seeded from `as_of`, so reruns replay from cache. The mode is appended to the run name (`...-decide-v4-shuffle`); clean run names, prompts and cached rows are unchanged. `evaluate-runs` and `backtest` pair each perturbed run with its clean news run (perturbed minus clean) as well as with no-news.
  ```bash
  for u in tech non_tech; do for p in shuffle contradict duplicate; do
    python -m src.cli decide --start 2026-08-01 --end 2026-09-30 --universe $u --perturb $p
    python -m src.cli audit-decisions --start 2026-08-01 --end 2026-09-30 --universe $u --perturb $p
  done; done
  ```
- **Citation accuracy and failure/fallback rates** (`evaluate-runs`, second table): `cite ok` = citations shown to the agent and published before decision time (100% unless something is broken); `on-tgt` = citations on trade days where the model moved a ticker the cited event was about; `dir-agr` = of those moves, the share that went the event's way (buy on positive, sell on negative, as shown to the agent); `fallback` = decisions the guardrails had to change; `review` = drafts that needed the what-if review round; `missing` = trading days with no decision. A move is a weight change of at least half a point in the model's own answer (before guardrail trims).
- **Tuning on validation only:** `decide` refuses any range overlapping the test split unless `--allow-test` is passed.
- **Audit** checks every trading day has a schema-valid Proposal within limits, and every cited article was shown to the agent and was published (and any known update made) before the decision time.
- The paper tracker in `src/market_features.py` (overnight drift, fills at the open, 5 bps cost) only feeds the agent's portfolio and memory; Punit's backtester is the authoritative P&L.

## Backtester (official P&L)
`src/backtester.py` recomputes each run's P&L from the stored Proposals (`data/decisions/<run>.jsonl`, or `decision_log` if no file) and the daily bars only. It never reads the agent's own bookkeeping (`nav_before`, `portfolio_before_json`, `target_json`, `market_features.advance`), so it is an independent check on the paper numbers.
```bash
python -m src.cli backtest --run tech-news-named-moderate-decide-v2 --run tech-nonews-named-moderate-decide-v2 \
  --run non_tech-news-named-moderate-decide-v2 --run non_tech-nonews-named-moderate-decide-v2 --reconcile
```
- **Accounting:** share-based. A Proposal stamped `as_of` executes at the open of the first session whose bar is stamped after `as_of`; each position is resized to weight x NAV at that open, and 5 bps of traded notional is paid from cash. Shares are then held and marked at each close. Cash earns nothing; bars are adjusted (`adjustment=all`), so dividends are reinvested.
- **Holds:** `--hold-mode no_trade` (default) trades nothing on `hold=true`. `--hold-mode rebalance` trades back to the stamped weights, which is the paper tracker's convention (it re-trades the overnight drift on holds); with it the backtester matches the paper NAV to within 1e-6 in the tests.
- **Benchmark:** equal weight in the run's universe, bought at the first execution open with the same cost, held.
- **Checks** (non-zero exit if any fail): Proposal schema, weights + cash = 1, tickers inside the universe, `as_of` increasing, a proposal for every session, missing bars, no citations in no-news runs, and every cited article returned by `get_events(db, ticker, as_of)` for a universe ticker (its event was available at decision time).
- **Output:** a table (return, benchmark, excess, Sharpe, vol, max drawdown, beta, alpha, IR, invested, traded per day, total cost), the news effect (news minus no-news, paired daily returns, t-statistic), `--reconcile` NAV differences against the paper tracker, and the daily NAV in `data/backtests/<run>.csv`. `--mark-through YYYY-MM-DD` keeps marking the last portfolio past its execution day. Run names with a decision-model suffix are fine; the universe is read from the first part of the name.

## Baselines and confidence intervals
`src/baselines.py` writes non-LLM strategies as ordinary Proposals (`data/decisions/<run>.jsonl`), so the backtester scores them with the same execution, cost and checks as the agent. No LLM is called.

| baseline | run name | rule |
|---|---|---|
| SPY buy-and-hold | `spy-baseline-buyhold` | 100% SPY at the first open, then hold (the market) |
| momentum | `<universe>-baseline-momentum-<profile>` | equal weight tilted by the rank of the trailing 20-session return (bars before `as_of` only), rebalanced every 5 sessions |
| dictionary sentiment | `<universe>-baseline-sentiment-<profile>` | equal weight tilted by the rank of each ticker's mean headline+summary tone (finance word lists, Loughran-McDonald style) over the same 3-day `get_news` window the agent sees, rebalanced daily |
| market cap | `<universe>-baseline-mcap-<profile>` | (1 - `min_cash`) split by market cap, capped at `max_position` (excess to the other names pro rata), rebalanced every 21 sessions and left to drift in between: a capped index fund on the universe |

**Market caps, point in time** (`src/market_caps.py`): cap = shares outstanding x split factor x last adjusted close before `as_of`. Share counts come from SEC EDGAR XBRL company facts and are used only once their filing was accepted on a day before the decision date (restatements carry their own later date). The cover-page count (`dei:EntityCommonStockSharesOutstanding`, falling back to `us-gaap:CommonStockSharesOutstanding`) is used for most names; META and MA use the weighted-average basic count (Class A + B; MA's undimensioned cover-page count stops in 2010). Berkshire's company facts have no usable count after 2015, so BRK-B reads the cover page's Class A and Class B counts from each 10-Q/10-K's inline XBRL (2024 on) and expresses them in Class B shares (A x 1500 + B). A count dated more than 400 days before `as_of` (`MCAP_MAX_SHARE_AGE_DAYS`) is treated as stale and ignored, and `fetch-caps` warns when a ticker's newest count is that old. Because the bars are split-adjusted, each share count is multiplied by the ratio of every split after its date (Alpaca corporate actions), which gives exactly the cap from unadjusted prices; dividend adjustment (under 2% over the window) is ignored. The numbers live in `data/reference/shares_outstanding.csv` and `data/reference/splits.csv`, committed so every run uses the same inputs:
```bash
# .env: SEC_USER_AGENT="Your Name your@email"  (SEC's fair-access rule for scripts)
python -m src.cli fetch-caps     # writes both CSVs and prints implied caps today as a sanity check
```

Momentum, sentiment and market cap follow the agent's mandate: start at (1 - `min_cash`)/N, weight = base x (1 + `BASELINE_TILT` x rank z) with z in [-1, 1] (no signal = equal weight), capped at `max_position`, long-only. `max_turnover` is not enforced (the table shows traded per day). SPY is bars only: it is never in the news or decision universe (`config.BENCHMARK_TICKERS`). Settings are in `config.py` under "Baselines and confidence intervals".

```bash
python -m src.cli backfill --bars-only --start 2026-04-29 --end 2026-11-21   # adds SPY bars once, no news re-pull
python -m src.cli baseline --start 2026-08-01 --end 2026-09-30 --universe tech  # writes all four (or --baseline momentum ...)
python -m src.cli backtest --ci --run tech-news-named-moderate-decide-v3 --run tech-nonews-named-moderate-decide-v3 \
  --run spy-baseline-buyhold --run tech-baseline-momentum-moderate --run tech-baseline-sentiment-moderate --run tech-baseline-mcap-moderate
```
`--ci` (`src/bootstrap.py`) adds 95% intervals from a circular moving-block bootstrap (blocks of 5 sessions, 10,000 seeded resamples; `--block`, `--samples-ci` override): per run, total return and Sharpe, and excess over the run's equal-weight benchmark; then the news effect (news minus no-news) and every agent run minus every baseline run, as paired differences in compounded total return and in mean daily return with two-sided bootstrap p-values. Paired comparisons resample both runs on the same days, so the shared market move cancels. Blocks keep the autocorrelation that holds and slow rebalancing create; i.i.d. resampling would make the intervals too narrow. With ~40 validation days expect wide intervals: report them, do not read significance into point estimates.

## Results dashboard
`python -m src.cli dashboard` builds one self-contained HTML page (no server, no extra packages, opens offline) from what the pipeline already wrote:
```bash
python -m src.cli dashboard                                   # every CSV in data/backtests -> results/dashboard.html
python -m src.cli dashboard --out results/validation/dashboard.html \
  --run tech-news-named-moderate-decide-v4 --run tech-nonews-named-moderate-decide-v4 --run spy-baseline-buyhold
open results/dashboard.html                                   # macOS
```
| section | source |
|---|---|
| News effect (news minus no-news, paired 95% CI per pair) | `data/backtests/<run>.csv` |
| Robustness (shuffle/contradict/duplicate minus clean news) | perturbed runs' CSVs (`<run>-<mode>.csv`) |
| Every run vs baselines (return, excess vs equal weight and Sharpe with CIs; agent minus each baseline in its universe and SPY) | backtest CSVs |
| NAV curves and cash levels per universe (hover for daily values) | backtest CSVs (`nav`, `bench`, `invested`) |
| Guardrail violations per rule (applied / in the draft), statuses, overridden holds, halts | `data/guardrails/<run>.jsonl` |
| Citation accuracy and fallback rates (as in `evaluate-runs`) | `decision_log` in the market DB |
| Triage precision/recall vs hand labels | `results/triage_eval.json` (written by `label-eval`), else the newest `results/*/NN-label-eval.log` |

CIs are recomputed from the CSVs with the same code and seed as `backtest --ci`, so they match the backtest log; with 10,000 resamples it takes seconds to a minute depending on the number of runs (`--samples-ci 2000` for a quicker look). `--run` (repeatable) limits the page to those runs; without it every CSV in `--backtests-dir` is shown, including older prompt versions. A section whose input is missing shows a note instead. `reproduce.py` passes the 8 agent runs, the baselines and any registered robustness variants, and writes `results/<split>/dashboard.html`.

## Human review rubric
`docs/review_rubric.md` scores the agent's reasoning by hand (1 to 5 anchors), next to the return numbers. `src/review_rubric.py` samples the same trading days from each news run and its no-news twin and writes two shuffled sheets plus a key: `reasoning.csv` (blind: rationale and weights only; coherence, specificity, risk awareness, continuity, overall) and `evidence.csv` (cited and shown articles; faithfulness, citation relevance, coverage of material news, and a count of unsupported company claims that also applies to no-news rows). Humans fill the sheets; `review-score` reports means by condition, the paired news-minus-no-news difference with a sign-flip p-value, and inter-rater agreement (weighted kappa).
```bash
python -m src.cli review-sample --out data/reviews/round1            # needs the market DB to show article headlines
python -m src.cli review-score --key data/reviews/round1/key_DO_NOT_OPEN.csv \
  --sheet data/reviews/round1/reasoning_PK.csv --sheet data/reviews/round1/evidence_PK.csv
```

## Risk guardrails (Task 4, H3 dataset)
`src/guardrails.py` checks every proposal in plain code (no LLM) after the review round and returns a **GuardrailResult** (`schemas/guardrail_result.schema.json`, sample `data/sample_guardrail_result.json`). It is stored in `decision_log.guardrail_json` and exported to `data/guardrails/<run>.jsonl`. That file is the H3 dataset.

| profile | max_position | sector_cap | min_cash | max_turnover | max_drawdown |
|---|---|---|---|---|---|
| conservative | 10% | 25% | 40% | 20% | 8% |
| moderate | 20% | 40% | 10% | 35% | 12% |
| aggressive | 30% | 60% | 0% | 60% | 20% |

| rule | breach | action |
|---|---|---|
| `non_finite`, `unknown_ticker` | NaN/inf weight, ticker outside the run's universe | **reject** the proposal (`config.REJECT_RULES`); the portfolio stays as it was |
| `short` | negative weight | clip to 0 |
| `position_cap` | weight > max_position | cap |
| `sector_cap` | GICS sector weight > its cap (off by default) | scale the sector down |
| `leverage`, `cash_floor` | weights sum > 100%, cash < min_cash | scale gross exposure to 1 - min_cash |
| `drawdown_halt` | NAV more than max_drawdown below its peak over the last 20 decisions | block every buy (sells allowed) until back inside |
| `turnover_cap` | one-way turnover > max_turnover (first buy-in from cash exempt) | move part of the way to the target |

- Each violation is logged as `{rule, subject, value, limit, action, detail}`. `draft_violations` holds the rules the LLM's first draft broke before the what-if review, so H3 can compare draft against final.
- **Sector caps are off for now** (`SECTOR_CAP_MODE = "off"`, PK 2026-11-30): they do not bear on the primary question (does news help?). With `"off"`, decide-v4 shows no sector caps or sectors to the agent. Set `"benchmark_floor"` to turn them back on: a sector's cap is the larger of the profile cap and its equal-weight benchmark share in the run's universe, so a tech run can still hold its benchmark (IT cap 75% at moderate, since 5 of the 6 tech names are IT). `config.SECTORS` holds the GICS map (META = Communication Services).
- After the adjustments, the final weights are checked against every rule again. A breach raises `GuardrailError` instead of trading. A fuzz test sends 1,000 random bad proposals through without producing an invalid portfolio.
- **Replay:** `decide-v1`..`v3` default to `guardrails="g1"` (the original `enforce()` with unchanged prompts and contexts), so cached v2/v3 runs replay with identical prompts and weights. `decide-v4` uses `g2` (every rule). `DecisionConfig(guardrails="g2")` on an older prompt gets its own run name (`...-decide-v3-g2`).

## Alpaca paper trading (Task 5, live demo)
`python -m src.cli paper-trade` runs one trading day: it refreshes news and bars for the last days and runs triage/extraction on them, reads the Alpaca **paper** account as the current portfolio, runs the decision agent (decide-v4, guardrails applied) for `as_of = today 00:00 UTC`, turns the target weights into market orders (sells first, trades under $25 skipped, exits close every share) and prints them. Nothing is sent unless you add `--submit`.

```
python -m src.cli paper-trade              # dry run: prints the decision and the orders
python -m src.cli paper-trade --submit     # sends them to the paper account
python -m src.cli paper-status             # equity and positions; appends today's equity to data/paper_trading/nav.csv
```
- Run it before the 9:30 ET open so orders fill at the open, like the backtest. During market hours it warns and fills at current prices; after the close it refuses.
- Paper only: the trading URL must be `https://paper-api.alpaca.markets` (`ALPACA_TRADING_URL`, default). A live URL is refused before any request.
- Keys: `ALPACA_API_KEY`/`ALPACA_API_SECRET`, or `ALPACA_PAPER_API_KEY`/`ALPACA_PAPER_API_SECRET` if the paper account has its own keys.
- Once a day: every order carries `client_order_id = sta-<day>-<ticker>-<side>-<run hash>`, and a second `--submit` the same day sees them and sends nothing.
- The run is named `<usual run name>-live` (e.g. `all-news-named-moderate-decide-v4-live`), so it never shares decision_log rows with backtests. The usual `--universe/--profile/--no-news/--mask` flags apply; one paper account holds one portfolio.
- Logs: `data/paper_trading/<run>/<day>.json` (account, portfolio before, proposal, guardrail notes, orders and Alpaca's replies), plus `data/decisions/<run>.jsonl` and `data/guardrails/<run>.jsonl` as for other runs.
- Refused: test-split dates, closed days (nothing to do), positions outside the universe, short positions.
- A handful of trading days is a demo, not evidence.
