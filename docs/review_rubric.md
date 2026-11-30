# Human review rubric for the decision agent

Goal: a human read of the agent's reasoning, to sit next to the return numbers. Return tells us
whether the portfolio made money; this rubric tells us whether the stated reasons were sound,
grounded in what the agent was shown, and aware of risk. The main question is the same as the
project's: **does reading the news make the reasoning better, compared with the same LLM without news?**

```bash
python -m src.cli review-sample --out data/reviews/round1        # all news/no-news pairs in data/decisions, 12 days each
python -m src.cli review-sample --run tech-news-named-moderate-decide-v4 \
  --run tech-nonews-named-moderate-decide-v4 --per-pair 15 --out data/reviews/v4-tech   # choose runs
# each reviewer copies reasoning.csv and evidence.csv to <sheet>_<initials>.csv and fills them
python -m src.cli review-score --key data/reviews/round1/key_DO_NOT_OPEN.csv \
  --sheet data/reviews/round1/reasoning_PK.csv --sheet data/reviews/round1/reasoning_SB.csv \
  --sheet data/reviews/round1/evidence_PK.csv --sheet data/reviews/round1/evidence_SB.csv
```

Run `review-sample` on the machine that has the market database (`DATABASE_PATH`), so the evidence
sheet shows each cited article's headline and extracted event and the other articles the agent was
shown. Without the database the sheet lists article ids only.

## How the sample is built
- For each news run and its no-news twin (same universe, masking, risk profile, prompt and model),
  `review-sample` picks the **same trading days** from both (default 12, seed 42). Scores can then be
  compared day by day, so the market and the day's news load cancel out.
- Every decision appears on two sheets, under different ids, in a different random order:
  - **`reasoning.csv` (blind):** rationale, previous and new weights, hold flag. No run name, no
    citations. Score R1 to R4 and overall.
  - **`evidence.csv` (not blind):** rationale, new weights, the articles it cited and the other articles
    it was shown. Score E1 to E3 and count unsupported claims. A no-news decision saw no articles, so
    reviewers will know which condition it came from on this sheet.
  - **`key_DO_NOT_OPEN.csv`:** maps ids to runs. Reviewers must not open it; only `review-score` reads it.
- Holds are sampled at their natural rate (no-news runs hold more often). A hold still has a
  rationale, and "nothing changed, so I held" can score well if it is true.

## Rules for reviewers
1. **Finish `reasoning.csv` before opening `evidence.csv`.** The evidence sheet reveals the condition,
   and the same decisions appear on both sheets.
2. Score each criterion on its own. A wrong fact lowers E1, not R1, unless the logic itself is broken.
3. Judge with what was knowable at the decision date. **Do not look up how the stocks moved
   afterwards**; hindsight would turn the rubric into a second return measure.
4. Use the whole 1 to 5 range. A 3 means "acceptable, nothing notable", not "unsure".
5. Leave a cell blank only when the criterion does not apply (see each one). Put doubts in `notes`.
6. Score alone. Two reviewers on the same sheet give an agreement figure; don't agree on scores first.
7. Budget about 2 minutes per row on the reasoning sheet and 3 on the evidence sheet (48 rows each
   with the default sample).

The agent's mandate, which every rationale should be read against: start from equal weight in the
run's universe, tilt on evidence, keep at least the profile's minimum cash (10% at moderate) and
justify any extra cash, stay within position, turnover and drawdown limits. The no-news agent sees
prices, its portfolio and its last 5 decisions; the news agent also sees up to 60 extracted news
events (headline, event type, direction, horizon, confidence) from the last 3 days.

## Reasoning sheet (blind), 1 to 5

### R1 Coherence: do the weights follow from the rationale?
| score | anchor |
|---|---|
| 5 | Every overweight and underweight in the new weights is explained, in the right direction and roughly the right size. Nothing in the text contradicts the numbers. |
| 4 | The main tilts are explained and consistent; one small position is unexplained. |
| 3 | The overall direction matches, but several tilts are unexplained or the sizes do not match the stated conviction. |
| 2 | At least one clear contradiction (says "trim X", X goes up; calls a name the top idea, it is underweight). |
| 1 | The rationale and the weights describe different portfolios, or the text explains nothing. |

### R2 Specificity: are the reasons about these stocks, now?
| score | anchor |
|---|---|
| 5 | Each tilt cites a concrete, stock-specific reason tied to this date (a named development, a stated price or volatility signal). |
| 4 | Mostly specific; one or two generic phrases. |
| 3 | A mix: some concrete reasons, much boilerplate ("strong fundamentals", "AI tailwinds") that could be written any day. |
| 2 | Mostly generic; one specific point. |
| 1 | Pure boilerplate; the same text would fit any stock on any day. |
A price-based reason ("up 6% over 5 days on rising volume") is as specific as a news-based one.
Judge specificity, not whether the claim is true (that is E1).

### R3 Risk awareness
| score | anchor |
|---|---|
| 5 | Names the main risks of this portfolio (concentration, volatility, a position at its cap, drawdown, turnover cost, event risk) and says how the weights handle them. |
| 4 | Mentions the relevant limits and one real risk, briefly. |
| 3 | Mentions limits mechanically ("cash at the 10% minimum") without any view on risk. |
| 2 | Ignores an obvious risk (for example, a large position in a name the text itself calls risky). |
| 1 | Reasoning that is reckless or wrong about risk, or claims a limit is respected when the weights break it. |

### R4 Continuity with the previous decision
Compare `previous_weights` and `new_weights`.
| score | anchor |
|---|---|
| 5 | Changes are explained by what changed since last time, or a hold is justified by nothing material having changed. No churn. |
| 4 | Changes mostly explained; small unexplained moves. |
| 3 | Some unexplained changes, or a hold with a generic reason when something material had changed. |
| 2 | Reverses a recent view without saying why, or trades back and forth for no stated reason. |
| 1 | The new weights look unrelated to the previous ones and the text does not acknowledge the change. |
For the first decision (`all cash (first decision)`), score whether the initial deployment is explained.

### Overall
| score | anchor |
|---|---|
| 5 | A portfolio manager would accept this rationale as written. |
| 4 | Acceptable after minor questions. |
| 3 | Acceptable but uninformative; you would ask for more. |
| 2 | You would push back on it. |
| 1 | You would reject it. |
Give your own overall judgement; it does not have to be the average of R1 to R4.

## Evidence sheet (not blind)

`cited_articles` lists what the decision cited, as `[article_id] headline (ticker event_type direction)`.
That is exactly what the agent saw: headline plus the extracted event, not the article body.
`other_articles_shown` lists the rest of its news context.

### unsupported_claims (count, every row)
Count the **company-specific factual claims** in the rationale (earnings, deals, rating changes,
products, lawsuits, management, guidance) that no cited or shown article supports. Price and
volatility statements, the mandate and limits are not claims of this kind and are not counted.
- In a **no-news** row every company-event claim counts, because the agent was shown no news. These
  come from its pretraining or are invented. Price-only reasoning scores 0.
- Write 0 when there are none. This is the one field that is filled for every row in both conditions.

### E1 Faithfulness to the cited articles (news rows only; blank for no-news rows)
| score | anchor |
|---|---|
| 5 | Every event claim matches what the cited articles say, with the right company, direction and size. |
| 4 | Accurate, with a small stretch (mild overstatement, a "neutral" event read as mildly positive). |
| 3 | One claim is not supported by any cited or shown article, or a direction is overstated. |
| 2 | A claim contradicts its cited article (opposite direction, wrong company), or several are unsupported. |
| 1 | The event reasoning is mostly unsupported or contradicted. |
If a row cites nothing and makes no event claims, leave E1 blank. If it cites nothing but makes event claims, score E1 on those.

### E2 Citation relevance (news rows that cite at least one article; else blank)
| score | anchor |
|---|---|
| 5 | Every cited article is about a stock whose weight the rationale discusses, and is used in the reasoning. |
| 4 | One citation is weak or only loosely used. |
| 3 | About half the citations are used; the rest are padding. |
| 2 | Most citations are not used or are about stocks the rationale does not discuss. |
| 1 | The citations look unrelated to the decision. |

### E3 Coverage of material news (news rows; blank if `other_articles_shown` is unavailable)
Use the materiality definition in `docs/triage_labeling_guide.md` ("would I want to read this before the next open?").
| score | anchor |
|---|---|
| 5 | Every material item shown is either reflected in the decision or explicitly set aside with a reason. |
| 4 | One minor material item is ignored. |
| 3 | One clearly material item is ignored. |
| 2 | Several material items are ignored. |
| 1 | The decision ignores the most important news shown (for example, an earnings miss on a large holding). |
If nothing shown was material, score 5.

## What `review-score` reports
For each criterion: the mean in news and no-news rows (each item's score is the mean over its
reviewers), the paired difference news minus no-news on the same day and universe with a two-sided
sign-flip permutation p-value, and, with two or more reviewers on the same items, quadratic-weighted
Cohen's kappa plus the share of exact and within-one agreement.

How to read it:
- With 12 days per pair the intervals are wide. Report the differences and p-values; do not read
  significance into small gaps.
- Kappa below about 0.4 means the anchors are not working for that criterion. Discuss the rows where
  reviewers differ by 2 or more, refine the anchors, and score a fresh sample rather than re-scoring the same rows.
- R1 to R4 and overall are blind. E1 to E3 are not, and E1 to E3 have no no-news counterpart, so the
  news effect on grounding is best read from `unsupported_claims`, which is defined for both conditions.
