"""Human review of the decision agent's reasoning (rubric: docs/review_rubric.md).

1. sample_for_review() picks the same trading days from each news run and its no-news twin
   (same universe, masking, profile, prompt and model) and writes two shuffled score sheets plus a key:
   - reasoning.csv: every sampled decision, with item ids that do not reveal the run. Scored on
     R1-R4 + overall from the rationale and the weights only. No citations are shown.
   - evidence.csv: the same decisions under different ids, with the articles each one cited (and,
     when the decision log is in the database, the other articles it was shown). Scored on E1-E3.
     A no-news decision saw no articles, so it is identifiable here: that sheet is not blind.
   - key.csv: item id -> run, condition, as_of. Reviewers must not open it.
2. Reviewers fill copies of the sheets (one file per reviewer). Claude never fills scores.
3. summarize_reviews() joins filled sheets with the key and reports, per criterion: mean by
   condition, the paired news-minus-no-news difference (same day, same universe) with a sign-flip
   permutation p-value, and inter-rater agreement when two or more reviewers scored the same items.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Dict, Iterable, List, Optional, Sequence

from config import RANDOM_SEED

REASONING_CRITERIA = ["R1_coherence", "R2_specificity", "R3_risk", "R4_continuity", "overall"]
EVIDENCE_CRITERIA = ["E1_faithfulness", "E2_citation_relevance", "E3_coverage"]
COUNT_FIELDS = ["unsupported_claims"]  # integer count, not a 1-5 score

REASONING_COLUMNS = ["item_id", "decision_date", "universe", "hold", "previous_weights", "new_weights",
                     "rationale", *REASONING_CRITERIA, "notes"]
EVIDENCE_COLUMNS = ["item_id", "decision_date", "universe", "new_weights", "rationale", "cited_articles",
                    "other_articles_shown", *EVIDENCE_CRITERIA, *COUNT_FIELDS, "notes"]
KEY_COLUMNS = ["sheet", "item_id", "run", "pair", "condition", "as_of"]

_NEWS_TOKEN = re.compile(r"^(?P<universe>[^-]+)-(?P<cond>news|nonews)-(?P<rest>.+)$")


# ---------------------------------------------------------------- sampling
def pair_key(run: str) -> Optional[tuple]:
    """'tech-news-named-moderate-decide-v2' -> ('tech-*-named-moderate-decide-v2', 'news').
    Baselines and other run names return None."""
    if "-baseline-" in run:
        return None
    m = _NEWS_TOKEN.match(run)
    if not m:
        return None
    return f"{m['universe']}-*-{m['rest']}", m["cond"]


def find_pairs(runs: Iterable[str]) -> Dict[str, Dict[str, str]]:
    """{pair: {'news': run, 'nonews': run}} for every pair with both halves present."""
    found: Dict[str, Dict[str, str]] = defaultdict(dict)
    for run in runs:
        k = pair_key(run)
        if k:
            found[k[0]][k[1]] = run
    return {p: v for p, v in sorted(found.items()) if {"news", "nonews"} <= set(v)}


def load_proposals(decisions_dir, run: str) -> List[dict]:
    path = Path(decisions_dir) / f"{run}.jsonl"
    with path.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    return sorted(rows, key=lambda p: p["as_of"])


def _fmt_weights(weights: Optional[dict], cash: Optional[float]) -> str:
    if weights is None:
        return "all cash (first decision)"
    parts = [f"{t} {w:.1%}" for t, w in sorted(weights.items(), key=lambda kv: (-kv[1], kv[0])) if w > 0.0005]
    return ", ".join(parts + [f"cash {cash:.1%}"]) if parts else f"all cash ({cash:.1%})"


def _articles(db, ids: Sequence[str]) -> Dict[str, dict]:
    if db is None or not ids:
        return {}
    q = ",".join("?" * len(ids))
    with db.connect() as conn:
        arts = {r["id"]: dict(r) for r in conn.execute(
            f"SELECT id, headline, published_at FROM news_articles WHERE id IN ({q})", list(ids))}
        for r in conn.execute(f"SELECT article_id, ticker, event_type, direction FROM news_events "
                              f"WHERE article_id IN ({q})", list(ids)):
            arts.setdefault(r["article_id"], {"id": r["article_id"]}).setdefault("events", []).append(dict(r))
    return arts


def _describe(ids: Sequence[str], arts: Dict[str, dict]) -> str:
    lines = []
    for i in ids:
        a = arts.get(i)
        if not a or "headline" not in a:
            lines.append(f"[{i}] (article text not in this database)")
            continue
        ev = "; ".join(f"{e['ticker']} {e['event_type']} {e['direction']}" for e in a.get("events", []))
        lines.append(f"[{i}] {a['headline']}" + (f" ({ev})" if ev else ""))
    return "\n".join(lines)


def _shown_ids(db, run: str, as_of: str) -> Optional[List[str]]:
    if db is None:
        return None
    with db.connect() as conn:
        r = conn.execute("SELECT context_article_ids_json FROM decision_log WHERE run_name=? AND as_of=?",
                         (run, as_of)).fetchone()
    return json.loads(r[0]) if r and r[0] else None


def sample_for_review(decisions_dir, runs: Optional[Sequence[str]] = None, days_per_pair: int = 12,
                      seed: int = RANDOM_SEED, db=None) -> Dict[str, List[dict]]:
    """Sample `days_per_pair` common trading days from each news/no-news pair.
    Returns {'reasoning': rows, 'evidence': rows, 'key': rows}."""
    decisions_dir = Path(decisions_dir)
    if runs is None:
        runs = [p.stem for p in sorted(decisions_dir.glob("*.jsonl"))]
    pairs = find_pairs(runs)
    if not pairs:
        raise ValueError("no news/no-news run pairs found; pass both halves, e.g. "
                         "tech-news-named-moderate-decide-v2 and tech-nonews-named-moderate-decide-v2")
    rng = random.Random(seed)
    items = []
    for pair, halves in pairs.items():
        props = {c: load_proposals(decisions_dir, r) for c, r in halves.items()}
        by_day = {c: {p["as_of"]: (i, p) for i, p in enumerate(ps)} for c, ps in props.items()}
        common = sorted(set(by_day["news"]) & set(by_day["nonews"]))
        days = sorted(rng.sample(common, min(days_per_pair, len(common))))
        for cond, run in halves.items():
            for day in days:
                i, p = by_day[cond][day]
                prev = props[cond][i - 1] if i > 0 else None
                items.append({"run": run, "pair": pair, "condition": cond, "as_of": day, "proposal": p,
                              "previous": prev, "universe": pair.split("-*-")[0]})

    sheets = {"reasoning": [], "evidence": [], "key": []}
    for sheet, prefix in (("reasoning", "R"), ("evidence", "E")):
        order = items[:]
        rng.shuffle(order)
        for n, it in enumerate(order, start=1):
            item_id = f"{prefix}{n:03d}"
            p, prev = it["proposal"], it["previous"]
            row = {"item_id": item_id, "decision_date": p["as_of"][:10], "universe": it["universe"],
                   "new_weights": _fmt_weights(p["weights"], p["cash"]), "rationale": p["rationale"],
                   "notes": ""}
            if sheet == "reasoning":
                row.update({"hold": "yes" if p["hold"] else "no",
                            "previous_weights": _fmt_weights(prev["weights"], prev["cash"]) if prev
                            else _fmt_weights(None, None),
                            **{c: "" for c in REASONING_CRITERIA}})
            else:
                cited = list(p.get("cited_article_ids") or [])
                shown = _shown_ids(db, it["run"], p["as_of"])
                other = [a for a in (shown or []) if a not in set(cited)]
                arts = _articles(db, cited + other)
                row.update({"cited_articles": _describe(cited, arts) if cited else "(none)",
                            "other_articles_shown": ("(decision log not in this database)" if shown is None
                                                     else _describe(other, arts) if other else "(none)"),
                            **{c: "" for c in EVIDENCE_CRITERIA + COUNT_FIELDS}})
            sheets[sheet].append(row)
            sheets["key"].append({"sheet": sheet, "item_id": item_id, "run": it["run"], "pair": it["pair"],
                                  "condition": it["condition"], "as_of": p["as_of"]})
    return sheets


def write_review_files(sheets: Dict[str, List[dict]], out_dir) -> Dict[str, Path]:
    out_dir = Path(out_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"{out_dir} is not empty; refusing to overwrite review sheets")
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = {"reasoning": REASONING_COLUMNS, "evidence": EVIDENCE_COLUMNS, "key": KEY_COLUMNS}
    paths = {}
    for name, rows in sheets.items():
        path = out_dir / ("key_DO_NOT_OPEN.csv" if name == "key" else f"{name}.csv")
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols[name])
            w.writeheader()
            w.writerows(rows)
        paths[name] = path
    return paths


# ---------------------------------------------------------------- scoring
def _parse(value: str, lo: int, hi: Optional[int]) -> Optional[float]:
    """'4' -> 4.0; blank, 'n/a' or '-' -> None. Out-of-range values raise."""
    v = (value or "").strip().lower()
    if v in ("", "na", "n/a", "-"):
        return None
    x = float(v)
    if x < lo or (hi is not None and x > hi) or (x != int(x)):
        raise ValueError(f"score {value!r} must be a whole number in [{lo}, {hi if hi is not None else 'inf'}]")
    return x


def read_sheet(path, reviewer: Optional[str] = None) -> List[dict]:
    """One filled sheet -> [{reviewer, item_id, criterion, score}]. Reviewer = file stem without its
    'reasoning_'/'evidence_' prefix (reasoning_PK.csv -> PK) unless given."""
    path = Path(path)
    reviewer = reviewer or re.sub(r"^(reasoning|evidence)_", "", path.stem)
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            for c in REASONING_CRITERIA + EVIDENCE_CRITERIA + COUNT_FIELDS:
                if c not in row:
                    continue
                try:
                    s = _parse(row[c], 0 if c in COUNT_FIELDS else 1, None if c in COUNT_FIELDS else 5)
                except ValueError as e:
                    raise ValueError(f"{path}:{line} {c}: {e}") from None
                if s is not None:
                    out.append({"reviewer": reviewer, "item_id": row["item_id"], "criterion": c, "score": s})
    return out


def read_key(path) -> Dict[str, dict]:
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f)}


def sign_flip_p(diffs: Sequence[float], samples: int = 10000, seed: int = RANDOM_SEED) -> Optional[float]:
    """Two-sided paired permutation test (randomly flip each difference's sign). Exact when n <= 16."""
    n = len(diffs)
    if n == 0:
        return None
    obs = abs(sum(diffs))
    if n <= 16:
        hits = total = 0
        for mask in range(1 << n):
            s = sum(d if mask >> i & 1 else -d for i, d in enumerate(diffs))
            hits += abs(s) >= obs - 1e-12
            total += 1
        return hits / total
    rng = random.Random(seed)
    hits = sum(abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= obs - 1e-12 for _ in range(samples))
    return (hits + 1) / (samples + 1)


def weighted_kappa(a: Sequence[float], b: Sequence[float], lo: int = 1, hi: int = 5) -> Optional[float]:
    """Quadratic-weighted Cohen's kappa for two raters on an ordinal lo..hi scale."""
    if len(a) < 2:
        return None
    k = hi - lo + 1
    obs = [[0.0] * k for _ in range(k)]
    for x, y in zip(a, b):
        obs[int(x) - lo][int(y) - lo] += 1
    n = len(a)
    ra = [sum(r) for r in obs]
    cb = [sum(obs[i][j] for i in range(k)) for j in range(k)]
    w = lambda i, j: (i - j) ** 2 / (k - 1) ** 2
    do = sum(w(i, j) * obs[i][j] for i in range(k) for j in range(k)) / n
    de = sum(w(i, j) * ra[i] * cb[j] for i in range(k) for j in range(k)) / n ** 2
    return None if de == 0 else 1 - do / de


def summarize_reviews(sheet_paths: Sequence, key_path) -> Dict:
    key = read_key(key_path)
    scores = [s for p in sheet_paths for s in read_sheet(p)]
    unknown = sorted({s["item_id"] for s in scores} - set(key))
    if unknown:
        raise ValueError(f"item ids not in the key (wrong key file?): {unknown[:5]}")
    # item-level score = mean over reviewers
    per_item: Dict[tuple, List[float]] = defaultdict(list)
    for s in scores:
        per_item[(s["item_id"], s["criterion"])].append(s["score"])
    criteria = [c for c in REASONING_CRITERIA + EVIDENCE_CRITERIA + COUNT_FIELDS
                if any(k[1] == c for k in per_item)]
    reviewers = sorted({s["reviewer"] for s in scores})
    result = {"reviewers": reviewers, "criteria": []}
    for c in criteria:
        items = {i: mean(v) for (i, cc), v in per_item.items() if cc == c}
        by_cond = defaultdict(list)
        by_slot = defaultdict(dict)  # (pair, as_of) -> {condition: score}
        for i, v in items.items():
            k = key[i]
            by_cond[k["condition"]].append(v)
            by_slot[(k["pair"], k["as_of"])][k["condition"]] = v
        diffs = [d["news"] - d["nonews"] for d in by_slot.values() if {"news", "nonews"} <= set(d)]
        row = {"criterion": c, "n_items": len(items),
               "news_mean": mean(by_cond["news"]) if by_cond["news"] else None, "n_news": len(by_cond["news"]),
               "nonews_mean": mean(by_cond["nonews"]) if by_cond["nonews"] else None,
               "n_nonews": len(by_cond["nonews"]),
               "paired_n": len(diffs), "paired_diff": mean(diffs) if diffs else None,
               "p_value": sign_flip_p(diffs) if diffs else None, "kappa": None, "exact": None, "within1": None}
        if len(reviewers) >= 2 and c not in COUNT_FIELDS:
            ks, ex, w1 = [], [], []
            for r1 in range(len(reviewers)):
                for r2 in range(r1 + 1, len(reviewers)):
                    m1 = {s["item_id"]: s["score"] for s in scores if s["criterion"] == c and s["reviewer"] == reviewers[r1]}
                    m2 = {s["item_id"]: s["score"] for s in scores if s["criterion"] == c and s["reviewer"] == reviewers[r2]}
                    both = sorted(set(m1) & set(m2))
                    if not both:
                        continue
                    a, b = [m1[i] for i in both], [m2[i] for i in both]
                    k_ = weighted_kappa(a, b)
                    if k_ is not None:
                        ks.append(k_)
                    ex += [x == y for x, y in zip(a, b)]
                    w1 += [abs(x - y) <= 1 for x, y in zip(a, b)]
            row.update({"kappa": mean(ks) if ks else None, "exact": mean(ex) if ex else None,
                        "within1": mean(w1) if w1 else None})
        result["criteria"].append(row)
    return result


def format_summary(r: Dict) -> str:
    f = lambda x, spec=".2f": "-" if x is None else format(x, spec)
    lines = [f"Reviewers: {', '.join(r['reviewers'])} (item score = mean over reviewers)", "",
             f"{'criterion':<22}{'news':>7}{'(n)':>5}{'nonews':>8}{'(n)':>5}{'paired diff':>13}{'pairs':>6}"
             f"{'p':>7}{'kappa':>7}{'exact':>7}{'±1':>6}"]
    for c in r["criteria"]:
        lines.append(f"{c['criterion']:<22}{f(c['news_mean']):>7}{c['n_news']:>5}{f(c['nonews_mean']):>8}"
                     f"{c['n_nonews']:>5}{f(c['paired_diff'], '+.2f'):>13}{c['paired_n']:>6}{f(c['p_value'], '.3f'):>7}"
                     f"{f(c['kappa']):>7}{f(c['exact'], '.0%'):>7}{f(c['within1'], '.0%'):>6}")
    lines += ["", "paired diff = news minus no-news on the same day and universe; p = two-sided sign-flip "
              "permutation test.", "kappa = quadratic-weighted Cohen's kappa, averaged over reviewer pairs "
              "(needs 2+ reviewers on the same items).",
              "The evidence sheet is not blind (no-news decisions cite nothing), so read E1-E3 news vs "
              "no-news with that in mind."]
    return "\n".join(lines)
