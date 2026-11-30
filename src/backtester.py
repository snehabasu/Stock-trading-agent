"""Backtester: the official P&L for decision runs, computed independently of the paper tracker.

Inputs are only the stored Proposals (data/decisions/<run>.jsonl, or the decision_log table)
and the daily bars, plus get_events to check that every citation was available at decision
time. Nothing from the agent's own portfolio bookkeeping (market_features.advance, nav_before,
portfolio_before_json, target_json) is read, so a bug there cannot leak into these numbers.

Accounting (share-based, not weight-based):
  - A Proposal stamped as_of executes at the open of the first session whose bar is stamped
    after as_of (as_of = D 00:00Z, bars are stamped D 04:00Z, so that is D's open).
  - At that open the book is marked at the open, every position is resized to weight x NAV,
    and TRANSACTION_COST_BPS of the traded notional is paid out of cash.
  - Shares are then held and marked at each close until the next executed Proposal.
  - hold=true: by default nothing is traded (hold_mode="no_trade"), which is what a hold means.
    hold_mode="rebalance" trades back to the stamped weights instead, which is the paper
    tracker's convention (it re-trades the overnight drift on hold days), for reconciliation.
  - Cash earns nothing. Bars are split/dividend adjusted (adjustment=all), so dividends are
    reinvested implicitly. Long-only; weights + cash must sum to 1.
  - Benchmark: equal weight in the run's universe, bought at the first execution open with
    the same cost, then held (the mandate in decide-v2).
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import jsonschema

from config import DEFAULT_STOCK_FEED, PRICE_ADJUSTMENT, RISK_PROFILES, TIMEFRAME, TRANSACTION_COST_BPS, UNIVERSE_GROUPS
from src.event_pipeline import get_events

ANN = 252
SUM_TOL = 1e-4
SCHEMA_PATH = Path(__file__).resolve().parent.parent / "schemas" / "proposal.schema.json"
HOLD_MODES = ("no_trade", "rebalance")


# ---------- inputs ----------
def load_proposals_jsonl(path) -> List[dict]:
    lines = Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def load_proposals_db(db, run: str) -> List[dict]:
    with db.connect() as conn:
        rows = conn.execute("SELECT proposal_json FROM decision_log WHERE run_name=? ORDER BY as_of",
                            (run,)).fetchall()
    return [json.loads(r["proposal_json"]) for r in rows]


def load_run(db, run: str, decisions_dir="data/decisions") -> List[dict]:
    """Stored proposals for a run: the exported JSONL if it exists, else decision_log."""
    path = Path(decisions_dir) / f"{run}.jsonl"
    return load_proposals_jsonl(path) if path.exists() else load_proposals_db(db, run)


def parse_run_name(run: str) -> dict:
    """<universe>-<news|nonews>-<named|masked>-<profile>-<prompt version>[-<model>].
    Only the fields the backtester needs; unknown pieces are ignored."""
    parts = run.split("-")
    out = {"universe": parts[0] if parts and parts[0] in UNIVERSE_GROUPS else None,
           "use_news": None, "profile": None}
    if len(parts) > 1 and parts[1] in ("news", "nonews"):
        out["use_news"] = parts[1] == "news"
    out["profile"] = next((p for p in parts[2:5] if p in RISK_PROFILES), None)
    return out


def load_prices(db, tickers: Sequence[str], feed: str = DEFAULT_STOCK_FEED) -> Dict[str, Dict[str, dict]]:
    """{ticker: {session date: {"ts", "open", "close"}}} for every stored daily bar."""
    out = {}
    with db.connect() as conn:
        for t in tickers:
            rows = conn.execute(
                """SELECT timestamp, open, close FROM price_bars WHERE ticker=? AND timeframe=?
                   AND adjustment=? AND feed=? ORDER BY timestamp""",
                (t, TIMEFRAME, PRICE_ADJUSTMENT, feed)).fetchall()
            out[t] = {r["timestamp"][:10]: {"ts": r["timestamp"], "open": r["open"], "close": r["close"]}
                      for r in rows}
    return out


# ---------- checks ----------
def check_proposals(proposals: Sequence[dict], universe: Sequence[str], use_news: Optional[bool]) -> List[str]:
    schema = json.loads(SCHEMA_PATH.read_text())
    problems, seen = [], None
    allowed = set(universe)
    for p in proposals:
        day = str(p.get("as_of", "?"))[:10]
        try:
            jsonschema.validate(p, schema)
        except jsonschema.ValidationError as e:
            problems.append(f"{day}: invalid Proposal JSON: {e.message}")
            continue
        if abs(sum(p["weights"].values()) + p["cash"] - 1) > SUM_TOL:
            problems.append(f"{day}: weights + cash = {sum(p['weights'].values()) + p['cash']:.6f}, not 1")
        extra = sorted(set(p["weights"]) - allowed)
        if extra:
            problems.append(f"{day}: weights outside the universe: {extra}")
        if seen is not None and p["as_of"] <= seen:
            problems.append(f"{day}: as_of not strictly after the previous proposal ({seen})")
        seen = p["as_of"]
        if use_news is False and p["cited_article_ids"]:
            problems.append(f"{day}: no-news run cites articles")
    runs = sorted({p.get("run") for p in proposals})
    if len(runs) > 1:
        problems.append(f"proposals come from several runs: {runs}")
    return problems


def check_citations(db, proposals: Sequence[dict], universe: Sequence[str]) -> dict:
    """Every cited article must be returned by get_events(ticker, as_of) for some universe ticker,
    i.e. its event was available (available_at <= as_of) when the decision was made."""
    cited = sum(len(p.get("cited_article_ids", [])) for p in proposals)
    with db.connect() as conn:
        n_events = conn.execute("SELECT COUNT(*) FROM news_events").fetchone()[0]
    if cited and not n_events:
        return {"cited": cited, "checked": 0, "problems": [],
                "note": "skipped: no news_events in this database"}
    problems, checked = [], 0
    for p in proposals:
        ids = p.get("cited_article_ids") or []
        if not ids:
            continue
        visible = {e["article_id"] for t in universe for e in get_events(db, t, p["as_of"])}
        for aid in ids:
            checked += 1
            if aid not in visible:
                problems.append(f"{p['as_of'][:10]}: cited {aid} is not available via get_events at {p['as_of']}")
    return {"cited": cited, "checked": checked, "problems": problems, "note": None}


# ---------- simulation ----------
def _sessions(prices: Dict[str, Dict[str, dict]]) -> List[str]:
    return sorted({d for bars in prices.values() for d in bars})


def _session_ts(prices, day: str) -> str:
    return min(bars[day]["ts"] for bars in prices.values() if day in bars)


def schedule(proposals: Sequence[dict], prices) -> (Dict[str, dict], List[str]):
    """Map each proposal to its execution session (first bar stamped after as_of)."""
    sessions = _sessions(prices)
    stamps = [(_session_ts(prices, d), d) for d in sessions]
    plan, problems = {}, []
    for p in proposals:
        exec_day = next((d for ts, d in stamps if ts > p["as_of"]), None)
        if exec_day is None:
            problems.append(f"{p['as_of'][:10]}: no session after as_of; proposal not executed")
            continue
        if exec_day in plan:
            problems.append(f"{exec_day}: proposals {plan[exec_day]['as_of']} and {p['as_of']} share an "
                            f"execution open; the later one is used")
        plan[exec_day] = p
    return plan, problems


class _Book:
    def __init__(self, tickers):
        self.cash, self.shares = 1.0, {t: 0.0 for t in tickers}
        self.last = {}  # last known close per ticker (marks a missing bar)

    def mark(self, prices, day, field):
        total = self.cash
        for t, q in self.shares.items():
            bar = prices[t].get(day)
            px = bar[field] if bar and bar[field] is not None else self.last.get(t)
            if q and px is None:
                raise ValueError(f"{t}: no price on or before {day}")
            total += q * (px or 0.0)
        return total

    def update_last(self, prices, day):
        for t in self.shares:
            bar = prices[t].get(day)
            if bar and bar["close"] is not None:
                self.last[t] = bar["close"]

    def rebalance(self, prices, day, weights, cost_bps):
        nav = self.mark(prices, day, "open")
        traded = 0.0
        for t, q_old in self.shares.items():
            bar = prices[t].get(day)
            if not bar or bar["open"] is None:  # cannot trade without an open; keep the position
                continue
            px = bar["open"]
            q = weights.get(t, 0.0) * nav / px
            traded += abs(q - q_old) * px
            self.cash -= (q - q_old) * px
            self.shares[t] = q
        cost = traded * cost_bps / 1e4
        self.cash -= cost
        return nav, traded, cost


def simulate(proposals: Sequence[dict], prices, universe: Sequence[str], cost_bps: float = TRANSACTION_COST_BPS,
             hold_mode: str = "no_trade", mark_through: Optional[str] = None) -> dict:
    if hold_mode not in HOLD_MODES:
        raise ValueError(f"hold_mode must be one of {HOLD_MODES}")
    plan, problems = schedule(proposals, prices)
    if not plan:
        raise ValueError("no executable proposals")
    sessions = _sessions(prices)
    first, last = min(plan), max(plan)
    end = max(last, mark_through) if mark_through else last
    window = [d for d in sessions if first <= d <= end]
    prior = [d for d in sessions if d < first]
    active = [t for t in universe if any(first <= d <= end for d in prices[t])]
    if len(active) < len(universe):
        problems.append(f"no bars in {first}..{end} for {sorted(set(universe) - set(active))}; left out")
    missing = [d for d in window if d <= last and d not in plan]
    if missing:
        problems.append(f"no proposal executes on sessions {missing[:10]} (positions drift)")
    book, bench = _Book(universe), _Book(universe)
    if prior:
        book.update_last(prices, prior[-1]); bench.update_last(prices, prior[-1])
    rows = [{"date": prior[-1] if prior else "start", "nav": 1.0, "bench": 1.0, "invested": 0.0,
             "traded": 0.0, "cost": 0.0, "decision": "", "hold": ""}]
    for d in window:
        gaps = [t for t in active if d not in prices[t]]
        if gaps:
            problems.append(f"{d}: no bar for {gaps}; marked at the last close, not traded")
        traded = cost = 0.0
        p = plan.get(d)
        if p is not None and not (p["hold"] and hold_mode == "no_trade"):
            nav_open, traded, cost = book.rebalance(prices, d, p["weights"], cost_bps)
            traded /= nav_open
        if d == first:
            n = [t for t in active if d in prices[t]]
            bench.rebalance(prices, d, {t: 1.0 / len(n) for t in n}, cost_bps)
        book.update_last(prices, d); bench.update_last(prices, d)
        nav = book.mark(prices, d, "close")
        invested = (nav - book.cash) / nav if nav else 0.0
        rows.append({"date": d, "nav": nav, "bench": bench.mark(prices, d, "close"), "invested": invested,
                     "traded": traded, "cost": cost, "decision": p["as_of"] if p else "",
                     "hold": ("" if p is None else bool(p["hold"]))})
    return {"rows": rows, "problems": problems, "executed": len(plan), "hold_mode": hold_mode,
            "cost_bps": cost_bps}


# ---------- metrics ----------
def _rets(x):
    return [x[i] / x[i - 1] - 1 for i in range(1, len(x))]


def _mean(x):
    return sum(x) / len(x) if x else 0.0


def _sd(x):
    if len(x) < 2:
        return 0.0
    m = _mean(x)
    return math.sqrt(sum((v - m) ** 2 for v in x) / (len(x) - 1))


def summarize(sim: dict) -> dict:
    nav = [r["nav"] for r in sim["rows"]]
    bench = [r["bench"] for r in sim["rows"]]
    ra, rb = _rets(nav), _rets(bench)
    peak, dd = nav[0], 0.0
    for v in nav:
        peak = max(peak, v); dd = min(dd, v / peak - 1)
    vb = _sd(rb) ** 2
    beta = (sum((a - _mean(ra)) * (b - _mean(rb)) for a, b in zip(ra, rb)) / (len(ra) - 1) / vb) if vb else 0.0
    ex = [a - b for a, b in zip(ra, rb)]
    te = _sd(ex) * math.sqrt(ANN)
    days = sim["rows"][1:]
    return {"days": len(ra), "start": sim["rows"][1]["date"], "end": sim["rows"][-1]["date"],
            "total_return": nav[-1] - 1, "bench_return": bench[-1] - 1, "excess_return": nav[-1] - bench[-1],
            "vol_ann": _sd(ra) * math.sqrt(ANN),
            "sharpe": _mean(ra) / _sd(ra) * math.sqrt(ANN) if _sd(ra) else 0.0,
            "max_drawdown": dd, "beta": beta, "alpha_ann": (_mean(ra) - beta * _mean(rb)) * ANN,
            "info_ratio": _mean(ex) * ANN / te if te else 0.0,
            "avg_invested": _mean([r["invested"] for r in days]),
            "avg_traded": _mean([r["traded"] for r in days]), "total_cost": sum(r["cost"] for r in days),
            "holds": sum(1 for r in days if r["hold"] is True), "daily": ra, "bench_daily": rb,
            "dates": [r["date"] for r in days]}


def paired(a: dict, b: dict) -> dict:
    """a minus b on the dates both runs have (news minus no-news)."""
    da, db_ = dict(zip(a["dates"], a["daily"])), dict(zip(b["dates"], b["daily"]))
    common = [d for d in a["dates"] if d in db_]
    diff = [da[d] - db_[d] for d in common]
    sd = _sd(diff)
    return {"days": len(diff), "diff_total": a["total_return"] - b["total_return"],
            "diff_mean_daily": _mean(diff), "t_stat": _mean(diff) / (sd / math.sqrt(len(diff))) if sd else 0.0}


# ---------- entry points ----------
def backtest(db, proposals: Sequence[dict], run: Optional[str] = None, universe: Optional[Sequence[str]] = None,
             cost_bps: float = TRANSACTION_COST_BPS, hold_mode: str = "no_trade",
             mark_through: Optional[str] = None, start: Optional[str] = None, end: Optional[str] = None,
             check_cites: bool = True) -> dict:
    proposals = sorted((p for p in proposals if (not start or p["as_of"][:10] >= start)
                        and (not end or p["as_of"][:10] <= end)), key=lambda p: p["as_of"])
    if not proposals:
        raise ValueError(f"no proposals for run {run}")
    run = run or proposals[0].get("run", "run")
    meta = parse_run_name(run)
    if universe is None:
        universe = (UNIVERSE_GROUPS[meta["universe"]] if meta["universe"]
                    else sorted({t for p in proposals for t in p.get("weights", {})}))
    universe = list(universe)
    problems = check_proposals(proposals, universe, meta["use_news"])
    valid = [p for p in proposals if not any(x.startswith(f"{str(p.get('as_of'))[:10]}: invalid") for x in problems)]
    prices = load_prices(db, universe)
    sim = simulate(valid, prices, universe, cost_bps=cost_bps, hold_mode=hold_mode, mark_through=mark_through)
    cites = check_citations(db, valid, universe) if check_cites else {"cited": 0, "checked": 0, "problems": [],
                                                                       "note": "not checked"}
    return {"run": run, "universe": universe, "meta": meta, "proposals": len(proposals), **sim,
            "summary": summarize(sim), "citations": cites,
            "problems": problems + sim["problems"] + cites["problems"]}


def reconcile(result: dict, paper: dict) -> dict:
    """Compare backtester NAVs with the paper tracker's (evaluate_runs.nav_series) on shared dates."""
    ours = {r["date"]: r["nav"] for r in result["rows"]}
    pairs = [(d, ours[d], v) for d, v in zip(paper["dates"], paper["nav"]) if d in ours]
    if not pairs:
        return {"dates": 0, "max_abs_diff": None, "final_diff": None, "worst_date": None}
    worst = max(pairs, key=lambda x: abs(x[1] - x[2]))
    return {"dates": len(pairs), "max_abs_diff": abs(worst[1] - worst[2]), "worst_date": worst[0],
            "final_diff": pairs[-1][1] - pairs[-1][2], "final_date": pairs[-1][0],
            "paper_final": pairs[-1][2], "backtest_final": pairs[-1][1]}


def write_csv(result: dict, path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["date", "nav", "bench", "invested", "traded", "cost", "decision", "hold"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in result["rows"]:
            w.writerow({k: (f"{r[k]:.8f}" if isinstance(r[k], float) else r[k]) for k in cols})
    return path


def clean_run_name(run: str) -> str:
    """The run without its news-perturbation suffix (robustness tests, src/perturb.py)."""
    from src.perturb import PERTURBATIONS
    parts = run.split("-")
    return "-".join(p for p in parts if p not in PERTURBATIONS)


def news_pairs(results: Iterable[dict]) -> List[dict]:
    """news minus no-news for every news run; a perturbed news run is also paired with its clean
    news twin (perturbed minus clean)."""
    by_run = {r["run"]: r for r in results}
    out = []
    for run, r in by_run.items():
        if r["meta"]["use_news"]:
            clean = clean_run_name(run)
            twins = [clean.replace("-news-", "-nonews-", 1)] + ([clean] if clean != run else [])
            for twin in twins:
                if twin in by_run:
                    out.append({"a": run, "b": twin, **paired(r["summary"], by_run[twin]["summary"])})
    return out


def format_results(results: Sequence[dict], recon: Optional[Dict[str, dict]] = None) -> str:
    cols = [("total_return", "return", "{:+.2%}"), ("bench_return", "bench", "{:+.2%}"),
            ("excess_return", "excess", "{:+.2%}"), ("sharpe", "sharpe", "{:.2f}"), ("vol_ann", "vol", "{:.1%}"),
            ("max_drawdown", "maxDD", "{:.2%}"), ("beta", "beta", "{:.2f}"), ("alpha_ann", "alpha/yr", "{:+.1%}"),
            ("info_ratio", "IR", "{:+.2f}"), ("avg_invested", "invested", "{:.0%}"),
            ("avg_traded", "trade/d", "{:.1%}"), ("total_cost", "cost", "{:.3%}")]
    w = max(len(r["run"]) for r in results)
    lines = [f"{'run':<{w}}  {'days':>4}  " + "  ".join(f"{h:>8}" for _, h, _ in cols)]
    for r in results:
        s = r["summary"]
        lines.append(f"{r['run']:<{w}}  {s['days']:>4}  " + "  ".join(f"{f.format(s[k]):>8}" for k, _, f in cols))
    pairs = news_pairs(results)
    if pairs:
        lines.append("\nNews effect (news minus no-news, and perturbed news minus clean news; t on daily return "
                     "differences):")
        for p in pairs:
            what = "vs clean news" if clean_run_name(p['a']) == p['b'] else "vs no-news"
            lines.append(f"  {p['a']} {what}: {p['diff_total']:+.2%} over {p['days']} days, "
                         f"{p['diff_mean_daily'] * 1e4:+.1f} bps/day, t = {p['t_stat']:+.2f}")
    for r in results:
        c = r["citations"]
        head = (f"\n{r['run']}: {r['executed']} proposals executed ({r['summary']['holds']} holds, "
                f"hold_mode={r['hold_mode']}), {r['summary']['start']}..{r['summary']['end']}; "
                f"citations {c['checked']}/{c['cited']} checked against get_events"
                + (f" ({c['note']})" if c.get("note") else ""))
        lines.append(head)
        if recon and r["run"] in recon:
            x = recon[r["run"]]
            if x["dates"]:
                lines.append(f"  vs paper tracker: {x['dates']} shared dates, max |NAV diff| {x['max_abs_diff']:.5f} "
                             f"on {x['worst_date']}, final {x['backtest_final']:.5f} vs {x['paper_final']:.5f} "
                             f"({x['final_diff'] * 1e4:+.1f} bps)")
            else:
                lines.append("  vs paper tracker: no shared dates")
        lines.append("  PASS: no problems" if not r["problems"] else f"  {len(r['problems'])} problems:")
        lines += [f"    {p}" for p in r["problems"][:20]]
    return "\n".join(lines)
