"""Non-LLM baselines, written as ordinary Proposals so the backtester scores them exactly like
the agent (same execution at the open, same 5 bps cost, same checks, same CSV).

  spy        buy-and-hold SPY: 100% SPY at the first open, then hold. The market reference.
  momentum   equal weight in the universe, tilted by trailing 20-session return rank,
             rebalanced every 5 sessions. "Does the LLM beat a mechanical price signal?"
  sentiment  equal weight, tilted by a dictionary (word-list) tone score of the same news window
             the agent sees (last 3 days via get_news), rebalanced daily. "Does the LLM read news
             better than counting positive and negative words?"
  mcap       market-cap weighted in the universe (a capped index fund), rebalanced every 21
             sessions and left to drift with prices in between. "Does the LLM beat the index?"

Point in time: momentum uses only bars stamped before as_of (market_features.load_bars); sentiment
uses only get_news(db, ticker, as_of), which excludes articles published at or after as_of and
known later edits. mcap uses share counts from SEC filings accepted before as_of's date and the
last close before as_of (src/market_caps.py). No LLM is called.

Mandate (momentum, sentiment, mcap): the same as decide-v2/v3. Start from equal weight (1 - min_cash)/N,
tilt by the cross-sectional rank of the signal (z in [-1, 1]; ties share a rank, so no signal means
equal weight), weight_i = base * (1 + BASELINE_TILT * z_i), cap at max_position and hand the excess
to uncapped names pro rata (cash if all are capped). Long-only. max_turnover is not enforced; the
backtester reports traded per day so the comparison stays honest.

Run names: <universe>-baseline-<name>-<profile> (e.g. tech-baseline-momentum-moderate) and
spy-baseline-buyhold; the backtester reads the universe from the first part (spy -> ["SPY"]).
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from config import (BASELINE_TILT, BENCHMARK_TICKERS, MCAP_REBALANCE_EVERY, MOMENTUM_LOOKBACK_BARS,
                    MOMENTUM_REBALANCE_EVERY, RISK_PROFILES, SENTIMENT_LOOKBACK_DAYS, SENTIMENT_REBALANCE_EVERY, UNIVERSE_GROUPS)
from src.market_features import load_bars, trading_days
from src.point_in_time import get_news

BASELINES = ("spy", "momentum", "sentiment", "mcap")

# Compact finance tone lists in the spirit of Loughran-McDonald (2011): words with a clear sign in
# financial news. Stems are matched as word prefixes ("upgrad" hits upgrade/upgraded/upgrades).
# Deliberately small and fixed; swap in the full LM master dictionary by replacing these sets.
POSITIVE = {
    "beat", "beats", "surpass", "exceed", "outperform", "upgrad", "raise", "raised", "raises", "boost",
    "record", "strong", "stronger", "strength", "gain", "gains", "growth", "grow", "grew", "rally",
    "rallies", "surge", "soar", "jump", "climb", "rise", "rises", "rose", "profit", "profitable",
    "improv", "upside", "bullish", "optimis", "momentum", "accelerat", "expand", "expansion", "win",
    "wins", "won", "award", "approv", "breakthrough", "partnership", "buyback", "repurchase",
    "robust", "solid", "favorable", "positive", "success", "launch", "tops", "higher", "overweight",
    "gained", "rising", "jumps", "jumped", "wins", "beating", "raising", "grows", "boosts",
}
NEGATIVE = {
    "miss", "misses", "missed", "downgrad", "cut", "cuts", "lower", "lowered", "weak", "weaker",
    "weakness", "loss", "losses", "decline", "declin", "drop", "drops", "fell", "fall", "falls",
    "plunge", "slump", "tumble", "sink", "slid", "slide", "lawsuit", "sue", "sued", "probe",
    "investigat", "fined", "penalt", "recall", "delay", "halt", "layoff", "restructur",
    "warn", "warning", "bearish", "pessimis", "concern", "risk", "risks", "uncertain", "headwind",
    "pressure", "slowdown", "slow", "underperform", "underweight", "sell", "selloff", "negative",
    "default", "fraud", "violat", "bans", "banned", "tariff", "shortfall", "disappoint", "fail", "failed",
    "fails", "falling", "dropped", "sinks", "sank", "cutting", "warns", "losing", "lost",
}
_WORD = re.compile(r"[a-z]+")


def _stem_match(word: str, lexicon) -> bool:
    return word in lexicon or any(len(s) >= 5 and word.startswith(s) for s in lexicon)


def tone(text: str) -> Optional[float]:
    """(pos - neg) / (pos + neg) over the words of text; None when no tone word appears."""
    pos = neg = 0
    for w in _WORD.findall((text or "").lower()):
        if _stem_match(w, POSITIVE):
            pos += 1
        elif _stem_match(w, NEGATIVE):
            neg += 1
    return (pos - neg) / (pos + neg) if pos + neg else None


# ---------- weights ----------
def rank_z(scores: Dict[str, Optional[float]]) -> Dict[str, float]:
    """Cross-sectional rank mapped to [-1, 1]; ties share the average rank; None -> 0 (neutral)."""
    known = {t: s for t, s in scores.items() if s is not None}
    out = {t: 0.0 for t in scores}
    if len(known) < 2:
        return out
    ordered = sorted(known, key=lambda t: known[t])
    ranks, i = {}, 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and known[ordered[j + 1]] == known[ordered[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[ordered[k]] = (i + j) / 2
        i = j + 1
    n = len(ordered)
    for t, r in ranks.items():
        out[t] = 2 * r / (n - 1) - 1
    return out


def tilt_weights(z: Dict[str, float], invest: float, cap: float, tilt: float = BASELINE_TILT) -> Dict[str, float]:
    """Equal weight invest/N tilted by z, floored at 0, capped at `cap` (excess redistributed)."""
    names = sorted(z)
    base = invest / len(names)
    return cap_weights({t: max(0.0, base * (1 + tilt * z[t])) for t in names}, invest, cap)


def cap_weights(raw: Dict[str, float], invest: float, cap: float) -> Dict[str, float]:
    """Scale non-negative raw weights to sum to `invest`, cap each at `cap` and hand the excess to
    uncapped names pro rata (cash if all are capped). All-zero raw weights mean equal weight."""
    names = sorted(raw)
    base = invest / len(names)
    total = sum(raw.values())
    w = {t: v * invest / total for t, v in raw.items()} if total else {t: base for t in names}
    capped = set()
    for _ in range(len(names)):
        over = {t: v - cap for t, v in w.items() if v > cap + 1e-12}
        if not over:
            break
        for t in over:
            w[t] = cap; capped.add(t)
        free = [t for t in names if t not in capped and w[t] > 0]
        excess = sum(over.values())
        room = sum(w[t] for t in free)
        if not free or room <= 0:
            break  # everything capped: the excess stays in cash
        for t in free:
            w[t] += excess * w[t] / room
    return {t: round(v, 10) for t, v in w.items() if v > 1e-10}


# ---------- signals ----------
def momentum_scores(db, universe: Sequence[str], as_of: str, lookback: int = MOMENTUM_LOOKBACK_BARS) -> Dict[str, Optional[float]]:
    bars = load_bars(db, universe, as_of, lookback + 1)
    out = {}
    for t in universe:
        b = bars[t]
        out[t] = (b[-1]["close"] / b[0]["close"] - 1) if len(b) == lookback + 1 and b[0]["close"] else None
    return out


def _visible_at(item: dict) -> str:
    u = item.get("updated_at")
    return u if u and u > item["published_at"] else item["published_at"]


def sentiment_scores(db, universe: Sequence[str], as_of: str, lookback_days: int = SENTIMENT_LOOKBACK_DAYS):
    """Mean article tone per ticker over news that became visible in [as_of - lookback, as_of).
    Returns (scores, article ids used); a ticker with no scored article scores 0 (no news = neutral)."""
    t0 = datetime.fromisoformat(as_of.replace("Z", "+00:00")).astimezone(timezone.utc)
    since = (t0 - timedelta(days=lookback_days)).isoformat().replace("+00:00", "Z")
    scores, used = {}, []
    for t in universe:
        vals = []
        for item in get_news(db, t, as_of):
            if _visible_at(item) < since:
                continue
            s = tone(f"{item['headline']}. {item.get('summary') or ''}")
            if s is not None:
                vals.append(s); used.append(item["id"])
        scores[t] = sum(vals) / len(vals) if vals else 0.0
    return scores, sorted(set(used))


# ---------- proposals ----------
def _tradable(db, tickers: Sequence[str], as_of: str) -> List[str]:
    """Tickers with at least one bar before as_of (a name with no prices gets no weight)."""
    have = load_bars(db, tickers, as_of, 1)
    return [t for t in tickers if have[t]] or list(tickers)


def run_name(name: str, universe: str = "all", profile: str = "moderate") -> str:
    if name == "spy":
        return "spy-baseline-buyhold"
    return f"{universe}-baseline-{name}-{profile}"


def _proposal(run, as_of, weights, hold, rationale):
    weights = {t: w for t, w in sorted(weights.items()) if w > 0}
    return {"as_of": as_of, "run": run, "hold": hold, "weights": weights,
            "cash": round(max(0.0, 1 - sum(weights.values())), 10), "rationale": rationale, "cited_article_ids": []}


def mcap_weights(db, universe: Sequence[str], as_of: str, invest: float, cap: float, shares=None, splits=None):
    """(weights, caps) for the capped market-cap portfolio; names without a known cap get no weight."""
    from src.market_caps import caps_at
    caps = caps_at(db, universe, as_of, shares, splits)
    known = {t: c["cap"] for t, c in caps.items() if c}
    if not known:
        raise ValueError(f"no market caps known at {as_of}: no share counts filed before then, or no bars")
    return cap_weights(known, invest, cap), caps


def generate(db, name: str, start: str, end: str, universe: str = "all", profile: str = "moderate",
             spy_weight: float = 1.0, shares=None, splits=None) -> List[dict]:
    """One Proposal per session in [start, end] (as_of = session date 00:00Z, like the agent)."""
    if name not in BASELINES:
        raise ValueError(f"baseline must be one of {BASELINES}")
    run = run_name(name, universe, profile)
    risk = RISK_PROFILES[profile]
    tickers = list(BENCHMARK_TICKERS[:1]) if name == "spy" else list(UNIVERSE_GROUPS[universe])
    days = trading_days(db, start, end)
    if not days:
        raise ValueError(f"no sessions with bars in {start}..{end}")
    if name == "spy":
        have = load_bars(db, tickers, f"{days[-1]}T23:59:59Z", 1)[tickers[0]]
        if not have:
            raise ValueError(f"no {tickers[0]} bars in the database; run `python -m src.cli backfill --bars-only`")
    if name == "mcap" and shares is None:
        from src.market_caps import load_shares, load_splits
        shares = load_shares()
        splits = load_splits() if splits is None else splits
    every = {"spy": len(days) + 1, "momentum": MOMENTUM_REBALANCE_EVERY,
             "sentiment": SENTIMENT_REBALANCE_EVERY, "mcap": MCAP_REBALANCE_EVERY}[name]
    out, current = [], {}
    for i, d in enumerate(days):
        as_of = f"{d}T00:00:00Z"
        if i % every:
            out.append(_proposal(run, as_of, current, True, f"{name} baseline: hold between rebalances"))
            continue
        if name == "spy":
            current = {tickers[0]: spy_weight}
            why = f"buy and hold {tickers[0]}"
        elif name == "momentum":
            sc = momentum_scores(db, _tradable(db, tickers, as_of), as_of)
            current = tilt_weights(rank_z(sc), 1 - risk["min_cash"], risk["max_position"])
            known = {t: v for t, v in sc.items() if v is not None}
            why = (f"momentum {MOMENTUM_LOOKBACK_BARS}d rank tilt; top "
                   + ", ".join(sorted(known, key=known.get, reverse=True)[:3]) if known else "momentum: no history, equal weight")
        elif name == "mcap":
            current, caps = mcap_weights(db, _tradable(db, tickers, as_of), as_of, 1 - risk["min_cash"],
                                         risk["max_position"], shares, splits or {})
            missing = sorted(t for t in tickers if not caps.get(t))
            top = sorted((t for t in caps if caps[t]), key=lambda t: caps[t]["cap"], reverse=True)[:3]
            why = (f"market-cap weights capped at {risk['max_position']:.0%}; largest "
                   + ", ".join(f"{t} ${caps[t]['cap'] / 1e9:,.0f}B" for t in top)
                   + (f"; no cap known for {', '.join(missing)}" if missing else ""))
        else:
            sc, used = sentiment_scores(db, _tradable(db, tickers, as_of), as_of)
            current = tilt_weights(rank_z(sc), 1 - risk["min_cash"], risk["max_position"])
            why = f"dictionary tone tilt over {len(used)} articles from the last {SENTIMENT_LOOKBACK_DAYS} days"
        out.append(_proposal(run, as_of, current, False, why))
    return out


def write_jsonl(proposals: Sequence[dict], path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(p, sort_keys=False) + "\n" for p in proposals))
    return path
