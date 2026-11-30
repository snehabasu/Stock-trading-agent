"""News robustness tests (Task 5): corrupt the news the decision agent sees, on purpose.

If the agent's edge really comes from reading the news, these runs should do worse than the
clean news run (and look more like the no-news run). Each mode keeps the point-in-time
guarantee: it only rearranges or edits events that were already available at as_of, so no
article from the future can reach the prompt, and cited ids are still real, shown articles.

  shuffle     each event is moved to a different company (a seeded derangement of the tradable
              tickers, fresh every day) and its headline is rewritten to name that company; the
              events' ages are also permuted among themselves (still all in the past)
  contradict  positive <-> negative direction on every event (neutral stays neutral); headlines
              are left as written, so this tests reliance on the extracted direction label
  duplicate   every event appears DUPLICATE_COPIES times in a row (same article id)

"remove" is the no-news run (use_news=False) and "mask" is entity masking (H2); both live in
DecisionConfig already. Everything is seeded from (RANDOM_SEED, as_of), so a rerun shows the
model the same perturbed context and is served from the response cache.
"""
from __future__ import annotations

import random
import re
from typing import Dict, List, Sequence

from config import RANDOM_SEED, canonical_ticker
from src.masking import ALIASES, TICKER_SPELLINGS

PERTURBATIONS = ("shuffle", "contradict", "duplicate")
DUPLICATE_COPIES = 2
FLIP = {"positive": "negative", "negative": "positive"}


def day_rng(as_of: str, mode: str, seed: int = RANDOM_SEED) -> random.Random:
    return random.Random(f"{seed}:{mode}:{as_of}")


def derangement(tickers: Sequence[str], rng: random.Random) -> Dict[str, str]:
    """Seeded permutation with no fixed points (identity when fewer than two tickers)."""
    src = sorted(set(tickers))
    if len(src) < 2:
        return {t: t for t in src}
    while True:
        dst = src[:]
        rng.shuffle(dst)
        if all(a != b for a, b in zip(src, dst)):
            return dict(zip(src, dst))


def display_name(ticker: str) -> str:
    names = ALIASES.get(ticker, {}).get("names", [])
    return names[0] if names else ticker


def rename_companies(text: str, perm: Dict[str, str]) -> str:
    """Replace every alias of a permuted ticker (name, ticker spelling, executive, brand) with the
    name of the company it was moved to, in one pass so replacements never chain."""
    if not text:
        return text
    rep = {}
    for t, target in perm.items():
        a = ALIASES.get(t, {})
        aliases = a.get("names", []) + a.get("people", []) + a.get("brands", [])
        for alias in aliases + [x.upper() for x in a.get("names", []) + a.get("brands", [])]:
            rep.setdefault(alias, display_name(target))
        for spelling in TICKER_SPELLINGS.get(t, [t]):
            rep.setdefault(spelling, target)
    if not rep:
        return text
    pattern = re.compile(r"(?<![\w&])(" + "|".join(re.escape(k) for k in sorted(rep, key=len, reverse=True))
                         + r")(?![\w&])")
    return pattern.sub(lambda m: rep[m.group(1)], text)


def perturb_events(events: List[dict], mode: str, tickers: Sequence[str], as_of: str,
                   seed: int = RANDOM_SEED, copies: int = DUPLICATE_COPIES) -> List[dict]:
    """events: rows from DecisionAgent.events (true tickers, before masking). Returns new dicts;
    the input list is not modified. tickers: the companies the agent can trade that day."""
    if mode in (None, "none"):
        return events
    if mode not in PERTURBATIONS:
        raise ValueError(f"unknown news perturbation {mode!r}; expected one of {PERTURBATIONS}")
    out = [dict(e) for e in events]
    if mode == "contradict":
        for e in out:
            e["direction"] = FLIP.get(e["direction"], e["direction"])
        return out
    if mode == "duplicate":
        return [dict(e) for e in out for _ in range(copies)]
    rng = day_rng(as_of, mode, seed)
    perm = derangement([canonical_ticker(t) for t in tickers], rng)
    ages = [e["available_at"] for e in out]
    rng.shuffle(ages)
    for e, avail in zip(out, ages):
        t = canonical_ticker(e["ticker"])
        e["ticker"] = perm.get(t, t)
        e["headline"] = rename_companies(e["headline"], perm)
        e["available_at"] = avail
    out.sort(key=lambda e: (e["available_at"], e["confidence"]), reverse=True)
    return out
