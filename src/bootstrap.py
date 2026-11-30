"""Block-bootstrap confidence intervals for backtest returns and paired run differences.

Daily portfolio returns are autocorrelated (holds, slow rebalancing, overlapping news), so
plain i.i.d. resampling understates uncertainty. We use the circular moving-block bootstrap:
draw ceil(n / block) start points uniformly, take `block` consecutive days from each (wrapping
around the end), and cut the result to n days. For a paired comparison (news minus no-news,
agent minus baseline) BOTH series are resampled with the SAME indices, so the common market
move cancels and only the difference between the strategies is being tested.

Statistics on each resample: compounded total return, mean daily return, annualized Sharpe.
Intervals are percentile intervals; p-values are two-sided, from the share of resampled
differences on each side of zero (the usual bootstrap sign test, with the +1 correction).
Pure Python and seeded, so results reproduce exactly.
"""
from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Sequence

from config import BOOTSTRAP_BLOCK, BOOTSTRAP_SAMPLES, BOOTSTRAP_SEED

ANN = 252


def _total(r: Sequence[float]) -> float:
    out = 1.0
    for x in r:
        out *= 1 + x
    return out - 1


def _mean(r: Sequence[float]) -> float:
    return sum(r) / len(r) if r else 0.0


def _sharpe(r: Sequence[float]) -> float:
    if len(r) < 2:
        return 0.0
    m = _mean(r)
    sd = math.sqrt(sum((x - m) ** 2 for x in r) / (len(r) - 1))
    return m / sd * math.sqrt(ANN) if sd > 1e-15 else 0.0


STATS = {"total_return": _total, "mean_daily": _mean, "sharpe": _sharpe}


def block_indices(n: int, block: int, rng: random.Random) -> List[int]:
    block = max(1, min(block, n))
    out: List[int] = []
    while len(out) < n:
        s = rng.randrange(n)
        out.extend((s + k) % n for k in range(block))
    return out[:n]


def _percentile(sorted_x: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile of an already sorted list (q in [0, 1])."""
    if not sorted_x:
        return float("nan")
    pos = q * (len(sorted_x) - 1)
    lo = int(math.floor(pos)); hi = min(lo + 1, len(sorted_x) - 1)
    return sorted_x[lo] + (sorted_x[hi] - sorted_x[lo]) * (pos - lo)


def _interval(point: float, draws: List[float], level: float, p_value: bool) -> dict:
    draws.sort()
    a = (1 - level) / 2
    out = {"point": point, "lo": _percentile(draws, a), "hi": _percentile(draws, 1 - a)}
    if p_value:
        b = len(draws)
        below = sum(1 for d in draws if d <= 0)
        above = sum(1 for d in draws if d >= 0)
        out["p_value"] = min(1.0, 2 * (min(below, above) + 1) / (b + 1))
    return out


def bootstrap_ci(daily: Sequence[float], samples: int = BOOTSTRAP_SAMPLES, block: int = BOOTSTRAP_BLOCK,
                 level: float = 0.95, seed: int = BOOTSTRAP_SEED) -> dict:
    """CIs for one run's total return, mean daily return and Sharpe."""
    daily = list(daily)
    n = len(daily)
    if n < 2:
        raise ValueError("need at least 2 daily returns for a bootstrap")
    rng = random.Random(seed)
    draws: Dict[str, List[float]] = {k: [] for k in STATS}
    for _ in range(samples):
        idx = block_indices(n, block, rng)
        r = [daily[i] for i in idx]
        for k, f in STATS.items():
            draws[k].append(f(r))
    out = {k: _interval(f(daily), draws[k], level, p_value=False) for k, f in STATS.items()}
    return {"days": n, "samples": samples, "block": block, "level": level, **out}


def paired_bootstrap_ci(a: Sequence[float], b: Sequence[float], samples: int = BOOTSTRAP_SAMPLES,
                        block: int = BOOTSTRAP_BLOCK, level: float = 0.95, seed: int = BOOTSTRAP_SEED) -> dict:
    """CIs for a minus b on aligned daily returns: difference in compounded total return,
    mean daily difference and Sharpe difference, each with a two-sided bootstrap p-value."""
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("paired series must be aligned (same length)")
    n = len(a)
    if n < 2:
        raise ValueError("need at least 2 paired days for a bootstrap")
    rng = random.Random(seed)
    draws: Dict[str, List[float]] = {k: [] for k in STATS}
    for _ in range(samples):
        idx = block_indices(n, block, rng)
        ra, rb = [a[i] for i in idx], [b[i] for i in idx]
        for k, f in STATS.items():
            draws[k].append(f(ra) - f(rb))
    out = {k: _interval(f(a) - f(b), draws[k], level, p_value=True) for k, f in STATS.items()}
    return {"days": n, "samples": samples, "block": block, "level": level, **out}


def align(sa: dict, sb: dict, key_a: str = "daily", key_b: str = "daily") -> (List[str], List[float], List[float]):
    """Daily returns of two backtest summaries on the dates both have."""
    da, db_ = dict(zip(sa["dates"], sa[key_a])), dict(zip(sb["dates"], sb[key_b]))
    common = [d for d in sa["dates"] if d in db_]
    return common, [da[d] for d in common], [db_[d] for d in common]


def run_cis(result: dict, **kw) -> dict:
    """Per-run CIs: the run itself, and the run minus its equal-weight benchmark (excess)."""
    s = result["summary"]
    return {"run": result["run"], "own": bootstrap_ci(s["daily"], **kw),
            "excess": paired_bootstrap_ci(s["daily"], s["bench_daily"], **kw)}


def compare(a: dict, b: dict, **kw) -> Optional[dict]:
    """Paired CI of run a minus run b on shared dates (None if fewer than 2)."""
    dates, ra, rb = align(a["summary"], b["summary"])
    if len(dates) < 2:
        return None
    return {"a": a["run"], "b": b["run"], "start": dates[0], "end": dates[-1], **paired_bootstrap_ci(ra, rb, **kw)}


def _fmt(x: dict, pct: bool = True) -> str:
    f = (lambda v: f"{v:+.2%}") if pct else (lambda v: f"{v:+.2f}")
    s = f"{f(x['point'])} [{f(x['lo'])}, {f(x['hi'])}]"
    return s + (f" p={x['p_value']:.3f}" if "p_value" in x else "")


def format_cis(per_run: Sequence[dict], comparisons: Sequence[dict]) -> str:
    if not per_run and not comparisons:
        return ""
    any_ = (per_run or comparisons)[0]
    any_ = any_.get("own", any_)
    lines = [f"\nBootstrap {any_['level']:.0%} CIs (circular block bootstrap, block {any_['block']} sessions, "
             f"{any_['samples']} resamples; total return compounded):"]
    if per_run:
        w = max(len(r["run"]) for r in per_run)
        lines.append(f"  {'run':<{w}}  {'total return':>32}  {'Sharpe':>24}  {'excess vs equal weight':>40}")
        for r in per_run:
            lines.append(f"  {r['run']:<{w}}  {_fmt(r['own']['total_return']):>32}  "
                         f"{_fmt(r['own']['sharpe'], pct=False):>24}  {_fmt(r['excess']['total_return']):>40}")
    for c in comparisons:
        lines.append(f"  {c['a']} minus {c['b']} ({c['days']} days): total {_fmt(c['total_return'])}; "
                     f"mean daily {c['mean_daily']['point'] * 1e4:+.1f} bps "
                     f"[{c['mean_daily']['lo'] * 1e4:+.1f}, {c['mean_daily']['hi'] * 1e4:+.1f}] "
                     f"p={c['mean_daily']['p_value']:.3f}")
    return "\n".join(lines)
