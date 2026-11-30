"""Deterministic risk guardrails (Task 4). Plain code, no LLM.

`apply_guardrails` takes the agent's proposed target weights and returns a GuardrailResult: the
final portfolio, whether the proposal was accepted, adjusted or rejected, and one structured
record per violation naming the rule it broke. Those records, one GuardrailResult per decision,
are the H3 dataset (schemas/guardrail_result.schema.json, exported to data/guardrails/<run>.jsonl).

Rules, checked in this order:
  non_finite      a weight is NaN or infinite                          -> reject (REJECT_RULES)
  unknown_ticker  a ticker outside the run's universe                  -> reject (REJECT_RULES)
  short           negative weight (no shorting)                        -> clip to 0
  position_cap    weight above max_position                            -> cap
  sector_cap      sector weight above its cap (SECTOR_CAP_MODE)        -> scale the sector down
  leverage        weights sum above 100% (no leverage)                 -> scale (with cash_floor)
  cash_floor      cash below min_cash                                  -> scale gross exposure
  drawdown_halt   rolling drawdown beyond max_drawdown                 -> block every buy, sells allowed
  turnover_cap    one-way turnover above max_turnover (the first buy-in -> move part of the way to target
                  from all cash is exempt)                                (limits beat turnover if a
                                                                           drifted portfolio forces it)
A rejected proposal leaves the portfolio as it was (trimmed only if it drifted past the hold band).
After projection the final weights are re-checked against every rule; a breach raises GuardrailError,
so no proposal can produce an invalid portfolio.

guardrails="g1" reproduces the original enforce() exactly (no sector cap, drawdown halt or reject),
so decide-v1..v3 runs replay unchanged; "g2" applies every rule.
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional

import config
from config import DRAWDOWN_WINDOW, REJECT_RULES, SECTORS, TICKERS

EPS = 1e-6
TURNOVER_TOL = 2e-5  # rounding weights down to 1e-6 can add a few 1e-6 of turnover across 15 names
DRIFT_BAND = 0.02  # a hold may keep weights that drifted up to 2 points past a limit
RULES = ("non_finite", "unknown_ticker", "short", "position_cap", "sector_cap", "leverage", "cash_floor",
         "drawdown_halt", "turnover_cap")
GUARDRAIL_VERSIONS = ("g1", "g2")


class GuardrailError(RuntimeError):
    """The projected portfolio still breaks a rule. Should be impossible; never silently ignored."""


def initial_deployment(current: Dict[str, float]) -> bool:
    return not any(w > EPS for w in current.values())


def turnover(current: Dict[str, float], target: Dict[str, float]) -> float:
    names = set(current) | set(target)
    d_stock = sum(abs(target.get(t, 0.0) - current.get(t, 0.0)) for t in names)
    d_cash = abs((1 - sum(target.values())) - (1 - sum(current.values())))
    return (d_stock + d_cash) / 2


def sector_limits(profile: dict, universe: Iterable[str], mode: Optional[str] = None,
                  sectors: Dict[str, str] = SECTORS) -> Dict[str, float]:
    """Effective cap per sector present in the universe ({} when no sector cap applies).
    mode defaults to config.SECTOR_CAP_MODE, read at call time."""
    universe = list(universe)
    mode = mode or config.SECTOR_CAP_MODE
    if mode == "off" or "sector_cap" not in profile or not universe:
        return {}
    if mode == "all_only" and sorted(universe) != sorted(TICKERS):
        return {}
    gross, n, out = 1 - profile["min_cash"], len(universe), {}
    for sec in sorted({sectors[t] for t in universe}):
        cap = profile["sector_cap"]
        if mode == "benchmark_floor":
            cap = max(cap, gross * sum(sectors[t] == sec for t in universe) / n)
        out[sec] = round(cap, 6)
    return out


def sector_weights(w: Dict[str, float], sectors: Dict[str, str] = SECTORS) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for t, v in w.items():
        if t in sectors:
            out[sectors[t]] = out.get(sectors[t], 0.0) + v
    return out


def drawdown_state(nav: float, nav_history: Iterable[float], profile: dict, window: int = DRAWDOWN_WINDOW) -> dict:
    """Drawdown of today's NAV from the peak of the last `window` decision NAVs (oldest first) and today's."""
    hist = [float(x) for x in nav_history][-window:] if window else [float(x) for x in nav_history]
    peak = max(hist + [nav])
    dd = 1 - nav / peak if peak > 0 else 0.0
    limit = profile.get("max_drawdown")
    return {"nav": round(nav, 6), "peak_nav": round(peak, 6), "drawdown": round(dd, 6), "limit": limit,
            "halted": limit is not None and dd > limit + EPS}


def floor6(w: Dict[str, float]) -> Dict[str, float]:
    """Round weights DOWN to 1e-6 so rounding never pushes a position, sector or gross exposure over a limit."""
    return {t: math.floor(v * 1e6) / 1e6 for t, v in sorted(w.items()) if v > 1e-6}


def _num(v):
    return round(v, 6) if isinstance(v, (int, float)) and math.isfinite(v) else str(v)


def _v(rule, subject, value, limit, action, detail) -> dict:
    return {"rule": rule, "subject": subject, "value": _num(value), "limit": _num(limit) if limit is not None else None,
            "action": action, "detail": detail}


def check(w: Dict[str, float], current: Dict[str, float], profile: dict, universe: Iterable[str], *,
          sec_caps: Optional[Dict[str, float]] = None, halted: bool = False, slack: float = 0.0,
          check_turnover: bool = True) -> List[dict]:
    """Every rule `w` breaks, without changing anything (used on drafts and to verify final weights).
    `slack` widens position, sector and cash limits (the hold drift band)."""
    universe, out = set(universe), []
    for t, v in sorted(w.items(), key=lambda kv: kv[0]):
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            out.append(_v("non_finite", t, v, None, "none", f"{t}: weight {v} is not a finite number"))
            continue
        if t not in universe:
            out.append(_v("unknown_ticker", t, v, None, "none", f"{t}: not in the run's universe"))
        if v < -EPS:
            out.append(_v("short", t, v, 0.0, "none", f"{t}: negative weight {v:.4f} (no shorting)"))
        if v > profile["max_position"] + slack + EPS:
            out.append(_v("position_cap", t, v, profile["max_position"], "none",
                          f"{t}: weight {v:.4f} exceeds max_position {profile['max_position']:.2f}"))
    if any(o["rule"] == "non_finite" for o in out):
        return out
    for sec, sw in sorted(sector_weights(w).items()):
        cap = (sec_caps or {}).get(sec)
        if cap is not None and sw > cap + slack + EPS:
            out.append(_v("sector_cap", sec, sw, cap, "none", f"{sec}: weight {sw:.4f} exceeds sector cap {cap:.2f}"))
    gross = sum(w.values())
    if gross > 1 + EPS:
        out.append(_v("leverage", "portfolio", gross, 1.0, "none", f"weights sum to {gross:.4f} > 1 (no leverage)"))
    if 1 - gross < profile["min_cash"] - slack - EPS:
        out.append(_v("cash_floor", "cash", 1 - gross, profile["min_cash"], "none",
                      f"cash {1 - gross:.4f} below min_cash {profile['min_cash']:.2f}"))
    if halted:
        for t, v in sorted(w.items()):
            if v > current.get(t, 0.0) + EPS:
                out.append(_v("drawdown_halt", t, v, current.get(t, 0.0), "none",
                              f"{t}: buy to {v:.4f} while the drawdown halt is active"))
    to = turnover(current, w)
    if check_turnover and to > profile["max_turnover"] + TURNOVER_TOL and not initial_deployment(current):
        out.append(_v("turnover_cap", "portfolio", to, profile["max_turnover"], "none",
                      f"turnover {to:.4f} exceeds max_turnover {profile['max_turnover']:.2f}"))
    return out


def out_of_band(weights: Dict[str, float], profile: dict, sec_caps: Optional[Dict[str, float]] = None) -> bool:
    if (any(w > profile["max_position"] + DRIFT_BAND for w in weights.values())
            or 1 - sum(weights.values()) < profile["min_cash"] - DRIFT_BAND):
        return True
    return any(sw > sec_caps[s] + DRIFT_BAND for s, sw in sector_weights(weights).items() if s in (sec_caps or {}))


def _scale_sectors(w, sec_caps):
    hits = []
    for sec, sw in sorted(sector_weights(w).items()):
        cap = sec_caps.get(sec)
        if cap is not None and sw > cap + EPS:
            k = cap / sw
            w = {t: (v * k if SECTORS.get(t) == sec else v) for t, v in w.items()}
            hits.append((sec, sw, cap))
    return w, hits


def apply_guardrails(proposed: Dict[str, float], current: Dict[str, float], profile: dict,
                     universe: Iterable[str], *, hold: bool = False, nav: float = 1.0,
                     nav_history: Iterable[float] = (), guardrails: str = "g2",
                     sector_mode: Optional[str] = None) -> dict:
    """Adjust or reject one proposal. Returns a GuardrailResult (see module docstring)."""
    if guardrails not in GUARDRAIL_VERSIONS:
        raise ValueError(f"unknown guardrails version {guardrails!r}")
    universe = list(universe)
    full = guardrails == "g2"
    sec_caps = sector_limits(profile, universe, sector_mode) if full else {}
    dd = drawdown_state(nav, nav_history, profile) if full else None
    halted = bool(dd and dd["halted"])
    current = {t: float(v) for t, v in current.items()}
    viol: List[dict] = []
    res = {"guardrails": guardrails, "input": "hold" if hold else "proposal",
           "proposed_weights": {t: _num(v) for t, v in sorted(proposed.items())},
           "sector_limits": sec_caps, "drawdown": dd, "hold_overridden": False, "limits_over_turnover": False}

    rejected = False
    if not hold and full:
        for t, v in sorted(proposed.items()):
            bad = None
            if not isinstance(v, (int, float)) or not math.isfinite(v):
                bad = _v("non_finite", t, v, None, "", f"{t}: weight {v} is not a finite number")
            elif t not in universe:
                bad = _v("unknown_ticker", t, v, None, "", f"{t}: not in the run's universe")
            if bad:
                bad["action"] = "rejected" if bad["rule"] in REJECT_RULES else "dropped"
                viol.append(bad)
        rejected = any(x["action"] == "rejected" for x in viol)
        proposed = {t: v for t, v in proposed.items()
                    if isinstance(v, (int, float)) and math.isfinite(v) and t in universe}

    if hold or rejected:
        # keep the current portfolio; trim it only if it drifted past the tolerance band
        if not out_of_band(current, profile, sec_caps):
            final = dict(current)
            for b in check(current, current, profile, universe, sec_caps=sec_caps, check_turnover=False):
                b["action"] = "tolerated_drift"
                viol.append(b)
            return _finish(res, viol, final, current, profile, universe, sec_caps, halted, rejected, slack=DRIFT_BAND)
        res["hold_overridden"] = True
        proposed = dict(current)

    w = {t: float(v) for t, v in proposed.items()}
    for t, v in sorted(w.items()):
        if v < 0:
            viol.append(_v("short", t, v, 0.0, "clipped", f"{t}: negative weight {v:.4f} clipped to 0 (no shorting)"))
    w = {t: max(0.0, v) for t, v in w.items()}
    cap = profile["max_position"]
    for t, v in sorted(w.items()):
        if v > cap + EPS:
            viol.append(_v("position_cap", t, v, cap, "capped", f"{t}: weight {v:.4f} capped at max_position {cap:.2f}"))
    w = {t: min(v, cap) for t, v in w.items()}
    if sec_caps:
        w, hits = _scale_sectors(w, sec_caps)
        viol += [_v("sector_cap", s, sw, c, "scaled", f"{s}: weight {sw:.4f} scaled to sector cap {c:.2f}")
                 for s, sw, c in hits]
    gross_cap = 1 - profile["min_cash"]
    g = sum(w.values())
    if g > 1 + EPS:
        viol.append(_v("leverage", "portfolio", g, 1.0, "scaled", f"weights sum to {g:.4f} > 1, scaled down (no leverage)"))
    if g > gross_cap + EPS:
        viol.append(_v("cash_floor", "cash", 1 - g, profile["min_cash"], "scaled",
                       f"cash {1 - g:.4f} below min_cash {profile['min_cash']:.2f}, gross scaled to {gross_cap:.2f}"))
        w = {t: v * gross_cap / g for t, v in w.items()}
    if halted:
        for t, v in sorted(w.items()):
            if v > current.get(t, 0.0) + EPS:
                viol.append(_v("drawdown_halt", t, v, current.get(t, 0.0), "blocked_buy",
                               f"{t}: buy to {v:.4f} blocked, drawdown {dd['drawdown']:.2%} beyond {dd['limit']:.0%}"))
        w = {t: min(v, current.get(t, 0.0)) for t, v in w.items()}
    to = turnover(current, w)
    if to > profile["max_turnover"] + EPS and not initial_deployment(current):
        alpha = profile["max_turnover"] / to
        viol.append(_v("turnover_cap", "portfolio", to, profile["max_turnover"], "partial_step",
                       f"turnover {to:.4f} above max_turnover {profile['max_turnover']:.2f}: moved {alpha:.0%} of the way"))
        names = set(current) | set(w)
        w = {t: current.get(t, 0.0) + alpha * (w.get(t, 0.0) - current.get(t, 0.0)) for t in names}
        clamped = {t: min(max(v, 0.0), cap) for t, v in w.items()}
        res["limits_over_turnover"] = any(abs(clamped[t] - w[t]) > EPS for t in w)
        w = clamped
        # position, sector and cash limits take priority over turnover if a drifted portfolio forces a choice
        if sec_caps:
            w, hits = _scale_sectors(w, sec_caps)
            res["limits_over_turnover"] |= bool(hits)
        if sum(w.values()) > gross_cap + EPS:
            w = {t: v * gross_cap / sum(w.values()) for t, v in w.items()}
            res["limits_over_turnover"] = True
    # round DOWN so rounding can never push a position, sector, gross exposure or turnover over a limit
    final = {t: math.floor(v * 1e6) / 1e6 for t, v in w.items() if v > 1e-6}
    return _finish(res, viol, final, current, profile, universe, sec_caps, halted, rejected)


def _finish(res, viol, final, current, profile, universe, sec_caps, halted, rejected, slack=0.0):
    breaches = check(final, current, profile, universe, sec_caps=sec_caps, halted=halted and slack == 0.0,
                     slack=slack, check_turnover=slack == 0.0 and not res["limits_over_turnover"])
    if breaches:
        raise GuardrailError("guardrails left an invalid portfolio: " + "; ".join(b["detail"] for b in breaches))
    res.update({"status": "rejected" if rejected else
                "adjusted" if any(v["action"] != "tolerated_drift" for v in viol) else "accepted",
                "final_weights": floor6(final),
                "final_cash": round(1 - sum(floor6(final).values()), 6),
                "turnover": round(turnover(current, final), 6),
                "violations": viol, "valid": True})
    return res
