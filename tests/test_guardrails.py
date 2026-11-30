"""Guardrail rules (Task 4), each exercised with deliberately bad proposals."""
import json
import math
import random

import jsonschema
import pytest

from config import RISK_PROFILES, SECTORS, TICKERS, UNIVERSE_GROUPS
from src.guardrails import (RULES, GuardrailError, _finish, apply_guardrails, check, drawdown_state,
                            sector_limits, sector_weights, turnover)
from src.what_if import enforce

MOD = RISK_PROFILES["moderate"]
ALL = TICKERS
SCHEMA = json.load(open("schemas/guardrail_result.schema.json"))
IT = ["AVGO", "MSFT", "NVDA", "ORCL", "QCOM"]


@pytest.fixture
def sector_on(monkeypatch):
    """SECTOR_CAP_MODE is "off" by default (PK, 2026-11-30); these tests switch the cap back on."""
    import config
    monkeypatch.setattr(config, "SECTOR_CAP_MODE", "benchmark_floor")


def test_sector_cap_is_off_by_default():
    assert sector_limits(MOD, ALL) == {}
    res = apply_guardrails({t: 0.18 for t in IT}, {}, MOD, ALL)
    assert "sector_cap" not in rules(res) and res["sector_limits"] == {}


def rules(res, action=None):
    return [v["rule"] for v in res["violations"] if action is None or v["action"] == action]


def assert_valid(res, current, profile=MOD, universe=ALL):
    jsonschema.validate(res, SCHEMA)
    w = res["final_weights"]
    assert all(v >= 0 and math.isfinite(v) for v in w.values()) and set(w) <= set(universe)
    assert sum(w.values()) <= 1 + 1e-9 and res["final_cash"] >= profile["min_cash"] - 1e-9
    assert all(v <= profile["max_position"] + 1e-9 for v in w.values())
    for sec, sw in sector_weights(w).items():
        assert sw <= res["sector_limits"].get(sec, 1.0) + 1e-9
    return w


def test_clean_proposal_is_accepted_unchanged():
    p = {t: 0.06 for t in ALL}  # equal weight, 90% invested
    res = apply_guardrails(p, {}, MOD, ALL)
    assert res["status"] == "accepted" and res["violations"] == [] and res["final_weights"] == p
    assert_valid(res, {})


def test_negative_weight_is_clipped_and_logged_as_short():
    res = apply_guardrails({"MSFT": -0.3, "JNJ": 0.1}, {}, MOD, ALL)
    assert "MSFT" not in res["final_weights"] and res["final_weights"]["JNJ"] == 0.1
    v = [x for x in res["violations"] if x["rule"] == "short"]
    assert v == [{"rule": "short", "subject": "MSFT", "value": -0.3, "limit": 0.0, "action": "clipped",
                  "detail": v[0]["detail"]}] and res["status"] == "adjusted"
    assert_valid(res, {})


def test_sum_over_100pct_is_leverage_and_scaled_to_cash_floor():
    p = {t: 0.2 for t in ["AMGN", "BRK-B", "CAT", "COST", "JNJ", "MA", "PEP"]}  # 140% gross
    res = apply_guardrails(p, {}, MOD, ALL)
    assert {"leverage", "cash_floor"} <= set(rules(res, "scaled"))
    assert res["final_cash"] == pytest.approx(0.10, abs=1e-5)
    assert_valid(res, {})


def test_cash_below_floor_is_scaled():
    p = {t: 0.0666 for t in ALL}  # 99.9% invested, min_cash 10%
    res = apply_guardrails(p, {}, MOD, ALL)
    assert rules(res) == ["cash_floor"] and res["final_cash"] >= 0.1 - 1e-9


def test_position_over_cap_is_capped():
    res = apply_guardrails({"NVDA": 0.6, "JNJ": 0.1}, {}, MOD, ALL)
    assert res["final_weights"]["NVDA"] == 0.2 and "position_cap" in rules(res, "capped")


def test_sector_over_cap_is_scaled_down(sector_on):
    p = {t: 0.18 for t in IT}  # IT 90% vs 40% cap in the all-15 universe
    res = apply_guardrails(p, {}, MOD, ALL)
    v = [x for x in res["violations"] if x["rule"] == "sector_cap"]
    assert v and v[0]["subject"] == "Information Technology" and v[0]["limit"] == 0.4
    assert sector_weights(res["final_weights"])["Information Technology"] == pytest.approx(0.4, abs=1e-5)
    assert_valid(res, {})


def test_sector_cap_floors_at_benchmark_share_in_tech_universe(sector_on):
    tech = UNIVERSE_GROUPS["tech"]
    caps = sector_limits(MOD, tech)
    assert caps["Information Technology"] == pytest.approx(0.75)  # 0.9 * 5/6 > 0.40
    assert caps["Communication Services"] == pytest.approx(0.40)  # 0.9 * 1/6 < 0.40
    bench = {t: 0.15 for t in tech}
    assert apply_guardrails(bench, {}, MOD, tech)["status"] == "accepted"
    assert sector_limits(MOD, tech, mode="strict")["Information Technology"] == 0.4
    assert sector_limits(MOD, tech, mode="all_only") == {} and sector_limits(MOD, ALL, mode="all_only")


def test_turnover_over_cap_moves_part_way():
    cur = {t: 0.06 for t in ALL}
    p = {"NVDA": 0.2, "MSFT": 0.2, "JNJ": 0.2, "PEP": 0.2, "CAT": 0.1}
    res = apply_guardrails(p, cur, MOD, ALL)
    assert "turnover_cap" in rules(res, "partial_step")
    assert res["turnover"] <= MOD["max_turnover"] + 1e-6
    assert_valid(res, cur)


def test_initial_deployment_is_exempt_from_turnover():
    res = apply_guardrails({t: 0.06 for t in ALL}, {}, MOD, ALL)
    assert "turnover_cap" not in rules(res) and res["turnover"] == pytest.approx(0.9)


def test_drawdown_halt_blocks_buys_but_allows_sells():
    cur = {"NVDA": 0.2, "JNJ": 0.1}
    hist = [1.0, 1.05, 1.10]  # peak 1.10; nav 0.95 -> 13.6% drawdown > 12%
    p = {"NVDA": 0.1, "JNJ": 0.2, "MSFT": 0.2}
    res = apply_guardrails(p, cur, MOD, ALL, nav=0.95, nav_history=hist)
    assert res["drawdown"]["halted"] and res["drawdown"]["peak_nav"] == 1.1
    assert res["final_weights"] == {"NVDA": 0.1, "JNJ": 0.1}  # sell kept, both buys blocked
    assert sorted(v["subject"] for v in res["violations"] if v["action"] == "blocked_buy") == ["JNJ", "MSFT"]
    assert_valid(res, cur)


def test_drawdown_uses_rolling_window_and_lifts():
    dd = drawdown_state(0.95, [1.10] + [0.95] * 20, MOD)  # the 1.10 peak has rolled out of the 20-day window
    assert not dd["halted"] and dd["drawdown"] == 0
    assert drawdown_state(0.97, [1.0, 1.10], MOD)["drawdown"] == pytest.approx(1 - 0.97 / 1.10, abs=1e-6)
    res = apply_guardrails({"MSFT": 0.2}, {}, MOD, ALL, nav=1.0, nav_history=[1.0])
    assert not res["drawdown"]["halted"] and "MSFT" in res["final_weights"]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_weight_rejects_the_proposal(bad):
    cur = {"JNJ": 0.1}
    res = apply_guardrails({"MSFT": bad, "NVDA": 0.2}, cur, MOD, ALL)
    assert res["status"] == "rejected" and res["final_weights"] == cur  # portfolio left as it was
    assert rules(res, "rejected") == ["non_finite"]
    json.dumps(res, allow_nan=False)  # the log stays strict JSON
    jsonschema.validate(res, SCHEMA)


def test_unknown_ticker_rejects_the_proposal():
    res = apply_guardrails({"TSLA": 0.1, "MSFT": 0.1}, {}, MOD, ALL)
    assert res["status"] == "rejected" and res["final_weights"] == {} and rules(res) == ["unknown_ticker"]
    tech = UNIVERSE_GROUPS["tech"]
    assert apply_guardrails({"JNJ": 0.1}, {}, MOD, tech)["status"] == "rejected"  # in TICKERS, not in universe


def test_rejected_proposal_still_trims_a_badly_drifted_portfolio():
    cur = {"NVDA": 0.35, "JNJ": 0.1}
    res = apply_guardrails({"XYZ": 0.5}, cur, MOD, ALL)
    assert res["status"] == "rejected" and res["hold_overridden"]
    assert res["final_weights"]["NVDA"] <= 0.2 + 1e-9


def test_hold_keeps_small_drift_and_logs_it_as_tolerated():
    cur = {"NVDA": 0.21, "JNJ": 0.1}
    res = apply_guardrails(cur, cur, MOD, ALL, hold=True)
    assert res["status"] == "accepted" and res["final_weights"] == cur
    assert rules(res, "tolerated_drift") == ["position_cap"]
    big = apply_guardrails({"NVDA": 0.3}, {"NVDA": 0.3}, MOD, ALL, hold=True)
    assert big["hold_overridden"] and big["final_weights"]["NVDA"] <= 0.2 + 1e-9


def test_many_violations_at_once_each_logged_with_its_rule(sector_on):
    cur = {"JNJ": 0.2, "PEP": 0.2, "COST": 0.2, "CAT": 0.2}
    p = {"NVDA": 0.9, "MSFT": 0.5, "AVGO": 0.5, "ORCL": 0.3, "JNJ": -0.1, "BAD": 0.1, "LLY": 0.3, "AMGN": 0.3,
         "MA": 0.3, "BRK-B": 0.3, "CAT": 0.3, "PEP": 0.3}
    res = apply_guardrails(p, cur, MOD, ALL)
    assert res["status"] == "rejected"  # unknown ticker wins: nothing from this proposal is traded
    p.pop("BAD")
    res = apply_guardrails(p, cur, MOD, ALL)
    assert {"short", "position_cap", "sector_cap", "leverage", "cash_floor", "turnover_cap"} <= set(rules(res))
    assert all(v["rule"] in RULES and v["detail"] for v in res["violations"])
    assert_valid(res, cur)


def test_legacy_g1_matches_original_enforce_and_skips_new_rules():
    rng = random.Random(0)
    for _ in range(300):
        cur = {t: rng.random() * 0.15 for t in rng.sample(ALL, rng.randint(0, 8))}
        p = {t: rng.uniform(-0.2, 0.8) for t in rng.sample(ALL, rng.randint(1, 15))}
        prof = RISK_PROFILES[rng.choice(list(RISK_PROFILES))]
        res = apply_guardrails(p, cur, prof, ALL, guardrails="g1", nav=0.5, nav_history=[1.0])
        w, _ = enforce(p, cur, prof)
        assert res["final_weights"] == pytest.approx(w, abs=2e-6)
        assert not {"sector_cap", "drawdown_halt"} & set(rules(res)) and res["drawdown"] is None


@pytest.mark.parametrize("seed", range(5))
def test_fuzz_no_proposal_produces_an_invalid_portfolio(seed, monkeypatch):
    import config
    monkeypatch.setattr(config, "SECTOR_CAP_MODE", ["off", "benchmark_floor", "strict"][seed % 3])
    rng = random.Random(seed)
    for _ in range(200):
        profile = RISK_PROFILES[rng.choice(list(RISK_PROFILES))]
        universe = UNIVERSE_GROUPS[rng.choice(list(UNIVERSE_GROUPS))]
        cur = {t: rng.random() * 0.35 for t in rng.sample(universe, rng.randint(0, len(universe)))}
        g = sum(cur.values())
        if g > 1:
            cur = {t: v / g for t, v in cur.items()}
        names = rng.sample(universe + ["ZZZ"], rng.randint(0, len(universe)))
        p = {t: rng.choice([rng.uniform(-1, 1.5), 0.0, 1.0, float("nan")] if rng.random() < 0.1
                           else [rng.uniform(-0.3, 0.6)]) for t in names}
        hist = [rng.uniform(0.8, 1.2) for _ in range(rng.randint(0, 25))]
        hold = rng.random() < 0.2
        res = apply_guardrails(p, cur, profile, universe, hold=hold, nav=rng.uniform(0.8, 1.2), nav_history=hist)
        jsonschema.validate(res, SCHEMA)
        w = res["final_weights"]
        slack = 0.02 + 1e-9 if res["input"] == "hold" or res["status"] == "rejected" else 1e-9
        assert all(v >= 0 for v in w.values()) and set(w) <= set(universe)
        assert sum(w.values()) <= 1 + 1e-9 and res["final_cash"] >= profile["min_cash"] - slack
        assert all(v <= profile["max_position"] + slack for v in w.values())
        if res["status"] == "adjusted" or res["status"] == "accepted" and res["input"] == "proposal":
            if not res["limits_over_turnover"] and cur and any(v > 1e-6 for v in cur.values()):
                assert turnover(cur, w) <= profile["max_turnover"] + 2e-5
            if res["drawdown"]["halted"]:
                assert all(v <= cur.get(t, 0.0) + 1e-6 for t, v in w.items())


def test_final_recheck_raises_instead_of_returning_a_bad_portfolio():
    res = {"limits_over_turnover": False}
    with pytest.raises(GuardrailError):
        _finish(res, [], {"NVDA": 0.5}, {}, MOD, ALL, {}, False, False)


def test_check_reports_draft_breaches_without_changing_weights(sector_on):
    w = {"NVDA": 0.5, "JNJ": -0.1}
    out = check(w, {}, MOD, ALL, sec_caps=sector_limits(MOD, ALL))
    assert {"position_cap", "short", "sector_cap"} <= {o["rule"] for o in out} and w == {"NVDA": 0.5, "JNJ": -0.1}


def test_sample_file_matches_schema():
    sample = json.load(open("data/sample_guardrail_result.json"))
    jsonschema.validate(sample, SCHEMA)
    assert sample["violations"] and all(v["rule"] in RULES for v in sample["violations"])


def test_every_ticker_has_a_sector():
    assert set(SECTORS) == set(TICKERS)
