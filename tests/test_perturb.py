import json
from dataclasses import replace

import pytest

from src.decision_agent import DecisionAgent, DecisionConfig, run_decisions
from src.decision_audit import audit_run
from src.evaluate_runs import evaluate, format_evaluation
from src.backtester import clean_run_name, news_pairs
from src.perturb import day_rng, derangement, perturb_events, rename_companies
from tests.fake_llm import FakeGemini
from tests.test_decision_agent import db, llm  # noqa: F401  (pytest fixture)

DAY2 = "2026-08-04T00:00:00Z"
EVENTS = [
    {"article_id": "a", "ticker": "MSFT", "event_type": "earnings", "direction": "positive", "horizon": "short_term",
     "confidence": 0.9, "available_at": "2026-08-03T20:00:00Z", "headline": "Microsoft beats; Satya Nadella upbeat"},
    {"article_id": "b", "ticker": "NVDA", "event_type": "analyst_action", "direction": "negative",
     "horizon": "short_term", "confidence": 0.8, "available_at": "2026-08-02T20:00:00Z",
     "headline": "NVDA downgraded as Microsoft trims orders"},
    {"article_id": "c", "ticker": "WFC", "event_type": "other", "direction": "neutral", "horizon": "short_term",
     "confidence": 0.7, "available_at": "2026-08-01T20:00:00Z", "headline": "Wells Fargo holds meeting"},
]
TRADABLE = ["MSFT", "NVDA", "WFC"]


def context_of(request):
    return json.loads(request.full_prompt().split("CONTEXT:\n", 1)[1].split("\n\nDRAFT:", 1)[0]
                      .split("\n\nYour previous", 1)[0])


def test_derangement_has_no_fixed_points_and_is_seeded():
    for day in ["2026-08-03", "2026-08-04", "2026-09-30"]:
        p = derangement(TRADABLE, day_rng(day, "shuffle"))
        assert sorted(p.values()) == sorted(TRADABLE) and all(k != v for k, v in p.items())
        assert p == derangement(TRADABLE, day_rng(day, "shuffle"))
    assert derangement(["MSFT"], day_rng("x", "shuffle")) == {"MSFT": "MSFT"}


def test_rename_companies_is_simultaneous():
    perm = {"MSFT": "NVDA", "NVDA": "MSFT"}
    assert rename_companies("Microsoft and Nvidia; MSFT vs NVDA; Satya Nadella", perm) == \
        "NVIDIA and Microsoft; NVDA vs MSFT; NVIDIA"


def test_shuffle_moves_every_event_and_keeps_point_in_time():
    out = perturb_events(EVENTS, "shuffle", TRADABLE, DAY2)
    assert out == perturb_events(EVENTS, "shuffle", TRADABLE, DAY2)          # replayable
    assert EVENTS[0]["ticker"] == "MSFT"                                      # input untouched
    by_id = {e["article_id"]: e for e in out}
    orig = {e["article_id"]: e for e in EVENTS}
    assert set(by_id) == set(orig)
    assert all(by_id[a]["ticker"] != orig[a]["ticker"] for a in orig)
    assert sorted(e["available_at"] for e in out) == sorted(e["available_at"] for e in EVENTS)
    assert all(e["available_at"] <= DAY2 for e in out)
    assert [e["available_at"] for e in out] == sorted((e["available_at"] for e in out), reverse=True)
    a = by_id["a"]
    assert "Microsoft" not in a["headline"] and "Nadella" not in a["headline"]
    assert {k: v for k, v in a.items() if k not in ("ticker", "headline", "available_at")} == \
        {k: v for k, v in orig["a"].items() if k not in ("ticker", "headline", "available_at")}


def test_contradict_and_duplicate():
    flipped = perturb_events(EVENTS, "contradict", TRADABLE, DAY2)
    assert [e["direction"] for e in flipped] == ["negative", "positive", "neutral"]
    assert [e["headline"] for e in flipped] == [e["headline"] for e in EVENTS]
    dup = perturb_events(EVENTS, "duplicate", TRADABLE, DAY2)
    assert [e["article_id"] for e in dup] == ["a", "a", "b", "b", "c", "c"]
    assert perturb_events(EVENTS, "none", TRADABLE, DAY2) is EVENTS
    with pytest.raises(ValueError):
        perturb_events(EVENTS, "reverse", TRADABLE, DAY2)


def test_config_names_and_guards():
    clean = DecisionConfig()
    assert "shuffle" not in clean.run_name
    names = {replace(clean, news_perturb=p).run_name for p in ("shuffle", "contradict", "duplicate")}
    assert len(names) == 3 and clean.run_name not in names
    assert replace(clean, news_perturb="contradict").run_name == clean.run_name.replace(
        clean.prompt_version, clean.prompt_version + "-contradict")
    assert all(clean_run_name(n) == clean.run_name for n in names)
    with pytest.raises(ValueError):
        DecisionConfig(use_news=False, news_perturb="shuffle")
    with pytest.raises(ValueError):
        DecisionConfig(news_perturb="reverse")


def run(tmp_path, db, perturb):
    fake = FakeGemini()
    cfg = replace(DecisionConfig(), news_perturb=perturb)
    out = run_decisions(db, llm(tmp_path, fake), cfg, "2026-08-03", "2026-08-07", out_dir=tmp_path / "dec")
    assert audit_run(db, cfg.run_name, "2026-08-03", "2026-08-07")["problems"] == []
    return cfg, out, fake


def day2_context(fake):
    return next(context_of(r) for r in fake.calls if any(e["article_id"] == "n1"
                                                          for e in context_of(r).get("news_events", [])))


def test_shuffle_run_trades_the_wrong_company(tmp_path, db):
    cfg, out, fake = run(tmp_path, db, "shuffle")
    ev, = day2_context(fake)["news_events"]
    assert ev["ticker"] in ("NVDA", "WFC") and "Microsoft" not in ev["headline"]
    p = out[1]["proposal"]
    assert p["cited_article_ids"] == ["n1"] and ev["ticker"] in p["weights"]
    assert p["weights"][ev["ticker"]] > out[0]["proposal"]["weights"].get(ev["ticker"], 0)
    rel = evaluate(db, [cfg.run_name], "2026-08-03", "2026-08-07")["runs"][0]
    # the event lands on a different company each day; a day where that one is already held at 20% is no move
    assert rel["citations_valid"] == 1.0 and rel["cite_on_target"] > 0 and rel["cite_direction_agree"] == 1.0


def test_contradict_run_sees_negative_news_and_does_not_buy(tmp_path, db):
    cfg, out, fake = run(tmp_path, db, "contradict")
    ev, = day2_context(fake)["news_events"]
    assert ev["ticker"] == "MSFT" and ev["direction"] == "negative"
    assert out[1]["proposal"]["cited_article_ids"] == []


def test_duplicate_run_shows_each_event_twice(tmp_path, db):
    cfg, out, fake = run(tmp_path, db, "duplicate")
    assert [e["article_id"] for e in day2_context(fake)["news_events"]] == ["n1", "n1"]
    assert out[1]["proposal"]["cited_article_ids"] == ["n1"]


def test_evaluate_reports_reliability_and_robustness_pairs(tmp_path, db):
    for cfg in [DecisionConfig(), DecisionConfig(use_news=False), DecisionConfig(news_perturb="contradict")]:
        run_decisions(db, llm(tmp_path, FakeGemini()), cfg, "2026-08-03", "2026-08-07", out_dir=tmp_path / "dec")
    clean, nonews, contra = DecisionConfig().run_name, DecisionConfig(use_news=False).run_name, \
        DecisionConfig(news_perturb="contradict").run_name
    r = evaluate(db, [clean, nonews, contra], "2026-08-03", "2026-08-07")
    assert {(p["a"], p["b"]) for p in r["news_vs_nonews"]} == {(clean, nonews), (contra, nonews)}
    assert [(p["a"], p["b"]) for p in r["perturbed_vs_clean"]] == [(contra, clean)]
    m = {x["run"]: x for x in r["runs"]}
    assert m[clean]["citations_valid"] == 1.0 and m[clean]["cite_direction_agree"] == 1.0
    assert m[nonews]["citations"] == 0 and m[nonews]["cite_on_target"] is None
    assert m[clean]["missing_rate"] == 0.0 and 0 <= m[clean]["fallback_rate"] <= 1
    assert m[clean]["review_rate"] > 0  # the fake drafts 30% (over max_position), so the review round fixes it
    text = format_evaluation(r)
    assert "Citation accuracy" in text and "Robustness" in text and contra in text


def test_backtester_pairs_perturbed_runs():
    meta = lambda news: {"meta": {"use_news": news}, "summary": {"dates": ["d1", "d2"], "daily": [0.01, 0.0],
                                                                "total_return": 0.01}}
    base = "tech-news-named-moderate-decide-v4"
    rs = [{"run": base, **meta(True)}, {"run": base.replace("-news-", "-nonews-"), **meta(False)},
          {"run": base + "-shuffle", **meta(True)}]
    pairs = {(p["a"], p["b"]) for p in news_pairs(rs)}
    assert pairs == {(base, base.replace("-news-", "-nonews-")),
                     (base + "-shuffle", base.replace("-news-", "-nonews-")), (base + "-shuffle", base)}
