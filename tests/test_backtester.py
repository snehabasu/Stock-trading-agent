import json

import pytest

from src.backtester import (backtest, load_run, news_pairs, parse_run_name, reconcile, simulate, summarize,
                            write_csv)
from src.database import Database
from src.decision_agent import DecisionConfig, run_decisions
from src.evaluate_runs import nav_series
from tests.fake_llm import FakeGemini
from tests.test_decision_agent import db as agent_db, llm  # noqa: F401  (fixture reused below)

# Hand-checkable prices: A and B, three sessions.
PX = {"A": [(100, 110), (121, 132), (132, 99)],   # (open, close)
      "B": [(50, 50), (50, 55), (55, 55)]}
DAYS = ["2026-08-03", "2026-08-04", "2026-08-05"]


def prices():
    return {t: {d: {"ts": f"{d}T04:00:00Z", "open": o, "close": c} for d, (o, c) in zip(DAYS, rows)}
            for t, rows in PX.items()}


def prop(day, weights, hold=False, cites=(), run="all-news-named-moderate-decide-v2"):
    return {"as_of": f"{day}T00:00:00Z", "run": run, "hold": hold, "weights": weights,
            "cash": round(1 - sum(weights.values()), 10), "rationale": "r", "cited_article_ids": list(cites)}


def test_share_accounting_by_hand():
    sim = simulate([prop(DAYS[0], {"A": 0.5, "B": 0.4})], prices(), ["A", "B"], cost_bps=0,
                   mark_through=DAYS[2])
    navs = [round(r["nav"], 10) for r in sim["rows"]]
    # day1: 0.005 sh A @100, 0.008 sh B @50, cash 0.1 -> close 0.55 + 0.4 + 0.1
    # day2: 0.66 + 0.44 + 0.1 ; day3: 0.495 + 0.44 + 0.1
    assert navs == [1.0, 1.05, 1.2, 1.035]
    assert sim["rows"][0]["date"] == "start"


def test_costs_come_out_of_cash_on_traded_notional():
    sim = simulate([prop(DAYS[0], {"A": 0.5, "B": 0.4})], prices(), ["A", "B"], cost_bps=10)
    assert sim["rows"][1]["cost"] == pytest.approx(0.9 * 10 / 1e4)
    assert sim["rows"][1]["nav"] == pytest.approx(1.05 - 0.0009)
    assert sim["rows"][1]["traded"] == pytest.approx(0.9)


def test_hold_does_not_trade_unless_rebalance_mode():
    ps = [prop(DAYS[0], {"A": 0.5}), prop(DAYS[1], {"A": 0.55}, hold=True)]
    keep = simulate(ps, prices(), ["A", "B"], cost_bps=5, hold_mode="no_trade")
    redo = simulate(ps, prices(), ["A", "B"], cost_bps=5, hold_mode="rebalance")
    assert keep["rows"][2]["traded"] == 0 and keep["rows"][2]["cost"] == 0
    assert redo["rows"][2]["traded"] > 0     # re-trades the overnight gap back to the stamped weight
    # no-trade hold: 0.005 shares of A ride on; NAV at day 2 close = 0.005*132 + cash
    cash = 1 - 0.5 - 0.5 * 5 / 1e4
    assert keep["rows"][2]["nav"] == pytest.approx(0.005 * 132 + cash)


def test_benchmark_is_equal_weight_buy_and_hold():
    sim = simulate([prop(DAYS[0], {})], prices(), ["A", "B"], cost_bps=0, mark_through=DAYS[2])
    assert [round(r["bench"], 10) for r in sim["rows"]] == [1.0, 1.05, 1.21, 1.045]
    assert sim["rows"][-1]["nav"] == 1.0   # all cash


def test_executes_at_first_open_after_as_of_and_flags_gaps():
    sim = simulate([prop("2026-08-02", {"A": 0.5})], prices(), ["A", "B"], cost_bps=0)
    assert [r["date"] for r in sim["rows"]] == ["start", DAYS[0]]   # ends at the last execution day
    assert sim["rows"][1]["decision"] == "2026-08-02T00:00:00Z"
    sim = simulate([prop(DAYS[0], {"A": 0.5}), prop(DAYS[2], {"A": 0.5})], prices(), ["A", "B"], cost_bps=0)
    assert sim["problems"] == [f"no proposal executes on sessions ['{DAYS[1]}'] (positions drift)"]


def test_missing_bar_is_marked_at_last_close_and_flagged():
    px = prices(); del px["B"][DAYS[1]]
    sim = simulate([prop(DAYS[0], {"A": 0.5, "B": 0.4}), prop(DAYS[1], {"A": 0.2, "B": 0.2})], px, ["A", "B"], cost_bps=0)
    assert any("no bar for ['B']" in p for p in sim["problems"])
    b_value = 0.008 * 50  # B kept (cannot trade without an open) and marked at day-1 close
    nav_open = 0.005 * 121 + b_value + 0.1
    assert sim["rows"][2]["nav"] == pytest.approx(0.2 * nav_open / 121 * 132 + b_value + (0.1 + 0.605 - 0.2 * nav_open))


def test_parse_run_name_handles_model_suffix():
    assert parse_run_name("non_tech-nonews-masked-aggressive-decide-v3-gemini-3.8-flash") == \
        {"universe": "non_tech", "use_news": False, "profile": "aggressive"}
    assert parse_run_name("tech-news-named-moderate-decide-v2")["use_news"] is True


def _db_with_bars(tmp_path):
    db = Database(tmp_path / "b.sqlite"); db.initialize()
    for t, rows in PX.items():
        for d, (o, c) in zip(DAYS, rows):
            db.upsert_bar({"ticker": t, "timestamp": f"{d}T04:00:00Z", "timeframe": "1Day", "adjustment": "all",
                           "feed": "iex", "open": o, "high": o, "low": c, "close": c, "volume": 1, "trade_count": 1,
                           "vwap": c, "ingested_at": "t"})
    return db


def test_proposal_checks_flag_bad_inputs(tmp_path):
    db = _db_with_bars(tmp_path)
    bad_sum = prop(DAYS[0], {"A": 0.5}); bad_sum["cash"] = 0.3
    outside = prop(DAYS[1], {"A": 0.1, "ZZZ": 0.1})
    no_news_cite = prop(DAYS[2], {"A": 0.1}, cites=["x"], run="tech-nonews-named-moderate-decide-v2")
    r = backtest(db, [bad_sum, outside, no_news_cite], run="tech-nonews-named-moderate-decide-v2",
                 universe=["A", "B"])
    text = "\n".join(r["problems"])
    assert "weights + cash" in text and "outside the universe" in text and "no-news run cites" in text


def test_citations_checked_against_get_events(tmp_path):
    db = _db_with_bars(tmp_path)
    from tests.helpers import make_news
    db.upsert_news(make_news("ok", "2026-08-02T10:00:00Z", tickers=["A"]))
    db.upsert_news(make_news("late", "2026-08-03T10:00:00Z", tickers=["A"]))
    with db.connect() as c:
        for aid, avail in [("ok", "2026-08-03T00:00:00Z"), ("late", "2026-08-04T00:00:00Z")]:
            c.execute("""INSERT INTO news_events (article_id,ticker,event_type,direction,horizon,confidence,model,
                         prompt_version,prompt_hash,input_hash,available_at,created_at)
                         VALUES (?,'A','earnings','positive','short_term',0.9,'gemini-3.5-flash-lite','extract-v1',
                         'h','i',?,'t')""", (aid, avail))
    r = backtest(db, [prop(DAYS[0], {"A": 0.5}, cites=["ok", "late"])], universe=["A", "B"])
    assert r["citations"]["checked"] == 2
    assert r["citations"]["problems"] == [f"{DAYS[0]}: cited late is not available via get_events at {DAYS[0]}T00:00:00Z"]


def test_csv_and_news_pairs(tmp_path):
    db = _db_with_bars(tmp_path)
    a = backtest(db, [prop(DAYS[0], {"A": 0.5}, run="all-news-named-moderate-decide-v2")], universe=["A", "B"])
    b = backtest(db, [prop(DAYS[0], {"B": 0.5}, run="all-nonews-named-moderate-decide-v2")], universe=["A", "B"])
    pair, = news_pairs([a, b])
    assert pair["b"] == "all-nonews-named-moderate-decide-v2" and pair["days"] == 1
    path = write_csv(a, tmp_path / "out" / "a.csv")
    assert path.read_text().splitlines()[0] == "date,nav,bench,invested,traded,cost,decision,hold"


def test_reconciles_with_paper_tracker(tmp_path, agent_db):  # noqa: F811
    """Same proposals through the agent's paper tracker and the independent backtester."""
    cfg = DecisionConfig()
    run_decisions(agent_db, llm(tmp_path, FakeGemini()), cfg, "2026-08-03", "2026-08-14", out_dir=tmp_path / "dec")
    proposals = load_run(agent_db, cfg.run_name, tmp_path / "dec")
    assert len(proposals) == 10
    paper = nav_series(agent_db, cfg.run_name)
    for mode, tol in [("rebalance", 1e-6), ("no_trade", 5e-4)]:
        r = backtest(agent_db, proposals, run=cfg.run_name, hold_mode=mode)
        x = reconcile(r, paper)
        assert x["dates"] == 11 and x["max_abs_diff"] < tol, (mode, x)
        assert r["citations"]["checked"] >= 1 and r["citations"]["problems"] == []
        assert summarize(r)["total_return"] == pytest.approx(r["summary"]["total_return"])
    assert json.loads(json.dumps(r["summary"]))  # serializable
