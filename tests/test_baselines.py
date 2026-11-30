import pytest

from config import RISK_PROFILES
from src.backtester import backtest, load_run
from src.baselines import (generate, momentum_scores, rank_z, run_name, sentiment_scores, tilt_weights, tone,
                           write_jsonl)
from src.database import Database
from tests.helpers import make_news
from tests.test_decision_agent import weekdays

TECH = ["AVGO", "META", "MSFT", "NVDA", "ORCL", "QCOM"]
DAYS = weekdays(__import__("datetime").date(2026, 7, 1), 45)   # 07-01 .. 09-01
MOD = RISK_PROFILES["moderate"]


def _bar(t, day, px):
    return {"ticker": t, "timestamp": f"{day}T04:00:00Z", "timeframe": "1Day", "adjustment": "all", "feed": "iex",
            "open": px, "high": px, "low": px, "close": px, "volume": 1, "trade_count": 1, "vwap": px,
            "ingested_at": "t"}


@pytest.fixture
def db(tmp_path):
    """Tech names trend at different speeds (NVDA fastest, AVGO falling); SPY drifts up."""
    db = Database(tmp_path / "m.sqlite"); db.initialize()
    drift = {"AVGO": -0.004, "META": 0.0, "MSFT": 0.001, "NVDA": 0.006, "ORCL": 0.002, "QCOM": 0.003}
    for i, d in enumerate(DAYS):
        for t, g in drift.items():
            db.upsert_bar(_bar(t, d, 100 * (1 + g) ** i))
        db.upsert_bar(_bar("SPY", d, 400 * 1.001 ** i))
    return db


def test_tone_counts_finance_words():
    assert tone("Microsoft earnings beat, raises guidance") == 1.0
    assert tone("Nvidia downgraded amid antitrust probe") == -1.0
    assert tone("Record revenue but a lawsuit") == 0.0
    assert tone("Company holds annual meeting") is None
    assert tone("mission statement") is None     # short stems never prefix-match ("miss")


def test_rank_tilt_respects_mandate():
    z = rank_z({"a": 3.0, "b": 1.0, "c": 1.0, "d": None})
    assert z == {"a": 1.0, "b": -0.5, "c": -0.5, "d": 0.0}   # ties share the average rank
    w = tilt_weights(rank_z({t: i for i, t in enumerate(TECH)}), 1 - MOD["min_cash"], MOD["max_position"])
    assert sum(w.values()) == pytest.approx(0.9)
    assert max(w.values()) <= MOD["max_position"] + 1e-9 and "AVGO" not in w   # weakest gets 0
    flat = tilt_weights(rank_z({t: 0.0 for t in TECH}), 0.9, 0.2)
    assert all(v == pytest.approx(0.15) for v in flat.values())                 # no signal = equal weight


def test_momentum_uses_only_bars_before_as_of(db):
    as_of = f"{DAYS[30]}T00:00:00Z"
    s = momentum_scores(db, TECH, as_of, lookback=20)
    assert s["NVDA"] == pytest.approx(1.006 ** 20 - 1)        # closes DAYS[9]..DAYS[29], not DAYS[30]
    assert s["AVGO"] < 0 < s["NVDA"]
    # a crazy bar ON the decision day must not change the score
    db.upsert_bar(_bar("AVGO", DAYS[30], 10_000))
    assert momentum_scores(db, TECH, as_of, lookback=20) == s
    assert momentum_scores(db, TECH, f"{DAYS[5]}T00:00:00Z", lookback=20)["NVDA"] is None   # too little history


def test_sentiment_is_point_in_time(db):
    as_of = "2026-08-05T00:00:00Z"
    db.upsert_news(make_news("good", "2026-08-04T12:00:00Z", tickers=["MSFT"], headline="Microsoft beats, raises outlook"))
    db.upsert_news(make_news("bad", "2026-08-03T12:00:00Z", tickers=["ORCL"], headline="Oracle downgraded on weak cloud"))
    db.upsert_news(make_news("old", "2026-07-20T12:00:00Z", tickers=["QCOM"], headline="Qualcomm lawsuit"))
    db.upsert_news(make_news("future", "2026-08-05T01:00:00Z", tickers=["NVDA"], headline="Nvidia surges on record"))
    s, used = sentiment_scores(db, TECH, as_of, lookback_days=3)
    assert used == ["bad", "good"]                    # old is outside the window, future not visible yet
    assert s["MSFT"] > 0 > s["ORCL"] and s["NVDA"] == 0 and s["QCOM"] == 0
    # "test summary" from make_news has no tone words, so the headline decides


def test_generate_and_backtest_each_baseline(tmp_path, db):
    start, end = DAYS[25], DAYS[44]
    db.upsert_news(make_news("n1", f"{DAYS[30]}T12:00:00Z", tickers=["META"], headline="Meta beats estimates"))
    results = {}
    for name in ("spy", "momentum", "sentiment"):
        props = generate(db, name, start, end, universe="tech")
        assert len(props) == 20 and props[0]["as_of"] == f"{start}T00:00:00Z"
        assert props[0]["run"] == run_name(name, "tech") and not props[0]["hold"]
        path = write_jsonl(props, tmp_path / "dec" / f"{props[0]['run']}.jsonl")
        r = backtest(db, load_run(db, props[0]["run"], path.parent), run=props[0]["run"])
        assert r["problems"] == [], (name, r["problems"])
        results[name] = r
    spy = results["spy"]
    assert spy["universe"] == ["SPY"]
    assert spy["summary"]["total_return"] == pytest.approx(1.001 ** 19 - 5e-4 - 1, rel=1e-6)   # cost paid from cash
    assert sum(1 for p in generate(db, "spy", start, end) if not p["hold"]) == 1
    mom = generate(db, "momentum", start, end, universe="tech")
    assert [i for i, p in enumerate(mom) if not p["hold"]] == [0, 5, 10, 15]
    assert mom[0]["weights"]["NVDA"] == pytest.approx(MOD["max_position"]) and "AVGO" not in mom[0]["weights"]
    # trending prices: momentum beats equal weight (its own benchmark)
    assert results["momentum"]["summary"]["excess_return"] > 0
    sent = generate(db, "sentiment", start, end, universe="tech")
    day_after = sent[DAYS.index(DAYS[31]) - 25]
    assert day_after["weights"]["META"] > sent[0]["weights"]["META"]   # tilts toward the positive news


def test_spy_baseline_needs_spy_bars(tmp_path):
    db = Database(tmp_path / "e.sqlite"); db.initialize()
    db.upsert_bar(_bar("MSFT", "2026-08-03", 100))
    with pytest.raises(ValueError, match="backfill --bars-only"):
        generate(db, "spy", "2026-08-01", "2026-08-05")
