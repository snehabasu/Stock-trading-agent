"""Alpaca paper trading with a fake Alpaca client: no network, no real or paper orders."""
import json
from datetime import date, datetime, timedelta, timezone

import pytest

from src.database import Database
from src.decision_agent import DecisionConfig
from src.llm_client import LLMClient, ResponseCache
from src.paper_trading import (AlpacaError, AlpacaPaperClient, LiveTradingRefused, account_state, check_paper_url,
                               client_order_id, plan_orders, run_paper_day, status)
from tests.fake_llm import FakeGemini
from tests.helpers import make_news

NAMES = ["MSFT", "NVDA", "WFC", "BRK-B"]
CFG = DecisionConfig(run_tag="live")
# 2026-12-02 (Wed), 13:00 UTC = 08:00 ET: before the open, outside every split
BEFORE_OPEN = datetime(2026, 12, 2, 13, 0, tzinfo=timezone.utc)


def weekdays_before(end, n):
    d, out = end - timedelta(days=1), []
    while len(out) < n:
        if d.weekday() < 5:
            out.append(d.isoformat())
        d -= timedelta(days=1)
    return sorted(out)


@pytest.fixture
def db(tmp_path):
    db = Database(tmp_path / "m.sqlite"); db.initialize()
    for i, day in enumerate(weekdays_before(date(2026, 12, 2), 45)):
        for k, t in enumerate(NAMES):
            px = 100 * (1 + 0.002 * (k + 1)) ** i
            db.upsert_bar({"ticker": t, "timestamp": f"{day}T05:00:00Z", "timeframe": "1Day", "adjustment": "all",
                           "feed": "iex", "open": px * 0.999, "high": px * 1.01, "low": px * 0.99, "close": px,
                           "volume": 1e6, "trade_count": 1, "vwap": px, "ingested_at": "2026-12-01T22:00:00Z"})
    db.upsert_news(make_news("n1", "2026-12-01T14:00:00Z", tickers=["MSFT"], headline="Microsoft earnings beat"))
    with db.connect() as c:
        c.execute("""INSERT INTO news_events (article_id,ticker,event_type,direction,horizon,confidence,model,
                     prompt_version,prompt_hash,input_hash,available_at,created_at)
                     VALUES ('n1','MSFT','earnings','positive','short_term',0.9,'gemini-3.5-flash-lite','extract-v1',
                     'h','i','2026-12-01T15:00:00Z','t')""")
    return db


def llm(tmp_path):
    return LLMClient(FakeGemini(), ResponseCache(tmp_path / "c.sqlite"), sleep=lambda s: None)


class FakeAlpaca:
    """Implements the AlpacaPaperClient methods the trading code uses."""

    def __init__(self, equity=100_000.0, cash=None, positions=(), open_days=("2026-12-02",), fail=()):
        self.equity, self.cash = equity, equity if cash is None else cash
        self._positions = list(positions)
        self.open_days, self.fail = set(open_days), set(fail)
        self.submitted, self._orders = [], []

    def account(self):
        return {"equity": str(self.equity), "cash": str(self.cash), "buying_power": str(2 * self.equity),
                "status": "ACTIVE", "currency": "USD", "trading_blocked": False, "account_blocked": False}

    def positions(self):
        return self._positions

    def calendar(self, start, end):
        return [{"date": start, "open": "09:30", "close": "16:00"}] if start in self.open_days else []

    def orders(self, after, status="all", limit=500):
        return list(self._orders)

    def submit_order(self, order):
        if order["symbol"] in self.fail:
            raise AlpacaError(403, "insufficient buying power")
        if any(o["client_order_id"] == order["client_order_id"] for o in self._orders):
            raise AlpacaError(422, "client_order_id must be unique")
        self.submitted.append(order)
        o = {**order, "id": f"o{len(self._orders)}", "status": "accepted", "submitted_at": "t"}
        self._orders.append(o)
        return o


def pos(symbol, qty, price):
    return {"symbol": symbol, "qty": str(qty), "market_value": str(qty * price), "current_price": str(price),
            "side": "long", "unrealized_pl": "0"}


# ---------- URL safety ----------
@pytest.mark.parametrize("url", ["https://api.alpaca.markets", "https://api.alpaca.markets/v2",
                                 "http://paper-api.alpaca.markets", "https://paper-api.alpaca.markets.evil.com",
                                 "https://evil.com/paper-api.alpaca.markets", "https://broker-api.alpaca.markets",
                                 "https://user:pw@paper-api.alpaca.markets", "https://paper-api.alpaca.markets:8443",
                                 "", None])
def test_live_and_unknown_urls_are_refused(url):
    with pytest.raises(LiveTradingRefused):
        check_paper_url(url)
    with pytest.raises(LiveTradingRefused):
        AlpacaPaperClient("k", "s", url)


def test_paper_url_is_accepted():
    assert check_paper_url("https://paper-api.alpaca.markets/") == "https://paper-api.alpaca.markets"


class RecordingSession:
    def __init__(self):
        self.headers, self.calls = {}, []

    def request(self, method, url, **kw):
        self.calls.append((method, url))

        class R:
            status_code, text, headers = 200, "{}", {}

            def json(self):
                return {}
        return R()


def test_client_only_talks_to_the_paper_host():
    s = RecordingSession()
    c = AlpacaPaperClient("k", "s", session=s)
    c.account(); c.submit_order({"symbol": "MSFT"})
    assert [u for _, u in s.calls] == ["https://paper-api.alpaca.markets/v2/account",
                                       "https://paper-api.alpaca.markets/v2/orders"]


# ---------- account and orders ----------
def test_account_state_maps_brk_and_refuses_foreign_positions():
    state, positions, _ = account_state(FakeAlpaca(equity=10_000, positions=[pos("BRK.B", 4, 500)]), CFG.tickers)
    assert state.nav == 10_000 and state.weights == {"BRK-B": pytest.approx(0.2)}
    assert positions["BRK-B"]["symbol"] == "BRK.B"
    with pytest.raises(RuntimeError, match="AAPL"):
        account_state(FakeAlpaca(positions=[pos("AAPL", 1, 200)]), CFG.tickers)


def test_plan_orders_sells_first_closes_exits_and_skips_dust():
    positions = {"MSFT": {"qty": 10.5, "market_value": 5_000.0, "price": 476.19},
                 "WFC": {"qty": 30.0, "market_value": 2_000.0, "price": 66.67},
                 "NVDA": {"qty": 5.0, "market_value": 1_000.0, "price": 200.0}}
    target = {"MSFT": 0.30, "NVDA": 0.1001, "BRK-B": 0.15}  # WFC -> 0 (exit), NVDA +$10 (dust)
    orders = plan_orders(positions, target, 10_000, "run", "2026-12-02", min_trade=25)
    assert [(o["side"], o["symbol"]) for o in orders] == [("sell", "MSFT"), ("sell", "WFC"), ("buy", "BRK.B")]
    assert orders[0]["notional"] == "2000.00"  # $5,000 -> $3,000
    assert orders[1]["qty"] == "30" and "notional" not in orders[1]  # exit closes every share
    assert orders[2]["notional"] == "1500.00"
    assert len({o["client_order_id"] for o in orders}) == 3


def test_plan_orders_partial_sell_is_notional_and_rounds_down():
    positions = {"MSFT": {"qty": 10.0, "market_value": 5_000.0, "price": 500.0}}
    [o] = plan_orders(positions, {"MSFT": 0.123456}, 10_000, "run", "2026-12-02")
    assert o["side"] == "sell" and o["notional"] == "3765.44" and o["client_order_id"].startswith("sta-2026-12-02-MSFT-sell-")


# ---------- one day ----------
def test_dry_run_submits_nothing_and_writes_a_log(tmp_path, db):
    fake = FakeAlpaca()
    r = run_paper_day(db, llm(tmp_path), fake, CFG, dry_run=True, out_dir=tmp_path / "pt", decisions_dir=tmp_path / "dec", now=BEFORE_OPEN, log=lambda *_: None)
    assert fake.submitted == [] and r["status"] == "dry_run" and r["orders"]
    assert r["run"].endswith("-live") and r["as_of"] == "2026-12-02T00:00:00Z"
    logged = json.loads((tmp_path / "pt" / r["run"] / "2026-12-02.dry_run.json").read_text())
    assert logged["proposal"]["weights"] and logged["portfolio_before"]["nav"] == 100_000
    # guardrails were applied: no position above max_position, cash at least min_cash
    assert max(logged["proposal"]["weights"].values()) <= CFG.risk["max_position"] + 1e-9
    assert logged["proposal"]["cash"] >= CFG.risk["min_cash"] - 1e-9
    assert sum(float(o["notional"]) for o in r["orders"]) <= 100_000 * (1 - CFG.risk["min_cash"]) + 1e-6


def test_submit_is_idempotent_for_the_day(tmp_path, db):
    fake = FakeAlpaca()
    quiet = lambda *_: None
    r1 = run_paper_day(db, llm(tmp_path), fake, CFG, dry_run=False, out_dir=tmp_path / "pt", decisions_dir=tmp_path / "dec", now=BEFORE_OPEN, log=quiet)
    assert r1["status"] == "submitted" and len(fake.submitted) == len(r1["orders"]) > 0
    assert all(o["symbol"] in {"MSFT", "NVDA", "WFC", "BRK.B"} for o in fake.submitted)
    assert all(set(o) <= {"symbol", "side", "type", "time_in_force", "qty", "notional", "client_order_id"}
               for o in fake.submitted)
    r2 = run_paper_day(db, llm(tmp_path), fake, CFG, dry_run=False, out_dir=tmp_path / "pt", decisions_dir=tmp_path / "dec",
                       now=BEFORE_OPEN + timedelta(minutes=5), log=quiet)
    assert r2["status"] == "already_submitted" and len(fake.submitted) == len(r1["orders"])


def test_order_ids_are_unique_per_run_and_day():
    a = client_order_id("all-news-named-moderate-decide-v4-live", "2026-12-02", "MSFT", "buy")
    assert a != client_order_id("all-nonews-named-moderate-decide-v4-live", "2026-12-02", "MSFT", "buy")
    assert a != client_order_id("all-news-named-moderate-decide-v4-live", "2026-12-03", "MSFT", "buy")
    assert len(a) <= 48


def test_closed_market_after_close_and_test_split_are_refused(tmp_path, db):
    quiet = lambda *_: None
    r = run_paper_day(db, llm(tmp_path), FakeAlpaca(open_days=()), CFG, dry_run=False, now=BEFORE_OPEN, log=quiet,
                      decisions_dir=tmp_path / "dec")
    assert r["status"] == "market_closed"
    with pytest.raises(LiveTradingRefused, match="closed"):
        run_paper_day(db, llm(tmp_path), FakeAlpaca(), CFG, dry_run=False,
                      now=datetime(2026, 12, 2, 21, 30, tzinfo=timezone.utc), log=quiet)
    with pytest.raises(LiveTradingRefused, match="test split"):
        run_paper_day(db, llm(tmp_path), FakeAlpaca(open_days=("2026-11-10",)), CFG, dry_run=False,
                      now=datetime(2026, 11, 10, 13, 0, tzinfo=timezone.utc), log=quiet)
    with pytest.raises(ValueError, match="run_tag"):
        run_paper_day(db, llm(tmp_path), FakeAlpaca(), DecisionConfig(), now=BEFORE_OPEN, log=quiet)


def test_failed_order_is_logged_and_others_still_go(tmp_path, db):
    fake = FakeAlpaca(equity=100_000, cash=90_000, positions=[pos("WFC", 100, 100)], fail={"MSFT"})  # WFC exit + MSFT buy
    r = run_paper_day(db, llm(tmp_path), fake, CFG, dry_run=False, out_dir=tmp_path / "pt", decisions_dir=tmp_path / "dec", now=BEFORE_OPEN,
                      log=lambda *_: None)
    errs = [o for o in r["orders"] if "error" in o]
    assert r["status"] == "partial" and [o["symbol"] for o in errs] == ["MSFT"]
    assert len(fake.submitted) == len(r["orders"]) - 1


def test_live_portfolio_comes_from_the_account(tmp_path, db):
    fake = FakeAlpaca(equity=50_000, cash=40_000, positions=[pos("MSFT", 20, 500)])
    r = run_paper_day(db, llm(tmp_path), fake, CFG, dry_run=True, out_dir=tmp_path / "pt", decisions_dir=tmp_path / "dec", now=BEFORE_OPEN,
                      log=lambda *_: None)
    assert r["portfolio_before"]["weights"] == {"MSFT": pytest.approx(0.2)}
    with db.connect() as c:
        row = c.execute("SELECT nav_before, portfolio_before_json FROM decision_log WHERE run_name=?",
                        (r["run"],)).fetchone()
    assert row["nav_before"] == 50_000 and json.loads(row["portfolio_before_json"])["weights"]["MSFT"] == pytest.approx(0.2)


def test_status_records_one_nav_row_per_day(tmp_path):
    fake = FakeAlpaca(equity=101_000, positions=[pos("MSFT", 20, 500)])
    status(fake, out_dir=tmp_path, now=BEFORE_OPEN, log=lambda *_: None)
    status(fake, out_dir=tmp_path, now=BEFORE_OPEN + timedelta(hours=1), log=lambda *_: None)
    lines = (tmp_path / "nav.csv").read_text().splitlines()
    assert lines[0] == "date,equity,cash,recorded_at" and len(lines) == 2 and lines[1].startswith("2026-12-02,101000.00")
