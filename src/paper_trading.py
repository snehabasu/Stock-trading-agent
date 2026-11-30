"""Forward paper trading on Alpaca (Task 5, live demo; not evidence).

One run per trading day, before the 9:30 ET open:
  1. refresh inputs: news + daily bars for the last days, then triage/extraction for those days
  2. read the Alpaca PAPER account (equity, positions) as the agent's current portfolio
  3. run the decision agent (decide-v4 by default) for as_of = today 00:00 UTC, the same
     convention as the backtest, with every guardrail applied inside DecisionAgent.decide
  4. turn target weights into market orders (sells first), skipping trades below min_trade dollars
  5. submit them (or print them with dry_run) and write a log under data/paper_trading/<run>/

Safety:
  - Only https://paper-api.alpaca.markets is accepted. A live URL (api.alpaca.markets) or any
    other host is refused before a request is made.
  - Idempotent per day: every order carries client_order_id "sta-<day>-<ticker>-<side>-<run hash>".
    If the account already has an order from this run for today, nothing is submitted again.
  - Test-split dates are refused (the test split stays on hold).
  - Positions outside the run's universe stop the run (close them in the Alpaca dashboard first).
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests

from config import ALPACA_BAR_SYMBOLS, MAX_RETRIES, TIMEOUT_SECONDS, canonical_ticker
from src.decision_agent import DecisionAgent, DecisionConfig, export_guardrails, export_run, in_test_split
from src.market_features import PortfolioState

PAPER_TRADING_URL = "https://paper-api.alpaca.markets"
PAPER_HOST = "paper-api.alpaca.markets"
LIVE_RUN_TAG = "live"
MIN_TRADE_DOLLARS = 25.0  # smaller rebalancing trades are skipped (noise; Alpaca's floor is $1)
ET = ZoneInfo("America/New_York")
OUT_DIR = Path("data/paper_trading")


class LiveTradingRefused(RuntimeError):
    """Raised for anything that must never reach the order endpoint."""


def check_paper_url(url: str) -> str:
    """Return the normalized paper URL, or raise for live / unknown hosts."""
    u = urlparse((url or "").strip())
    if u.scheme != "https" or u.hostname != PAPER_HOST or u.port not in (None, 443) or u.username or u.password:
        raise LiveTradingRefused(f"refusing trading URL {url!r}: only {PAPER_TRADING_URL} (paper) is allowed")
    return PAPER_TRADING_URL


# ---------- Alpaca trading API (paper only) ----------
class AlpacaPaperClient:
    def __init__(self, api_key: str, api_secret: str, base_url: str = PAPER_TRADING_URL, session=None,
                 sleep: Callable[[float], None] = time.sleep):
        self.base_url = check_paper_url(base_url)
        self.session = session or requests.Session()
        self.session.headers.update({"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": api_secret,
                                     "Accept": "application/json"})
        self.sleep = sleep

    def _request(self, method: str, path: str, params=None, body=None):
        url = self.base_url + path
        if urlparse(url).hostname != PAPER_HOST:  # belt and braces: nothing leaves for another host
            raise LiveTradingRefused(f"refusing request to {url}")
        for attempt in range(MAX_RETRIES):
            r = self.session.request(method, url, params=params, json=body, timeout=TIMEOUT_SECONDS)
            # GETs retry on 429/5xx. POSTs retry on 429 only: a 5xx may mean the order was accepted,
            # and the next run's idempotency check (client_order_id) covers that case.
            retry = r.status_code == 429 or (method == "GET" and r.status_code >= 500)
            if retry and attempt < MAX_RETRIES - 1:
                wait = r.headers.get("Retry-After")
                self.sleep(float(wait) if wait else min(2 ** attempt, 30))
                continue
            if r.status_code >= 400:
                raise AlpacaError(r.status_code, r.text[:500])
            return r.json() if r.text else None
        raise RuntimeError("Alpaca retries exhausted")

    def account(self) -> dict:
        return self._request("GET", "/v2/account")

    def positions(self) -> List[dict]:
        return self._request("GET", "/v2/positions")

    def clock(self) -> dict:
        return self._request("GET", "/v2/clock")

    def calendar(self, start: str, end: str) -> List[dict]:
        return self._request("GET", "/v2/calendar", params={"start": start, "end": end})

    def orders(self, after: str, status: str = "all", limit: int = 500) -> List[dict]:
        return self._request("GET", "/v2/orders", params={"status": status, "after": after, "limit": limit,
                                                          "direction": "asc"})

    def submit_order(self, order: dict) -> dict:
        return self._request("POST", "/v2/orders", body=order)


class AlpacaError(RuntimeError):
    def __init__(self, status: int, text: str):
        super().__init__(f"Alpaca HTTP {status}: {text}")
        self.status, self.text = status, text


def alpaca_symbol(ticker: str) -> str:
    """Project ticker -> Alpaca trading symbol (BRK-B -> BRK.B)."""
    return ALPACA_BAR_SYMBOLS.get(ticker, [ticker])[0]


# ---------- account -> portfolio ----------
def account_state(client, universe: List[str]):
    """(PortfolioState with nav = equity in dollars, {ticker: position}, account). Raises if the
    account holds anything outside the universe or is short, since weights would not mean anything."""
    acct = client.account()
    if acct.get("trading_blocked") or acct.get("account_blocked"):
        raise RuntimeError("Alpaca paper account is blocked from trading")
    equity = float(acct["equity"])
    if equity <= 0:
        raise RuntimeError(f"account equity is {equity}; reset the paper account in the Alpaca dashboard")
    positions, foreign = {}, []
    for p in client.positions():
        t = canonical_ticker(p["symbol"])
        if t not in universe:
            foreign.append(p["symbol"])
            continue
        qty = float(p["qty"])
        if qty < 0 or p.get("side") == "short":
            raise RuntimeError(f"short position in {p['symbol']}; the agent is long-only, close it first")
        positions[t] = {"symbol": p["symbol"], "qty": qty, "market_value": float(p["market_value"]),
                        "price": float(p["current_price"])}
    if foreign:
        raise RuntimeError(f"account holds {', '.join(sorted(foreign))}, outside this run's universe; "
                           "close those positions in the Alpaca dashboard first")
    weights = {t: p["market_value"] / equity for t, p in positions.items() if p["market_value"] > 0}
    return PortfolioState(weights, equity), positions, acct


# ---------- target weights -> orders ----------
def client_order_id(run: str, day: str, ticker: str, side: str) -> str:
    return f"{order_prefix(run, day)}{ticker}-{side}-{run_hash(run)}"


def order_prefix(run: str, day: str) -> str:
    return f"sta-{day}-"


def run_hash(run: str) -> str:
    return hashlib.sha256(run.encode()).hexdigest()[:8]


def plan_orders(positions: Dict[str, dict], target: Dict[str, float], equity: float, run: str, day: str,
                min_trade: float = MIN_TRADE_DOLLARS) -> List[dict]:
    """Market orders that move the account to `target` (weights of equity). Sells come first.
    Selling a name to zero closes the full share quantity; every other trade is a notional
    (dollar) order, which Alpaca fills fractionally. Trades below min_trade dollars are skipped,
    except full exits."""
    sells, buys = [], []
    for t in sorted(set(positions) | set(target)):
        have = positions.get(t, {}).get("market_value", 0.0)
        want = max(0.0, target.get(t, 0.0)) * equity
        delta = want - have
        base = {"symbol": alpaca_symbol(t), "type": "market", "time_in_force": "day"}
        if target.get(t, 0.0) <= 0 and positions.get(t, {}).get("qty", 0) > 0:
            qty = positions[t]["qty"]
            sells.append({**base, "side": "sell", "qty": _fmt_qty(qty), "ticker": t, "dollars": round(-have, 2)})
        elif abs(delta) >= min_trade:
            side = "buy" if delta > 0 else "sell"
            notional = math.floor(abs(delta) * 100) / 100  # round down: never overspend or oversell
            (buys if side == "buy" else sells).append({**base, "side": side, "notional": f"{notional:.2f}",
                                                       "ticker": t, "dollars": round(delta, 2)})
    orders = sells + buys
    for o in orders:
        o["client_order_id"] = client_order_id(run, day, o["ticker"], o["side"])
    return orders


def _fmt_qty(q: float) -> str:
    return f"{q:.9f}".rstrip("0").rstrip(".")


API_FIELDS = ("symbol", "side", "type", "time_in_force", "qty", "notional", "client_order_id")


def to_api(order: dict) -> dict:
    return {k: order[k] for k in API_FIELDS if k in order}


# ---------- one day ----------
class LiveDecisionAgent(DecisionAgent):
    """DecisionAgent whose current portfolio is the real paper account, not the simulated tracker."""

    def __init__(self, db, llm, cfg, live_as_of: str, live_state: PortfolioState):
        super().__init__(db, llm, cfg)
        self.live_as_of, self.live_state = live_as_of, live_state

    def portfolio_at(self, as_of: str) -> PortfolioState:
        if as_of == self.live_as_of:
            return self.live_state
        return super().portfolio_at(as_of)


def today_et(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(ET).date().isoformat()


def session_today(client, day: str, now: datetime) -> Optional[dict]:
    """Today's session from Alpaca's calendar, or None if the market is closed today."""
    for s in client.calendar(day, day) or []:
        if s.get("date") == day:
            return s
    return None


def _session_time(day: str, hhmm: str) -> datetime:
    return datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=ET)


def existing_orders(client, run: str, day: str) -> List[dict]:
    after = (_session_time(day, "00:00") - timedelta(hours=12)).astimezone(timezone.utc).isoformat()
    prefix, suffix = order_prefix(run, day), "-" + run_hash(run)
    return [o for o in client.orders(after=after)
            if (o.get("client_order_id") or "").startswith(prefix) and o["client_order_id"].endswith(suffix)]


def refresh_inputs(db, llm, data_client, day: str, lookback_days: int, stock_feed: str, log=print) -> None:
    """Fetch news and bars for the last days and run triage/extraction on them (cached, so cheap
    on reruns). Covers every UTC day the agent's news window at day 00:00 UTC can see."""
    from config import BENCHMARK_TICKERS, TICKERS
    from src.event_pipeline import run_window, utc_day_window
    from src.news_collector import collect_news
    from src.price_collector import collect_bars
    d = date.fromisoformat(day)
    start = (d - timedelta(days=max(10, lookback_days + 4))).isoformat()
    seen, inserted = collect_news(db, data_client, TICKERS, start, day)
    log(f"news {start}..{day}: seen={seen}, inserted={inserted}")
    bars, _ = collect_bars(db, data_client, TICKERS + BENCHMARK_TICKERS, start, day, stock_feed)
    log(f"bars {start}..{day}: {bars} upserted")
    for k in range(lookback_days + 1, 0, -1):
        r = run_window(db, llm, *utc_day_window(d - timedelta(days=k)))
        log(f"events {(d - timedelta(days=k)).isoformat()}: {r['articles']} articles, {len(r['events'])} events "
            f"| calls={r['api_calls']} hits={r['cache_hits']}")


def run_paper_day(db, llm, client, cfg: DecisionConfig, dry_run: bool = True, min_trade: float = MIN_TRADE_DOLLARS,
                  out_dir: Path = OUT_DIR, now: Optional[datetime] = None, refresh: Optional[Callable] = None,
                  log=print, decisions_dir: Path = Path("data/decisions")) -> dict:
    """Decide for today and (unless dry_run) submit the orders. Returns the day's log record."""
    now = now or datetime.now(timezone.utc)
    if cfg.run_tag != LIVE_RUN_TAG:
        raise ValueError(f"paper trading runs must carry run_tag={LIVE_RUN_TAG!r} (keeps them apart from backtests)")
    day, run = today_et(now), cfg.run_name
    if in_test_split(day):
        raise LiveTradingRefused(f"{day} is in the test split, which is on hold")
    session = session_today(client, day, now)
    if session is None:
        log(f"{day}: market closed today, nothing to do")
        return {"day": day, "run": run, "status": "market_closed"}
    close = _session_time(day, session["close"])
    if now >= close:
        raise LiveTradingRefused(f"{day}'s session closed at {session['close']} ET; day orders would execute "
                                 "next session. Run again before the next open.")
    open_ = _session_time(day, session["open"])
    if now >= open_:
        log(f"warning: market already open ({session['open']} ET); orders fill at current prices, not the open")
    prior = existing_orders(client, run, day)
    if prior and not dry_run:
        log(f"{day}: {len(prior)} orders from run {run} already on the account; not submitting again")
        for o in prior:
            log(f"  {o['side']:4} {o['symbol']:6} {o.get('notional') or o.get('qty')} {o['status']}")
        return {"day": day, "run": run, "status": "already_submitted", "orders": prior}
    if refresh:
        refresh(day)
    state, positions, acct = account_state(client, cfg.tickers)
    as_of = f"{day}T00:00:00Z"
    agent = LiveDecisionAgent(db, llm, cfg, as_of, state)
    r = agent.decide(as_of)
    p = r["proposal"]
    orders = plan_orders(positions, p["weights"], state.nav, run, day, min_trade=min_trade)
    record = {"day": day, "as_of": as_of, "run": run, "mode": "dry_run" if dry_run else "submit",
              "created_at": now.isoformat(), "account": {k: acct.get(k) for k in
                                                         ("equity", "cash", "buying_power", "status", "currency")},
              "portfolio_before": state.to_record(), "proposal": p, "adjustments": r["adjustments"],
              "orders": orders, "status": "dry_run" if dry_run else "submitted"}
    log(f"{day} run {run}: {'HOLD' if p['hold'] else 'TRADE'}, target cash {p['cash']:.1%}, equity ${state.nav:,.2f}")
    for a in r["adjustments"]:
        log(f"  guardrail: {a}")
    if not orders:
        log("  no orders (already at target within the minimum trade size)")
    failed = 0
    for o in orders:
        amount = f"qty {o['qty']}" if "qty" in o else f"${o['notional']}"
        if dry_run:
            log(f"  [dry run] {o['side']:4} {o['symbol']:6} {amount}")
            continue
        try:
            resp = client.submit_order(to_api(o))
            o["response"] = {k: resp.get(k) for k in ("id", "status", "submitted_at", "client_order_id")}
            log(f"  submitted {o['side']:4} {o['symbol']:6} {amount} -> {resp.get('status')}")
        except AlpacaError as e:
            failed += 1
            o["error"] = str(e)
            log(f"  FAILED    {o['side']:4} {o['symbol']:6} {amount}: {e}")
    if failed:
        record["status"] = "partial" if failed < len(orders) else "failed"
    path = out_dir / run / (f"{day}.dry_run.json" if dry_run else f"{day}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2) + "\n")
    export_run(db, run, decisions_dir / f"{run}.jsonl")
    export_guardrails(db, run, decisions_dir.parent / "guardrails" / f"{run}.jsonl")
    record["log_path"] = str(path)
    log(f"log: {path}")
    return record


def status(client, out_dir: Path = OUT_DIR, now: Optional[datetime] = None, log=print) -> dict:
    """Print the paper account and append today's equity to out_dir/nav.csv (one row per day)."""
    now = now or datetime.now(timezone.utc)
    acct = client.account()
    equity = float(acct["equity"])
    log(f"paper account equity ${equity:,.2f}, cash ${float(acct['cash']):,.2f}, status {acct.get('status')}")
    for p in sorted(client.positions(), key=lambda p: -float(p["market_value"])):
        log(f"  {p['symbol']:6} {float(p['market_value']) / equity:6.1%}  ${float(p['market_value']):>11,.2f}  "
            f"P&L ${float(p.get('unrealized_pl') or 0):>9,.2f}")
    day = today_et(now)
    nav = out_dir / "nav.csv"
    nav.parent.mkdir(parents=True, exist_ok=True)
    rows = nav.read_text().splitlines() if nav.exists() else ["date,equity,cash,recorded_at"]
    rows = [x for x in rows if not x.startswith(day + ",")]
    rows.append(f"{day},{equity:.2f},{float(acct['cash']):.2f},{now.isoformat()}")
    nav.write_text("\n".join(rows) + "\n")
    log(f"equity for {day} recorded in {nav}")
    return {"day": day, "equity": equity}
