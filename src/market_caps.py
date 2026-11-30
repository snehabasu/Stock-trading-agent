"""Point-in-time market capitalizations for the market-cap weighted baseline.

cap(ticker, as_of) = shares known before as_of  x  split factor  x  last adjusted close before as_of

Shares outstanding come from SEC EDGAR XBRL company facts (data.sec.gov/api/xbrl/companyfacts),
which keeps every value with the date its filing was accepted ("filed"). A value is usable at
as_of only if its filing was accepted on a day strictly before as_of's date (as_of is D 00:00Z and
EDGAR gives no time of day, so a filing accepted on D itself is treated as not yet known).
Restated values carry their own later filing date, so a restatement is never seen early.

Which number (config.MCAP_SHARE_CONCEPTS, first concept with a usable value wins):
  default  dei:EntityCommonStockSharesOutstanding (10-K/10-Q cover page, a recent date),
           then us-gaap:CommonStockSharesOutstanding (balance sheet, period end).
  META     us-gaap:WeightedAverageNumberOfSharesOutstandingBasic: Class A + Class B together
           (B converts 1:1 to A); the cover page counts each class separately.
  BRK-B    the same weighted-average count, which Berkshire reports in Class A equivalents,
           x 1500 to express it in Class B shares, because the price we hold is BRK.B's.
Within the latest usable filing the fact with the latest period end is taken (the quarter,
not the year-to-date, when both end on the same day).

Split factor: bars are adjustment=all, i.e. rescaled to today's share basis, while a share count
is on the basis of its own date. With adj_t = raw_t / F(t), where F(t) is the product of split
ratios with ex-date after t, the true cap at t is shares_e x S(e, t] x raw_t = shares_e x F(e) x adj_t
(e = the share count's date). So the share count is multiplied by every split ratio with ex-date
after e. That is an identity, not look-ahead: the result equals the cap computed from unadjusted
prices and the share count known at the time. Splits come from Alpaca's corporate actions API.
Dividend adjustment also scales older adjusted closes down by the cumulative yield since then
(well under 2% over the study window); it is ignored.

Files (data/reference/, committed so every run uses the same numbers):
  shares_outstanding.csv  ticker, concept, multiplier, shares, start, end, filed, form, accn
  splits.csv              ticker, ex_date, ratio  (ratio = new / old, e.g. 10 for a 10-for-1)
Refresh with `python -m src.cli fetch-caps` (needs SEC_USER_AGENT in .env: SEC asks automated
clients for a name and contact email, e.g. "Jane Doe jane@example.edu").
"""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from config import (ALPACA_BAR_SYMBOLS, MCAP_DEFAULT_CONCEPTS, MCAP_SHARE_CONCEPTS, SEC_CIKS, TICKERS, alpaca_symbols,
                    canonical_ticker)

REFERENCE_DIR = Path(__file__).resolve().parent.parent / "data" / "reference"
SHARES_CSV = REFERENCE_DIR / "shares_outstanding.csv"
SPLITS_CSV = REFERENCE_DIR / "splits.csv"
SHARE_COLS = ["ticker", "concept", "multiplier", "shares", "start", "end", "filed", "form", "accn"]
SPLIT_COLS = ["ticker", "ex_date", "ratio"]
SEC_FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F")


def concepts_for(ticker: str) -> List[tuple]:
    """[(taxonomy:concept, multiplier), ...] in preference order."""
    return MCAP_SHARE_CONCEPTS.get(ticker, [(c, 1.0) for c in MCAP_DEFAULT_CONCEPTS])


# ---------- SEC ----------
def share_rows_from_facts(ticker: str, facts: dict) -> List[dict]:
    """Every periodic-report share count for the ticker's configured concepts."""
    rows = []
    for concept, mult in concepts_for(ticker):
        tax, name = concept.split(":")
        units = facts.get("facts", {}).get(tax, {}).get(name, {}).get("units", {})
        for f in units.get("shares", []):
            if f.get("form") not in SEC_FORMS or not f.get("filed") or not f.get("val"):
                continue
            rows.append({"ticker": ticker, "concept": concept, "multiplier": mult, "shares": float(f["val"]),
                         "start": f.get("start", ""), "end": f["end"], "filed": f["filed"],
                         "form": f["form"], "accn": f.get("accn", "")})
    rows.sort(key=lambda r: (r["concept"], r["filed"], r["end"], r["start"]))
    return rows


class SecClient:
    """data.sec.gov allows about 10 requests a second and wants a contact in the User-Agent."""

    def __init__(self, user_agent: str, session=None, pause: float = 0.15):
        import requests
        if not user_agent or "@" not in user_agent:
            raise RuntimeError("Set SEC_USER_AGENT in .env to 'Your Name your@email' (SEC fair-access rule)")
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.pause = pause

    def get_json(self, url: str) -> dict:
        for attempt in range(5):
            r = self.session.get(url, timeout=30)
            if r.status_code in (429, 503) and attempt < 4:
                time.sleep(2 ** attempt); continue
            r.raise_for_status()
            time.sleep(self.pause)
            return r.json()
        raise RuntimeError(f"SEC retries exhausted for {url}")

    def ciks(self) -> Dict[str, int]:
        """SEC's ticker -> CIK map, keyed by our canonical tickers (BRK-B)."""
        data = self.get_json(SEC_TICKERS_URL)
        return {canonical_ticker(v["ticker"]): int(v["cik_str"]) for v in data.values()}


def fetch_shares(sec: SecClient, tickers: Sequence[str] = TICKERS) -> (List[dict], List[str]):
    """Share-count rows for every ticker, plus warnings (CIK mismatches, tickers with no data)."""
    warnings, rows = [], []
    try:
        live = sec.ciks()
    except Exception as e:  # the committed CIKs are enough; the live map is a cross-check
        live = {}
        warnings.append(f"could not read SEC ticker map ({e}); using config.SEC_CIKS")
    for t in tickers:
        cik = SEC_CIKS[t]
        if live.get(t) and live[t] != cik:
            warnings.append(f"{t}: config CIK {cik} differs from SEC's {live[t]}; using SEC's")
            cik = live[t]
        facts = sec.get_json(SEC_FACTS_URL.format(cik=cik))
        got = share_rows_from_facts(t, facts)
        if not got:
            warnings.append(f"{t}: no share counts under {[c for c, _ in concepts_for(t)]} ({facts.get('entityName')})")
        rows += got
    return rows, warnings


# ---------- splits (Alpaca corporate actions) ----------
def fetch_splits(client, tickers: Sequence[str] = TICKERS, start: str = "2024-01-01", end: Optional[str] = None) -> List[dict]:
    """Forward and reverse splits from GET /v1/corporate-actions (data API)."""
    from datetime import date
    params = {"symbols": ",".join(alpaca_symbols(tickers, ALPACA_BAR_SYMBOLS)), "types": "forward_split,reverse_split",
              "start": start, "end": end or date.today().isoformat(), "limit": 1000}
    out = []
    while True:
        payload = client.get("/v1/corporate-actions", params)
        actions = payload.get("corporate_actions", {}) or {}
        for kind in ("forward_splits", "reverse_splits"):
            for s in actions.get(kind, []) or []:
                old, new = float(s.get("old_rate") or 0), float(s.get("new_rate") or 0)
                if old > 0 and new > 0 and s.get("ex_date"):
                    out.append({"ticker": canonical_ticker(s["symbol"]), "ex_date": s["ex_date"], "ratio": new / old})
        token = payload.get("next_page_token")
        if not token:
            break
        params["page_token"] = token
    return sorted({(r["ticker"], r["ex_date"]): r for r in out}.values(), key=lambda r: (r["ticker"], r["ex_date"]))


# ---------- files ----------
def write_csv(rows: Iterable[dict], path: Path, cols: Sequence[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})
    return path


def load_shares(path=SHARES_CSV) -> Dict[str, List[dict]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python -m src.cli fetch-caps` (needs SEC_USER_AGENT in .env)")
    out: Dict[str, List[dict]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["shares"], r["multiplier"] = float(r["shares"]), float(r["multiplier"] or 1)
            out.setdefault(r["ticker"], []).append(r)
    return out


def load_splits(path=SPLITS_CSV) -> Dict[str, List[dict]]:
    path = Path(path)
    out: Dict[str, List[dict]] = {}
    if not path.exists():
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            r["ratio"] = float(r["ratio"])
            out.setdefault(r["ticker"], []).append(r)
    return out


# ---------- point-in-time lookup ----------
def shares_at(ticker: str, as_of: str, shares: Dict[str, List[dict]]) -> Optional[dict]:
    """The share count known before as_of's date: the first configured concept with a fact filed
    strictly before that date; within it, the latest filing, then the latest period end."""
    day = as_of[:10]
    rows = shares.get(ticker, [])
    for concept, _ in concepts_for(ticker):
        known = [r for r in rows if r["concept"] == concept and r["filed"] < day]
        if known:
            return max(known, key=lambda r: (r["filed"], r["end"], r["start"]))
    return None


def split_factor(ticker: str, after: str, splits: Dict[str, List[dict]]) -> float:
    """Product of split ratios with ex-date after `after` (puts a share count on the adjusted basis)."""
    f = 1.0
    for s in splits.get(ticker, []):
        if s["ex_date"] > after:
            f *= s["ratio"]
    return f


def caps_at(db, tickers: Sequence[str], as_of: str, shares=None, splits=None) -> Dict[str, Optional[dict]]:
    """{ticker: {"cap", "shares", "close", "split_factor", "filed", "end", "concept"} or None}.
    Uses only filings accepted before as_of's date and the last bar stamped before as_of."""
    from src.market_features import load_bars
    shares = load_shares() if shares is None else shares
    splits = load_splits() if splits is None else splits
    bars = load_bars(db, tickers, as_of, 1)
    out = {}
    for t in tickers:
        s = shares_at(t, as_of, shares)
        if not s or not bars[t] or not bars[t][-1]["close"]:
            out[t] = None
            continue
        f = split_factor(t, s["end"], splits)
        n = s["shares"] * s["multiplier"] * f
        out[t] = {"cap": n * bars[t][-1]["close"], "shares": n, "close": bars[t][-1]["close"], "split_factor": f,
                  "filed": s["filed"], "end": s["end"], "concept": s["concept"]}
    return out
