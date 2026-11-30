import json

import jsonschema
import pytest

from config import RISK_PROFILES
from src.backtester import backtest, load_run
from src.baselines import cap_weights, generate, run_name, write_jsonl
from src.coverage_report import END, START, coverage_markdown, build_coverage_report, write_manifest_section
from src.database import Database
from src.market_caps import (SHARE_COLS, caps_at, cover_count_from_ixbrl, fetch_shares, fetch_splits, load_shares,
                             share_rows_from_facts, shares_at, split_factor, write_csv)
from src.market_features import PortfolioState
from tests.helpers import make_news
from tests.test_baselines import DAYS, TECH, _bar

MOD = RISK_PROFILES["moderate"]


def _fact(val, end, filed, form="10-Q", start=None):
    f = {"val": val, "end": end, "filed": filed, "form": form, "accn": f"acc-{filed}"}
    if start:
        f["start"] = start
    return f


def _facts(dei=(), cs=(), wa=()):
    return {"entityName": "X", "facts": {
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": list(dei)}}},
        "us-gaap": {"CommonStockSharesOutstanding": {"units": {"shares": list(cs)}},
                    "WeightedAverageNumberOfSharesOutstandingBasic": {"units": {"shares": list(wa)}}}}}


def _share(t, shares, end, filed, concept="dei:EntityCommonStockSharesOutstanding", mult=1.0, start=""):
    return {"ticker": t, "concept": concept, "multiplier": mult, "shares": float(shares), "start": start,
            "end": end, "filed": filed, "form": "10-Q", "accn": "a"}


def test_share_rows_keep_periodic_reports_and_concepts():
    rows = share_rows_from_facts("MSFT", _facts(dei=[_fact(7.4e9, "2026-07-20", "2026-07-29"),
                                                     _fact(7.5e9, "2026-04-20", "2026-04-28", form="8-K")],
                                                cs=[_fact(7.3e9, "2026-06-30", "2026-07-29")]))
    assert [(r["concept"], r["shares"]) for r in rows] == [("dei:EntityCommonStockSharesOutstanding", 7.4e9),
                                                          ("us-gaap:CommonStockSharesOutstanding", 7.3e9)]   # 8-K dropped
    ma = share_rows_from_facts("MA", _facts(dei=[_fact(1.2e8, "2010-10-27", "2010-11-02")],
                                            wa=[_fact(9.08e8, "2026-09-30", "2026-10-29", start="2026-07-01")]))
    assert [(r["concept"], r["shares"]) for r in ma] == [("us-gaap:WeightedAverageNumberOfSharesOutstandingBasic", 9.08e8)]
    assert share_rows_from_facts("BRK-B", _facts(wa=[_fact(1.6e6, "2015-09-30", "2015-11-06")])) == []  # read per filing


def test_shares_known_only_after_filing_day():
    shares = {"MSFT": [_share("MSFT", 7.40e9, "2026-04-20", "2026-04-29"),
                       _share("MSFT", 7.43e9, "2026-07-20", "2026-07-29"),
                       _share("MSFT", 7.50e9, "2026-04-20", "2026-09-15")]}   # restated later
    assert shares_at("MSFT", "2026-07-29T00:00:00Z", shares)["shares"] == 7.40e9   # filed that day: not yet known
    assert shares_at("MSFT", "2026-07-30T00:00:00Z", shares)["shares"] == 7.43e9
    assert shares_at("MSFT", "2026-09-15T00:00:00Z", shares)["shares"] == 7.43e9   # restatement invisible until the 16th
    assert shares_at("MSFT", "2026-04-29T00:00:00Z", shares) is None
    # a later preferred concept wins as soon as it exists; the fallback fills in before that
    fb = {"X": [_share("X", 5, "2026-03-31", "2026-04-10", concept="us-gaap:CommonStockSharesOutstanding")]}
    assert shares_at("X", "2026-05-01T00:00:00Z", fb)["shares"] == 5


def test_split_factor_turns_old_share_count_into_true_cap(tmp_path):
    """10-for-1 split with ex-date 08-05: the adjusted bar before it is raw/10, the share count from
    July is pre-split. shares x factor x adjusted close must equal shares x raw close."""
    db = Database(tmp_path / "s.sqlite"); db.initialize()
    raw = {"2026-08-03": 1000.0, "2026-08-04": 1010.0, "2026-08-05": 102.0, "2026-08-06": 103.0}
    for d, px in raw.items():
        db.upsert_bar(_bar("NVDA", d, px / 10 if d < "2026-08-05" else px))     # what adjustment=all returns
    shares = {"NVDA": [_share("NVDA", 2.4e9, "2026-07-15", "2026-07-25")]}
    splits = {"NVDA": [{"ticker": "NVDA", "ex_date": "2026-08-05", "ratio": 10.0}]}
    assert split_factor("NVDA", "2026-07-15", splits) == 10 and split_factor("NVDA", "2026-08-05", splits) == 1
    before = caps_at(db, ["NVDA"], "2026-08-05T00:00:00Z", shares, splits)["NVDA"]
    assert before["cap"] == pytest.approx(2.4e9 * 1010.0)                    # raw close 08-04 x pre-split shares
    after = caps_at(db, ["NVDA"], "2026-08-07T00:00:00Z", shares, splits)["NVDA"]
    assert after["cap"] == pytest.approx(2.4e9 * 10 * 103.0)
    # a post-split filing needs no factor
    shares["NVDA"].append(_share("NVDA", 24.1e9, "2026-08-06", "2026-08-06"))
    assert caps_at(db, ["NVDA"], "2026-08-07T00:00:00Z", shares, splits)["NVDA"]["split_factor"] == 1


def test_cap_weights_follow_caps_with_position_cap():
    w = cap_weights({"A": 60.0, "B": 20.0, "C": 10.0, "D": 10.0}, 0.9, 0.2)
    assert sum(w.values()) == pytest.approx(0.8)          # four names, each capped at 0.2: rest stays in cash
    w = cap_weights({t: float(i + 1) for i, t in enumerate("ABCDEFGH")}, 0.9, 0.2)
    assert sum(w.values()) == pytest.approx(0.9) and max(w.values()) <= 0.2 + 1e-9
    assert w["A"] < w["B"] < w["C"]                         # uncapped names stay in cap order


def _db(tmp_path):
    db = Database(tmp_path / "m.sqlite"); db.initialize()
    drift = {"AVGO": -0.004, "META": 0.0, "MSFT": 0.001, "NVDA": 0.006, "ORCL": 0.002, "QCOM": 0.003}
    for i, d in enumerate(DAYS):
        for t, g in drift.items():
            db.upsert_bar(_bar(t, d, 100 * (1 + g) ** i))
    return db


def test_mcap_baseline_generates_and_backtests(tmp_path):
    db = _db(tmp_path)
    shares = {"AVGO": [_share("AVGO", 3e9, "2026-06-01", "2026-06-10")],
              "META": [_share("META", 2e9, "2026-06-30", "2026-07-30", concept="us-gaap:WeightedAverageNumberOfSharesOutstandingBasic")],
              "MSFT": [_share("MSFT", 2.5e9, "2026-06-01", "2026-06-10")],
              "NVDA": [_share("NVDA", 8e9, "2026-06-01", "2026-06-10")],
              "ORCL": [_share("ORCL", 1e9, "2026-06-01", "2026-06-10")],
              "QCOM": [_share("QCOM", 1e9, "2026-06-01", "2026-06-10")]}
    start, end = DAYS[20], DAYS[44]          # META's count is filed 07-30, inside the window
    props = generate(db, "mcap", start, end, universe="tech", shares=shares, splits={})
    assert props[0]["run"] == run_name("mcap", "tech") == "tech-baseline-mcap-moderate"
    assert [i for i, p in enumerate(props) if not p["hold"]] == [0, 21]
    first = props[0]
    assert "META" not in first["weights"] and "no cap known for META" in first["rationale"]
    assert first["weights"]["NVDA"] == pytest.approx(MOD["max_position"])
    assert first["weights"]["AVGO"] > first["weights"]["ORCL"]
    assert sum(first["weights"].values()) == pytest.approx(1 - MOD["min_cash"])
    assert "META" in props[21]["weights"]
    path = write_jsonl(props, tmp_path / "dec" / f"{first['run']}.jsonl")
    r = backtest(db, load_run(db, first["run"], path.parent), run=first["run"])
    assert r["problems"] == [] and r["universe"] == TECH


def test_mcap_baseline_without_reference_file_says_how_to_fetch(tmp_path, monkeypatch):
    import src.market_caps as mc
    monkeypatch.setattr(mc, "SHARES_CSV", tmp_path / "nope.csv")
    with pytest.raises(FileNotFoundError, match="fetch-caps"):
        load_shares(mc.SHARES_CSV)


def test_csv_roundtrip(tmp_path):
    rows = [_share("MSFT", 7.4e9, "2026-04-20", "2026-04-29")]
    p = write_csv(rows, tmp_path / "s.csv", SHARE_COLS)
    back = load_shares(p)["MSFT"][0]
    assert back["shares"] == 7.4e9 and back["multiplier"] == 1.0 and back["filed"] == "2026-04-29"


class _FakeSec:
    def __init__(self, facts, ciks=None):
        self.facts, self._ciks, self.urls = facts, ciks or {}, []

    def ciks(self):
        return self._ciks

    def get_json(self, url):
        self.urls.append(url)
        return self.facts


def test_fetch_shares_cross_checks_ciks():
    sec = _FakeSec(_facts(dei=[_fact(7.4e9, "2026-07-20", "2026-07-29")]), ciks={"MSFT": 789019, "NVDA": 1})
    rows, warnings = fetch_shares(sec, ["MSFT", "NVDA"])
    assert "CIK0000789019" in sec.urls[0] and "CIK0000000001" in sec.urls[1]
    assert any("NVDA" in w and "differs" in w for w in warnings) and len(rows) == 2


def test_fetch_splits_parses_alpaca_corporate_actions():
    class C:
        calls = []
        def get(self, path, params):
            self.calls.append((path, dict(params)))
            if "page_token" not in params:
                return {"corporate_actions": {"forward_splits": [
                    {"symbol": "NVDA", "old_rate": 1, "new_rate": 10, "ex_date": "2024-06-10"}]}, "next_page_token": "p2"}
            return {"corporate_actions": {"reverse_splits": [
                {"symbol": "BRK.B", "old_rate": 2, "new_rate": 1, "ex_date": "2026-09-01"}]}}
    c = C()
    out = fetch_splits(c, ["NVDA", "BRK-B"], start="2024-01-01", end="2026-11-30")
    assert out == [{"ticker": "BRK-B", "ex_date": "2026-09-01", "ratio": 0.5},
                   {"ticker": "NVDA", "ex_date": "2024-06-10", "ratio": 10.0}]
    assert c.calls[0][0] == "/v1/corporate-actions" and "BRK.B" in c.calls[0][1]["symbols"]


def test_coverage_section_written_and_replaced(tmp_path):
    db = _db(tmp_path)
    db.upsert_news(make_news("n1", f"{DAYS[30]}T12:00:00Z", tickers=["META"]))
    rep = build_coverage_report(db)
    meta = next(r for r in rep if r["ticker"] == "META")
    assert meta["news_count"] == 1 and meta["development_news"] + meta["validation_news"] == 1
    manifest = tmp_path / "data_manifest.md"
    manifest.write_text(f"# Data Manifest\n- a line\n\n## Measured coverage\n{START}\nNot measured yet.\n{END}\n\n- after\n")
    write_manifest_section(db, manifest, now="2026-11-30 00:00 UTC")
    text = manifest.read_text()
    assert "Not measured yet" not in text and "| META | 45 |" in text and text.endswith("- after\n")
    write_manifest_section(db, manifest, now="2026-12-01 00:00 UTC")
    again = manifest.read_text()
    assert again.count(START) == 1 and "2026-12-01" in again and "2026-11-30 00:00" not in again
    assert "validation articles / sessions / days with news" in coverage_markdown([])


def test_portfolio_state_schema_and_sample():
    schema = json.load(open("schemas/portfolio_state.schema.json"))
    jsonschema.validate(json.load(open("data/sample_portfolio_state.json")), schema)
    st = PortfolioState({"MSFT": 0.2, "NVDA": 0.15}, nav=1.02)
    jsonschema.validate({"weights": st.weights, "nav": st.nav}, schema)        # what decision_log stores
    rec = st.to_record("2026-08-12T00:00:00Z", "r", {"nav": 1.02, "peak_nav": 1.03, "drawdown": 0.0097,
                                                      "limit": None, "halted": False}, False)
    jsonschema.validate(rec, schema)
    assert rec["cash"] == pytest.approx(0.65)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"weights": {"MSFT": 1.2}, "nav": 1.0}, schema)


def test_stale_share_counts_are_ignored():
    shares = {"X": [_share("X", 5, "2025-06-30", "2025-07-20"),
                    _share("X", 7, "2026-03-31", "2026-04-20", concept="us-gaap:CommonStockSharesOutstanding")]}
    assert shares_at("X", "2026-05-01T00:00:00Z", shares)["shares"] == 5          # 305 days old: still usable
    assert shares_at("X", "2026-08-15T00:00:00Z", shares)["shares"] == 7          # 411 days: falls back
    assert shares_at("X", "2027-06-01T00:00:00Z", shares) is None                  # everything stale: no cap
    assert shares_at("X", "2026-08-15T00:00:00Z", shares, max_age_days=500)["shares"] == 5


def _ctx(cid, member, instant):
    return (f'<xbrli:context id="{cid}"><xbrli:entity><xbrli:segment><xbrldi:explicitMember '
            f'dimension="us-gaap:StatementClassOfStockAxis">{member}</xbrldi:explicitMember></xbrli:segment>'
            f'</xbrli:entity><xbrli:period><xbrli:instant>{instant}</xbrli:instant></xbrli:period></xbrli:context>')


def _cover(a="480,476", b="1,403,805,594", instant="2026-10-28"):
    return ("<html>" + _ctx("CA", "us-gaap:CommonClassAMember", instant) + _ctx("CB", "us-gaap:CommonClassBMember", instant)
            + f'<ix:nonFraction id="f1" contextRef="CA" name="dei:EntityCommonStockSharesOutstanding" unitRef="U" '
              f'decimals="INF">{a}</ix:nonFraction>'
            + f'<ix:nonFraction name="dei:EntityCommonStockSharesOutstanding" contextRef="CB" unitRef="U">{b}</ix:nonFraction>'
            + '<ix:nonFraction name="us-gaap:Revenues" contextRef="CA" scale="6">9</ix:nonFraction></html>')


BRK_W = {"us-gaap:CommonClassAMember": 1500.0, "us-gaap:CommonClassBMember": 1.0}


def test_cover_count_sums_classes_in_class_b_shares():
    shares, day = cover_count_from_ixbrl(_cover(), BRK_W)
    assert day == "2026-10-28" and shares == 480476 * 1500 + 1403805594
    assert cover_count_from_ixbrl(_cover().replace('contextRef="CB"', 'contextRef="ZZ"'), BRK_W) is None  # class missing


class _FakeSecFilings:
    def __init__(self, html):
        self.html, self.urls = html, []

    def ciks(self):
        return {}

    def get_json(self, url):
        self.urls.append(url)
        return {"filings": {"recent": {"form": ["10-Q", "8-K", "10-Q"], "filingDate": ["2026-11-09", "2026-10-01", "2023-11-06"],
                                       "accessionNumber": ["0001-26-1", "0001-26-2", "0001-23-3"],
                                       "primaryDocument": ["brka-20260930.htm", "x.htm", "old.htm"]}}}

    def get_text(self, url):
        self.urls.append(url)
        return self.html


def test_fetch_shares_reads_berkshire_cover_pages():
    sec = _FakeSecFilings(_cover())
    rows, warnings = fetch_shares(sec, ["BRK-B"])
    assert not any("no per-class" in w for w in warnings) and len(rows) == 1      # 8-K and pre-2024 filing skipped
    r = rows[0]
    assert r["concept"] == "cover:EntityCommonStockSharesOutstandingByClass" and r["filed"] == "2026-11-09"
    assert r["end"] == "2026-10-28" and r["shares"] == 480476 * 1500 + 1403805594 and r["accn"] == "0001-26-1"
    assert "submissions/CIK0001067983" in sec.urls[0] and sec.urls[1].endswith("/1067983/0001261/brka-20260930.htm")
    _, warnings = fetch_shares(_FakeSecFilings("<html></html>"), ["BRK-B"])
    assert any("no per-class" in w for w in warnings) and any("no share counts" in w for w in warnings)
