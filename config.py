"""Shared team configuration; freeze splits and universe before backtesting."""
from pathlib import Path
import os
from dotenv import load_dotenv

LARGE_CAP_CANDIDATES = ['AAPL', 'MSFT', 'NVDA', 'AMZN', 'GOOGL', 'META', 'BRK-B', 'LLY', 'AVGO', 'JPM', 'WMT', 'XOM', 'V', 'MA', 'COST', 'ORCL', 'NFLX', 'JNJ', 'ABBV', 'HD', 'PG', 'BAC', 'KO', 'CRM', 'CVX', 'MRK', 'AMD', 'PEP', 'CSCO', 'ACN', 'MCD', 'LIN', 'TMO', 'ADBE', 'WFC', 'GS', 'CAT', 'IBM', 'GE', 'DIS', 'QCOM', 'TXN', 'INTU', 'AMGN', 'PM', 'UNH']
RANDOM_SEED = 42
TICKERS = ['AMGN', 'AVGO', 'BRK-B', 'CAT', 'COST', 'JNJ', 'LLY', 'MA', 'META', 'MSFT', 'NVDA', 'ORCL', 'PEP', 'QCOM', 'WFC']

# FROZEN 2026-11-23 (team sign-off). Do not change without team agreement. Alpaca news (source fiscal.ai) only exists
# from 2026-04-29, and the LLM (gemini-3.5-flash-lite) has a March 2026 knowledge cutoff,
# so every split starts after both.
DATE_SPLITS = {
    "development": {"start": "2026-05-01", "end": "2026-07-31"},
    "validation": {"start": "2026-08-01", "end": "2026-09-30"},
    "test": {"start": "2026-10-01", "end": "2026-11-20"},
}
# Market benchmark(s): daily bars only (no news, never in the decision universe). Needed by the
# buy-and-hold SPY baseline (src/baselines.py); `backfill --bars-only` fetches them without news.
BENCHMARK_TICKERS = ["SPY"]
TIMEFRAME = "1Day"
PRICE_ADJUSTMENT = "all"
DEFAULT_STOCK_FEED = "iex"
NEWS_PAGE_LIMIT = 50
BARS_PAGE_LIMIT = 10000
MAX_RETRIES = 5
TIMEOUT_SECONDS = 30

# --- LLM stages (Task 2) -------------------------------------------------------
# gemini-3.5-flash-lite (checked 2026-11-23): stable, no shutdown date, free tier free of
# charge, knowledge cutoff March 2026 (some domains January 2025) -> before every split.
# Gemini 2.5 is closed to new API users, and 2.5 Flash reroutes to 3.5 Flash-Lite from
# 2026-12-01. LLMClient refuses any response whose model_version differs from the request.
TRIAGE_MODEL = "gemini-3.5-flash-lite"
EXTRACTOR_MODEL = "gemini-3.5-flash-lite"
# 3.5 Flash-Lite rejects thinking_budget=0 (400); None = model default (no thought tokens
# observed). Controlling Gemini 3 thinking_level needs google-genai > 1.47 / Python >= 3.10.
TRIAGE_THINKING_BUDGET = None
EXTRACTOR_THINKING_BUDGET = None
TRIAGE_BATCH_SIZE = 20          # articles per triage call
TRIAGE_RELEVANT_LEVELS = ("minor", "material")  # triage-v2 grades counted as relevant (drop only "none")
TRIAGE_SAMPLES = 1               # self-consistency samples per batch (1 = single greedy call)
TRIAGE_SAMPLE_TEMPERATURE = 1.0  # used only when TRIAGE_SAMPLES > 1
EXTRACTOR_BATCH_SIZE = 10       # (article, ticker) pairs per extraction call
LLM_MAX_ATTEMPTS = 6
LLM_BASE_DELAY_SECONDS = 5.0  # backoff 5, 10, 20, 40, 60s (Gemini 503 overloads come in spells)
LLM_TIMEOUT_SECONDS = 120
EXPERIMENT_CONDITIONS = 6

# Alpaca symbol spellings (verified 2026-11-23): bars accept BRK.B and reject BRK-B;
# Berkshire news is tagged BRK.A. Everything inside the project uses BRK-B.
ALPACA_BAR_SYMBOLS = {"BRK-B": ["BRK.B"]}
ALPACA_NEWS_SYMBOLS = {"BRK-B": ["BRK.A", "BRK.B"]}
TICKER_ALIASES = {"BRK.A": "BRK-B", "BRK.B": "BRK-B", "BRK/B": "BRK-B", "BRKB": "BRK-B"}

def alpaca_symbols(tickers, mapping):
    return [sym for t in tickers for sym in mapping.get(t, [t])]

def canonical_ticker(symbol):
    s = str(symbol).upper().strip()
    return TICKER_ALIASES.get(s, s)

# --- Decision agent (Task 3) -----------------------------------------------------
DECISION_MODEL = "gemini-3.5-flash-lite"
DECISION_PROMPT_VERSION = "decide-v4"
DECISION_USE_NEWS = True         # False = "same LLM without news" baseline / remove-news robustness test
DECISION_MASK_ENTITIES = False   # True = anonymize names/tickers as CO01..CO15 (H2)
DECISION_RISK_PROFILE = "moderate"
DECISION_UNIVERSE = "all"        # key of UNIVERSE_GROUPS
DECISION_EVENT_LOOKBACK_DAYS = 3
DECISION_MAX_EVENTS = 60
DECISION_MEMORY_SIZE = 5         # past decisions shown to the agent (thesis memory)
DECISION_PRICE_LOOKBACK_BARS = 60
DECISION_REVIEW = "always"       # what-if review round: "always" | "on_violation" | "never"
TRANSACTION_COST_BPS = 5.0       # per unit of traded notional, used by the what-if tool and tracker
# Long-only. min_cash caps gross exposure; max_turnover is one-way, as a fraction of NAV per day;
# vol_ceiling is annualized ex-ante volatility (a warning in the what-if tool, not enforced).
# sector_cap = max weight per GICS sector (see SECTOR_CAP_MODE); max_drawdown = drawdown from the
# rolling NAV peak that halts new buying (sells still allowed) until the portfolio is back inside it.
RISK_PROFILES = {
    "conservative": {"max_position": 0.10, "min_cash": 0.40, "max_turnover": 0.20, "vol_ceiling": 0.12,
                     "sector_cap": 0.25, "max_drawdown": 0.08},
    "moderate": {"max_position": 0.20, "min_cash": 0.10, "max_turnover": 0.35, "vol_ceiling": 0.20,
                 "sector_cap": 0.40, "max_drawdown": 0.12},
    "aggressive": {"max_position": 0.30, "min_cash": 0.00, "max_turnover": 0.60, "vol_ceiling": 0.30,
                   "sector_cap": 0.60, "max_drawdown": 0.20},
}
# The keys decide-v1..v3 were built with; their contexts show only these so cached prompts still match.
LEGACY_RISK_KEYS = ("max_position", "min_cash", "max_turnover", "vol_ceiling")
# GICS sectors of the frozen 15 (META is Communication Services here even though UNIVERSE_GROUPS puts it in tech).
SECTORS = {
    "AVGO": "Information Technology", "MSFT": "Information Technology", "NVDA": "Information Technology",
    "ORCL": "Information Technology", "QCOM": "Information Technology",
    "META": "Communication Services",
    "AMGN": "Health Care", "JNJ": "Health Care", "LLY": "Health Care",
    "BRK-B": "Financials", "MA": "Financials", "WFC": "Financials",
    "CAT": "Industrials", "COST": "Consumer Staples", "PEP": "Consumer Staples",
}
assert sorted(SECTORS) == sorted(TICKERS)
# How sector_cap applies. "off" (PK, 2026-11-30): it does not bear on the primary question (does
# news help?), so it is disabled for now; switch it back on with one of the other modes.
#   "off":             no sector cap (decide-v4 then shows no sector caps or sectors to the agent)
#   "benchmark_floor": cap = max(sector_cap, the sector's equal-weight benchmark share in the run's universe)
#   "strict":          cap = sector_cap everywhere
#   "all_only":        sector cap only in the full 15-stock universe
SECTOR_CAP_MODE = "off"
DRAWDOWN_WINDOW = 20             # decisions in the rolling NAV peak used for the drawdown halt
# Guardrail rules that reject a proposal outright (the portfolio is then left as it was) instead of
# adjusting it. Rules not listed are repaired by projection onto the limits.
REJECT_RULES = ("non_finite", "unknown_ticker")
# Tech vs non-tech comparison on the frozen 15 (team choice 2026-11-23). META is GICS
# Communication Services but grouped with tech here as a heavily covered platform company;
# MA moved from IT to Financials in 2023 and is non-tech here.
UNIVERSE_GROUPS = {
    "all": TICKERS,
    "tech": ["AVGO", "META", "MSFT", "NVDA", "ORCL", "QCOM"],
    "non_tech": ["AMGN", "BRK-B", "CAT", "COST", "JNJ", "LLY", "MA", "PEP", "WFC"],
}
assert sorted(UNIVERSE_GROUPS["tech"] + UNIVERSE_GROUPS["non_tech"]) == sorted(TICKERS)

def load_llm_settings():
    load_dotenv()
    key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError("Set GEMINI_API_KEY in .env")
    return {"api_key": key, "cache_path": Path(os.getenv("LLM_CACHE_PATH", "data/llm_cache.sqlite")),
            "max_attempts": LLM_MAX_ATTEMPTS, "timeout_seconds": LLM_TIMEOUT_SECONDS,
            "base_delay": LLM_BASE_DELAY_SECONDS}

def load_settings():
    load_dotenv()
    key, secret = os.getenv("ALPACA_API_KEY"), os.getenv("ALPACA_API_SECRET")
    if not key or not secret:
        raise RuntimeError("Set ALPACA_API_KEY and ALPACA_API_SECRET in .env")
    return {
        "api_key": key, "api_secret": secret,
        "data_url": os.getenv("ALPACA_DATA_URL", "https://data.alpaca.markets").rstrip("/"),
        "database_path": Path(os.getenv("DATABASE_PATH", "data/market_data.sqlite")),
        "stock_feed": os.getenv("ALPACA_STOCK_FEED", DEFAULT_STOCK_FEED),
    }

# --- Baselines and confidence intervals (Task 5) ---------------------------------
# Momentum and sentiment baselines follow the decision agent's mandate: start from equal weight
# (1 - min_cash)/N, tilt on the signal, cap at max_position (risk profile), long-only.
BASELINE_TILT = 1.0                  # 1.0: strongest name gets 2x equal weight, weakest 0 (before caps)
MOMENTUM_LOOKBACK_BARS = 20          # trailing close-to-close return, bars before as_of only
MOMENTUM_REBALANCE_EVERY = 5         # sessions between momentum rebalances (weekly)
SENTIMENT_LOOKBACK_DAYS = DECISION_EVENT_LOOKBACK_DAYS  # same news window the agent sees
SENTIMENT_REBALANCE_EVERY = 1        # news arrives daily
BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_BLOCK = 5                  # circular moving-block length in sessions (a trading week)
BOOTSTRAP_SEED = RANDOM_SEED
MCAP_REBALANCE_EVERY = 21            # sessions between market-cap rebalances (monthly); caps drift in between

# --- Market caps (market-cap weighted baseline, src/market_caps.py) ---------------
# SEC Central Index Keys of the frozen 15 (cross-checked against SEC's ticker map by fetch-caps).
SEC_CIKS = {
    "AMGN": 318154, "AVGO": 1730168, "BRK-B": 1067983, "CAT": 18230, "COST": 909832,
    "JNJ": 200406, "LLY": 59478, "MA": 1141391, "META": 1326801, "MSFT": 789019,
    "NVDA": 1045810, "ORCL": 1341439, "PEP": 77476, "QCOM": 804328, "WFC": 72971,
}
assert sorted(SEC_CIKS) == sorted(TICKERS)
# Share-count concepts in preference order, with a multiplier into the share class whose price we hold.
MCAP_DEFAULT_CONCEPTS = ["dei:EntityCommonStockSharesOutstanding", "us-gaap:CommonStockSharesOutstanding"]
# A count not read from company facts: the cover page's per-class dei:EntityCommonStockSharesOutstanding,
# read from each 10-Q/10-K's inline XBRL and summed with MCAP_COVER_CLASSES weights (src/market_caps.py).
MCAP_COVER_BY_CLASS = "cover:EntityCommonStockSharesOutstandingByClass"
MCAP_SHARE_CONCEPTS = {
    # Class A + B together (B converts 1:1); the cover page lists each class separately.
    "META": [("us-gaap:WeightedAverageNumberOfSharesOutstandingBasic", 1.0)],
    # Mastercard's undimensioned cover-page count stops in 2010 (later ones are per class); the
    # weighted-average basic count covers Class A + B (B converts 1:1) and is current.
    "MA": [("us-gaap:WeightedAverageNumberOfSharesOutstandingBasic", 1.0)],
    # Berkshire's company facts carry no usable count after 2015 (cover page is per class), so the
    # Class A and Class B cover counts are read from each filing; 1 A = 1500 B, and the price we hold is BRK.B's.
    "BRK-B": [(MCAP_COVER_BY_CLASS, 1.0)],
}
MCAP_COVER_CLASSES = {"BRK-B": {"us-gaap:CommonClassAMember": 1500.0, "us-gaap:CommonClassBMember": 1.0}}
MCAP_COVER_SINCE = "2024-01-01"      # filings read for cover-page counts (one request each)
MCAP_MAX_SHARE_AGE_DAYS = 400        # a share count dated more than this before as_of is ignored (stale)
