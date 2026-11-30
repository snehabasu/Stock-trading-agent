import argparse, json, os
from datetime import datetime, timezone, date
from pathlib import Path
from dotenv import load_dotenv
from config import BENCHMARK_TICKERS, TICKERS, DATE_SPLITS, load_settings, load_llm_settings
from src.database import Database

INGEST = ["init-db", "backfill", "update", "coverage", "fetch-caps"]
LLM = ["run-day", "run-window", "run-range", "label-sample", "label-eval", "estimate-calls", "cache-stats",
       "decide", "audit-decisions", "evaluate-runs", "backtest", "baseline", "review-sample", "review-score", "dashboard"]
PAPER = ["paper-trade", "paper-status"]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=INGEST+LLM+PAPER)
    p.add_argument("--start",default=None)
    p.add_argument("--end",default=None)
    p.add_argument("--date",help="run-day: UTC calendar day YYYY-MM-DD")
    p.add_argument("--out",help="run-day/run-window/label-sample: output path")
    p.add_argument("--labels",default="data/labels/triage_labels.csv")
    p.add_argument("--n",type=int,default=50)
    p.add_argument("--triage-version",default=None,help="triage prompt version, e.g. triage-v1 (default: latest)")
    p.add_argument("--samples",type=int,default=None,help="self-consistency samples for triage (default: config)")
    p.add_argument("--no-news",action="store_true",help="decide: same LLM without news (baseline / remove-news test)")
    p.add_argument("--mask",action="store_true",help="decide: anonymize companies and tickers (H2)")
    p.add_argument("--perturb",default=None,choices=["shuffle","contradict","duplicate"],
                   help="decide/audit-decisions/evaluate-runs: robustness test on the news (src/perturb.py); "
                        "gets its own run name")
    p.add_argument("--profile",default=None,help="decide: risk profile (conservative|moderate|aggressive)")
    p.add_argument("--universe",default=None,help="decide: universe group (all|tech|non_tech)")
    p.add_argument("--decision-model",default=None,
                   help="decide/audit-decisions/evaluate-runs: decision LLM (default: config.DECISION_MODEL); "
                        "events still come from config.EXTRACTOR_MODEL")
    p.add_argument("--allow-test",action="store_true",help="decide: allow test-split dates (final evaluation only)")
    p.add_argument("--run",default=None,action="append",
                   help="audit-decisions/evaluate-runs: run name (repeatable for evaluate-runs; default: from the flags above)")
    p.add_argument("--hold-mode",default="no_trade",choices=["no_trade","rebalance"],
                   help="backtest: no_trade = a hold trades nothing; rebalance = paper-tracker convention")
    p.add_argument("--mark-through",default=None,help="backtest: keep marking the last portfolio to this date")
    p.add_argument("--decisions-dir",default="data/decisions",help="backtest: stored proposals (<run>.jsonl)")
    p.add_argument("--backtests-dir",default="data/backtests",help="dashboard: backtest NAV CSVs (<run>.csv)")
    p.add_argument("--reconcile",action="store_true",help="backtest: compare NAVs with the paper tracker (needs decision_log)")
    p.add_argument("--ci",action="store_true",
                   help="backtest: bootstrap CIs per run, news minus no-news, and every agent run minus every baseline run")
    p.add_argument("--samples-ci",type=int,default=None,help="backtest --ci: bootstrap resamples (default: config)")
    p.add_argument("--block",type=int,default=None,help="backtest --ci: block length in sessions (default: config)")
    p.add_argument("--baseline",action="append",default=None,choices=["spy","momentum","sentiment","mcap"],
                   help="baseline: which baselines to generate (repeatable; default: all four)")
    p.add_argument("--per-pair",type=int,default=12,
                   help="review-sample: trading days sampled from each news/no-news run pair")
    p.add_argument("--sheet",action="append",default=None,
                   help="review-score: a filled review sheet (repeatable; one file per reviewer and sheet)")
    p.add_argument("--key",default=None,help="review-score: the key_DO_NOT_OPEN.csv written by review-sample")
    p.add_argument("--bars-only",action="store_true",help="backfill/update: fetch bars only (e.g. to add SPY), skip news")
    p.add_argument("--write-manifest",nargs="?",const="data_manifest.md",default=None,
                   help="coverage: also write the measured table into data_manifest.md (or the given file)")
    p.add_argument("--if-missing",action="store_true",help="fetch-caps: do nothing if data/reference/shares_outstanding.csv exists")
    p.add_argument("--submit",action="store_true",
                   help="paper-trade: really submit orders to the Alpaca PAPER account (default: dry run, prints them)")
    p.add_argument("--skip-refresh",action="store_true",
                   help="paper-trade: do not fetch news/bars or run triage/extraction first")
    p.add_argument("--min-trade",type=float,default=None,help="paper-trade: skip trades smaller than this many dollars")
    p.add_argument("--live",action="store_true",help="also require ingested_at <= window end")
    p.add_argument("--relevance-rate",type=float,default=0.5)
    p.add_argument("--articles-per-day",type=float,default=None)
    p.add_argument("--triage-rpd",type=int,default=None)
    p.add_argument("--extract-rpd",type=int,default=None)
    a=p.parse_args(); load_dotenv()
    db=Database(Path(os.getenv("DATABASE_PATH","data/market_data.sqlite"))); db.initialize()
    if a.command=="init-db": print(f"Initialized {db.path}"); return
    if a.command in INGEST: return run_ingest(a, db)
    if a.command in PAPER: return run_paper(a, db)
    return run_llm(a, db)

def run_ingest(a, db):
    from src.alpaca_client import AlpacaClient
    from src.news_collector import collect_news
    from src.price_collector import collect_bars
    from src.coverage_report import print_coverage_report, write_manifest_section
    if a.command=="coverage":  # reads the local database only; no API keys needed
        print_coverage_report(db)
        if a.write_manifest: print(f"Coverage table written to {write_manifest_section(db,a.write_manifest)}")
        return
    if a.command=="fetch-caps": return run_fetch_caps(a)
    s=load_settings()
    client=AlpacaClient(s["api_key"],s["api_secret"],s["data_url"])
    start=a.start or DATE_SPLITS["development"]["start"]
    end=date.today().isoformat() if a.command=="update" else (a.end or DATE_SPLITS["test"]["end"])
    # SPY (BENCHMARK_TICKERS) gets bars only: it is a benchmark, not a news/decision ticker
    jobs=[("news",lambda:collect_news(db,client,TICKERS,start,end)),
          ("bars",lambda:collect_bars(db,client,TICKERS+BENCHMARK_TICKERS,start,end,s["stock_feed"]))]
    if a.bars_only: jobs=jobs[1:]
    for kind,job in jobs:
        started=datetime.now(timezone.utc).isoformat()
        try:
            seen,inserted=job()
            db.log_run(kind,started,datetime.now(timezone.utc).isoformat(),seen,inserted,"success")
            print(f"{kind}: seen={seen}, inserted={inserted}")
        except Exception as e:
            db.log_run(kind,started,datetime.now(timezone.utc).isoformat(),0,0,"failed",str(e)); raise

def run_paper(a, db):
    from dataclasses import replace
    from src.paper_trading import (LIVE_RUN_TAG, MIN_TRADE_DOLLARS, AlpacaPaperClient, check_paper_url, refresh_inputs,
                                   run_paper_day, status)
    # Paper keys can differ from the market-data keys; ALPACA_PAPER_API_KEY/SECRET win if set.
    key=os.getenv("ALPACA_PAPER_API_KEY") or os.getenv("ALPACA_API_KEY")
    secret=os.getenv("ALPACA_PAPER_API_SECRET") or os.getenv("ALPACA_API_SECRET")
    if not (key and secret): raise SystemExit("Set ALPACA_API_KEY/ALPACA_API_SECRET (or ALPACA_PAPER_API_*) in .env")
    client=AlpacaPaperClient(key,secret,check_paper_url(os.getenv("ALPACA_TRADING_URL","https://paper-api.alpaca.markets")))
    if a.command=="paper-status": status(client); return
    if a.allow_test: raise SystemExit("paper-trade never trades test-split dates")
    from src.alpaca_client import AlpacaClient
    from src.llm_client import build_llm_client
    llm=build_llm_client(load_llm_settings())
    cfg=replace(decision_config(a),run_tag=LIVE_RUN_TAG)
    refresh=None
    if not a.skip_refresh:
        s=load_settings()
        data=AlpacaClient(s["api_key"],s["api_secret"],s["data_url"])
        refresh=lambda day: refresh_inputs(db,llm,data,day,cfg.event_lookback_days,s["stock_feed"])
    r=run_paper_day(db,llm,client,cfg,dry_run=not a.submit,min_trade=a.min_trade or MIN_TRADE_DOLLARS,refresh=refresh)
    if not a.submit and r.get("status")=="dry_run": print("Dry run only. Add --submit to send these orders to the paper account.")
    raise SystemExit(1 if r.get("status") in ("partial","failed") else 0)

def run_fetch_caps(a):
    import os
    from src.alpaca_client import AlpacaClient
    from src.market_caps import (SHARE_COLS, SHARES_CSV, SPLIT_COLS, SPLITS_CSV, SecClient, fetch_shares, fetch_splits,
                                 write_csv)
    if a.if_missing and SHARES_CSV.exists():
        print(f"{SHARES_CSV} exists; not refetching (drop --if-missing to refresh)"); return
    rows,warnings=fetch_shares(SecClient(os.getenv("SEC_USER_AGENT","")))
    write_csv(rows,SHARES_CSV,SHARE_COLS)
    s=load_settings()
    splits=fetch_splits(AlpacaClient(s["api_key"],s["api_secret"],s["data_url"]),start=a.start or "2024-01-01")
    write_csv(splits,SPLITS_CSV,SPLIT_COLS)
    for w in warnings: print(f"warning: {w}")
    print(f"{len(rows)} share counts -> {SHARES_CSV}; {len(splits)} splits -> {SPLITS_CSV}")
    for sp in splits: print(f"  split {sp['ticker']} ex {sp['ex_date']} ratio {sp['ratio']:g}")
    from src.market_caps import caps_at, load_shares, load_splits
    db=Database(Path(os.getenv("DATABASE_PATH","data/market_data.sqlite")))
    as_of=f"{date.today().isoformat()}T00:00:00Z"
    caps=caps_at(db,TICKERS,as_of,load_shares(),load_splits())
    print(f"Sanity check, implied caps at the last bar before {as_of[:10]} (compare with a quote site):")
    for t,c in sorted(caps.items(),key=lambda kv:-(kv[1] or {}).get("cap",0)):
        print(f"  {t:6} " + (f"${c['cap']/1e9:>8,.0f}B  shares {c['shares']/1e6:,.0f}M x close {c['close']:.2f}"
                            f"  ({c['concept'].split(':')[1]}, filed {c['filed']})" if c else "no cap (no shares or no bars)"))

def run_llm(a, db):
    if a.command=="estimate-calls":
        from src.call_estimate import estimate, format_estimate
        r=estimate(db,relevance_rate=a.relevance_rate,articles_per_day=a.articles_per_day)
        print(format_estimate(r,a.triage_rpd,a.extract_rpd)); return
    if a.command=="label-sample":
        from src.labeling import sample_for_labeling, write_label_csv
        start=a.start or DATE_SPLITS["development"]["start"]
        end=a.end or DATE_SPLITS["development"]["end"]
        rows=sample_for_labeling(db,f"{start}T00:00:00Z",f"{end}T23:59:59Z",n=a.n)
        out=Path(a.out or a.labels)
        if out.exists(): raise SystemExit(f"{out} exists; refusing to overwrite labels (pass --out)")
        write_label_csv(rows,out); print(f"Wrote {len(rows)} pairs to {out}; fill the 'relevant' column (1/0)"); return
    if a.command=="evaluate-runs":
        from src.evaluate_runs import evaluate, format_evaluation
        print(format_evaluation(evaluate(db,a.run or [decision_config(a).run_name],a.start,a.end))); return
    if a.command=="backtest":
        return run_backtest(a, db)
    if a.command=="baseline":
        return run_baseline(a, db)
    if a.command in ("review-sample","review-score"):
        return run_review(a, db)
    if a.command=="dashboard":
        from src.dashboard import build
        out=build(a.out or "results/dashboard.html",backtests_dir=a.backtests_dir,
                  guardrails_dir=str(Path(a.decisions_dir).parent/"guardrails"),db=db,runs=a.run,
                  samples=a.samples_ci,block=a.block)
        print(f"Dashboard written to {out} (open it in a browser)"); return
    from src.llm_client import ResponseCache, build_llm_client
    s=load_llm_settings()
    if a.command=="cache-stats":
        for row in ResponseCache(s["cache_path"]).stats(): print(row)
        return
    if a.command=="audit-decisions":
        from src.decision_audit import audit_run, format_audit
        report=audit_run(db,(a.run or [decision_config(a).run_name])[0],a.start,a.end)
        print(format_audit(report)); raise SystemExit(1 if report["problems"] else 0)
    llm=build_llm_client(s)
    if a.command=="decide":
        return run_decide(a, db, llm)
    if a.command=="run-range":
        return run_range(a, db, llm)
    if a.command=="label-eval":
        from src.labeling import evaluate_triage, format_report
        kw={"version":a.triage_version} if a.triage_version else {}
        if a.samples: kw["samples"]=a.samples
        report=evaluate_triage(db,llm,a.labels,**kw)
        print(format_report(report))
        out=Path(a.out or "results/triage_eval.json"); out.parent.mkdir(parents=True,exist_ok=True)
        from src.dashboard import jsonable
        out.write_text(json.dumps(jsonable(report),indent=2)+"\n")  # read by `dashboard`
        print(f"Report saved to {out}"); return
    from src.event_pipeline import run_window, utc_day_window
    if a.command=="run-day":
        if not a.date: raise SystemExit("run-day needs --date YYYY-MM-DD")
        start,end=utc_day_window(date.fromisoformat(a.date))
    else:
        if not (a.start and a.end): raise SystemExit("run-window needs --start and --end (ISO, UTC)")
        start,end=a.start,a.end
    result=run_window(db,llm,start,end,require_ingested_before=a.live,triage_version=a.triage_version,
                      triage_samples=a.samples)
    text=json.dumps(result["events"],indent=2)
    if a.out:
        Path(a.out).parent.mkdir(parents=True,exist_ok=True); Path(a.out).write_text(text+"\n")
    else:
        print(text)
    print(f"window {result['window_start']} -> {result['window_end']}: {result['articles']} articles, "
          f"{result['pairs_triaged']} pairs triaged, {result['pairs_relevant']} relevant, "
          f"{len(result['events'])} events; API calls={result['api_calls']}, cache hits={result['cache_hits']}",
          flush=True, file=__import__("sys").stderr)

def run_backtest(a, db):
    from src.backtester import backtest, format_results, load_run, reconcile, write_csv
    out_dir=Path(a.out or "data/backtests")
    results,recon=[],{}
    for run in a.run or [decision_config(a).run_name]:
        r=backtest(db,load_run(db,run,a.decisions_dir),run=run,hold_mode=a.hold_mode,
                   mark_through=a.mark_through,start=a.start,end=a.end)
        write_csv(r,out_dir/f"{run}.csv"); results.append(r)
        if a.reconcile and "-baseline-" not in run:  # baselines have no paper-tracker rows to reconcile against
            from src.evaluate_runs import nav_series
            recon[run]=reconcile(r,nav_series(db,run,a.start,a.end))
    print(format_results(results,recon))
    if a.ci:
        print(ci_report(results,a))
    print(f"\nDaily NAV written to {out_dir}/<run>.csv")
    raise SystemExit(1 if any(r["problems"] for r in results) else 0)

def ci_report(results, a):
    from src.backtester import news_pairs
    from src.bootstrap import compare, format_cis, run_cis
    kw={k:v for k,v in (("samples",a.samples_ci),("block",a.block)) if v}
    per_run=[run_cis(r,**kw) for r in results if r["summary"]["days"]>=2]
    by_run={r["run"]:r for r in results}
    pairs=[(p["a"],p["b"]) for p in news_pairs(results)]
    agents=[r for r in results if "-baseline-" not in r["run"]]
    pairs+=[(x["run"],b["run"]) for x in agents for b in results if "-baseline-" in b["run"]]
    comps=[c for c in (compare(by_run[x],by_run[y],**kw) for x,y in pairs) if c]
    return format_cis(per_run,comps)

def run_baseline(a, db):
    from src.baselines import BASELINES, generate, write_jsonl
    if not (a.start and a.end): raise SystemExit("baseline needs --start and --end (YYYY-MM-DD)")
    universe,profile=a.universe or "all",a.profile or "moderate"
    for name in a.baseline or list(BASELINES):
        props=generate(db,name,a.start,a.end,universe=universe,profile=profile)
        path=write_jsonl(props,Path(a.decisions_dir)/f"{props[0]['run']}.jsonl")
        trades=sum(1 for p in props if not p["hold"])
        print(f"{props[0]['run']}: {len(props)} proposals ({trades} rebalances) -> {path}")
    print("Score them with: python -m src.cli backtest --run <agent run> --run <baseline run> ... --ci")

def run_review(a, db):
    from src.review_rubric import format_summary, sample_for_review, summarize_reviews, write_review_files
    if a.command=="review-score":
        if not (a.sheet and a.key): raise SystemExit("review-score needs --sheet (repeatable) and --key")
        print(format_summary(summarize_reviews(a.sheet,a.key))); return
    sheets=sample_for_review(a.decisions_dir,a.run,days_per_pair=a.per_pair,db=db)
    out=Path(a.out or "data/reviews/round1")
    try: paths=write_review_files(sheets,out)
    except FileExistsError as e: raise SystemExit(str(e))
    print(f"Wrote {len(sheets['reasoning'])} decisions to {paths['reasoning']} and {paths['evidence']}; "
          f"key in {paths['key']} (reviewers must not open it). Rubric: docs/review_rubric.md")

def decision_config(a):
    from dataclasses import replace
    from src.decision_agent import DecisionConfig
    cfg=DecisionConfig()
    over={}
    if a.no_news: over["use_news"]=False
    if a.mask: over["mask"]=True
    if getattr(a,"perturb",None): over["news_perturb"]=a.perturb
    if a.profile: over["profile"]=a.profile
    if a.universe: over["universe"]=a.universe
    if a.decision_model: over["model"]=a.decision_model
    return replace(cfg,**over)

def run_decide(a, db, llm):
    import sys
    from src.decision_agent import run_decisions
    if not (a.start and a.end): raise SystemExit("decide needs --start and --end (YYYY-MM-DD)")
    cfg=decision_config(a)
    print(f"run {cfg.run_name}",file=sys.stderr)
    def show(day,r):
        p=r["proposal"]
        held=", ".join(f"{t} {w:.0%}" for t,w in p["weights"].items()) or "all cash"
        print(f"{day} {'HOLD' if p['hold'] else 'TRADE'} cash {p['cash']:.0%} | {held} | cites {len(p['cited_article_ids'])}"
              f"{' | adjusted' if r['adjustments'] else ''} | calls={r['api_calls']} hits={r['cache_hits']}",flush=True)
    run_decisions(db,llm,cfg,a.start,a.end,allow_test=a.allow_test,on_day=show,day_retries=DAY_RETRIES,
                  day_wait_seconds=DAY_WAIT_SECONDS)

DAY_RETRIES, DAY_WAIT_SECONDS = 5, 120  # run-range/decide: extra patience for Gemini 503 spells

def run_range(a, db, llm):
    import sys
    from datetime import date, timedelta
    from src.event_pipeline import run_window, utc_day_window
    import time
    from src.llm_client import QuotaExhaustedError, RetriesExhaustedError
    if not (a.start and a.end): raise SystemExit("run-range needs --start and --end (YYYY-MM-DD)")
    d,end=date.fromisoformat(a.start),date.fromisoformat(a.end)
    while d<=end:
        for attempt in range(1,DAY_RETRIES+1):
            try:
                r=run_window(db,llm,*utc_day_window(d),require_ingested_before=a.live,
                             triage_version=a.triage_version,triage_samples=a.samples)
                break
            except QuotaExhaustedError as e:
                raise SystemExit(f"{d}: daily quota exhausted; rerun the same command after the reset ({e})")
            except RetriesExhaustedError as e:
                if attempt==DAY_RETRIES: raise
                print(f"{d}: Gemini unavailable ({str(e)[-60:]}); attempt {attempt}/{DAY_RETRIES}, waiting {DAY_WAIT_SECONDS}s, "
                      f"finished batches stay cached",file=sys.stderr,flush=True)
                time.sleep(DAY_WAIT_SECONDS)
        print(f"{d}: {r['articles']} articles, {r['pairs_relevant']}/{r['pairs_triaged']} relevant, "
              f"{len(r['events'])} events | calls={r['api_calls']} hits={r['cache_hits']}",flush=True)
        d+=timedelta(days=1)

if __name__=="__main__": main()
