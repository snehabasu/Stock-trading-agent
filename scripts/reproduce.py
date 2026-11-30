"""One-command reproduction: fresh clone + .env -> every validation result.

    python scripts/reproduce.py                # validation split, every stage
    python scripts/reproduce.py --dry-run      # print the commands only
    python scripts/reproduce.py --from decide  # resume at a stage (LLM calls are cached, reruns are free)
    python scripts/reproduce.py --only backtest --only label-eval
    python scripts/reproduce.py --only dashboard   # rebuild results/<split>/dashboard.html only

The test split (2026-10-01..2026-11-20) is never run by default. It runs only with
    python scripts/reproduce.py --split test --confirm-test
and the decision stage then passes --allow-test. Run it once, for the final evaluation.

Every stage calls `python -m src.cli ...`, so this file adds no logic of its own: it fixes the
order, the dates and the flags. Each stage's output is saved to results/<split>/<NN>-<stage>.log,
and results/<split>/manifest.json records the git commit, the config and package versions.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import (DATE_SPLITS, DECISION_EVENT_LOOKBACK_DAYS, DECISION_MODEL, DECISION_PROMPT_VERSION, DECISION_RISK_PROFILE,  # noqa: E402
                    EXTRACTOR_MODEL, TRIAGE_MODEL)

NEWS_START = "2026-04-29"        # Alpaca news (fiscal.ai) returns nothing earlier
BACKFILL_END = "2026-11-21"      # same end as the README backfill; covers the test split
UNIVERSES = ("tech", "non_tech")
NEWS_MODES = (("news", []), ("nonews", ["--no-news"]))
MASK_MODES = (("named", []), ("masked", ["--mask"]))

# --- Robustness variants (shuffle / contradict / duplicate news) ------------------------------
# Another branch adds robustness flags to `decide`. Register each variant here once its flag
# exists, e.g. {"name": "shuffle", "flags": ["--robustness", "shuffle"]}. The `robustness` stage
# runs decide + audit for every news run with those flags added, then backtests each variant
# against its unperturbed twin. The variant's run name must be what `audit-decisions` derives
# from the same flags; set "run_suffix" if the flag appends one (e.g. "-shuffle").
ROBUSTNESS_VARIANTS: list[dict] = []


def split_dates(split: str) -> tuple[str, str]:
    s = DATE_SPLITS[split]
    return s["start"], s["end"]


def event_window(start: str, end: str, lookback_days: int = DECISION_EVENT_LOOKBACK_DAYS) -> tuple[str, str]:
    """Days whose events the decision window needs: decisions at D 00:00 UTC see the previous
    `lookback_days` UTC days, so events run from start - lookback to end - 1 (README: 07-29..09-29)."""
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    return (s - timedelta(days=lookback_days)).isoformat(), (e - timedelta(days=1)).isoformat()


def run_name(universe: str, news: str, mask: str, profile: str = DECISION_RISK_PROFILE,
             prompt: str = DECISION_PROMPT_VERSION, suffix: str = "") -> str:
    """Same rule as DecisionConfig.run_name for the default model and guardrails."""
    return f"{universe}-{news}-{mask}-{profile}-{prompt}{suffix}"


def agent_runs(universe: str | None = None) -> list[tuple[str, list[str]]]:
    """(run name, decide flags) for the 8 runs: universe x news/no-news x named/masked."""
    out = []
    for u in UNIVERSES if universe is None else (universe,):
        for news, nflags in NEWS_MODES:
            for mask, mflags in MASK_MODES:
                out.append((run_name(u, news, mask), ["--universe", u, *nflags, *mflags]))
    return out


def baseline_runs(universe: str) -> list[str]:
    return ["spy-baseline-buyhold", f"{universe}-baseline-momentum-{DECISION_RISK_PROFILE}",
            f"{universe}-baseline-sentiment-{DECISION_RISK_PROFILE}", f"{universe}-baseline-mcap-{DECISION_RISK_PROFILE}"]


def cli(*args: str) -> list[str]:
    return [sys.executable, "-m", "src.cli", *args]


def build_stages(split: str, skip_tests: bool = False, dashboard: bool = True) -> list[tuple[str, list[list[str]]]]:
    """Ordered (stage, [commands]). Pure function, so tests can check the plan without running it."""
    start, end = split_dates(split)
    ev_start, ev_end = event_window(start, end)
    rng = ["--start", start, "--end", end]
    test = ["--allow-test"] if split == "test" else []
    stages: list[tuple[str, list[list[str]]]] = []

    stages.append(("init-db", [cli("init-db")]))
    if not skip_tests:
        stages.append(("tests", [[sys.executable, "-m", "pytest", "-q"]]))
    # news from NEWS_START plus bars for TICKERS + SPY (BENCHMARK_TICKERS) in one call; the measured
    # coverage goes into data_manifest.md; share counts for the market-cap baseline are fetched only
    # if data/reference/shares_outstanding.csv is not committed yet
    stages.append(("backfill", [cli("backfill", "--start", NEWS_START, "--end", BACKFILL_END),
                                cli("coverage", "--write-manifest"), cli("fetch-caps", "--if-missing")]))
    stages.append(("events", [cli("run-range", "--start", ev_start, "--end", ev_end)]))
    stages.append(("decide", [cli("decide", *rng, *flags, *test) for _, flags in agent_runs()]))
    stages.append(("audit", [cli("audit-decisions", *rng, *flags) for _, flags in agent_runs()]))
    runs = [r for r, _ in agent_runs()]
    stages.append(("evaluate", [cli("evaluate-runs", *rng, *[x for r in runs for x in ("--run", r)])]))
    stages.append(("baselines", [cli("baseline", *rng, "--universe", u) for u in UNIVERSES]))
    bt = []
    for u in UNIVERSES:  # one table per universe: its 4 agent runs (news pairs) + SPY + its baselines
        names = [r for r, _ in agent_runs(u)] + baseline_runs(u)
        bt.append(cli("backtest", *rng, "--reconcile", "--ci", *[x for r in names for x in ("--run", r)]))
    stages.append(("backtest", bt))
    stages.append(("label-eval", [cli("label-eval")]))

    if ROBUSTNESS_VARIANTS:
        cmds = []
        for v in ROBUSTNESS_VARIANTS:
            for u in UNIVERSES:
                for mask, mflags in MASK_MODES:
                    flags = ["--universe", u, *mflags, *v["flags"]]
                    cmds.append(cli("decide", *rng, *flags, *test))
                    cmds.append(cli("audit-decisions", *rng, *flags))
                    base = run_name(u, "news", mask)
                    pert = run_name(u, "news", mask, suffix=v.get("run_suffix", ""))
                    cmds.append(cli("backtest", *rng, "--ci", "--run", base, "--run", pert))
        stages.append(("robustness", cmds))
    if dashboard:  # optional, no API calls: one HTML page from the CSVs, guardrail logs and label-eval
        shown = runs + [b for u in UNIVERSES for b in baseline_runs(u)]
        shown += [run_name(u, "news", m, suffix=v.get("run_suffix", ""))
                  for v in ROBUSTNESS_VARIANTS for u in UNIVERSES for m, _ in MASK_MODES]
        shown = list(dict.fromkeys(shown))  # SPY is in both universes; older runs' CSVs stay out
        stages.append(("dashboard", [cli("dashboard", "--out", f"results/{split}/dashboard.html",
                                         *[x for r in shown for x in ("--run", r)])]))
    return stages


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def pkg_version(name: str) -> str:
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return "not installed"


def write_manifest(out_dir: Path, split: str, stages: list[str]) -> None:
    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "split": split, "dates": DATE_SPLITS[split], "stages": stages,
        "git_commit": git("rev-parse", "HEAD"), "git_describe": git("describe", "--tags", "--always", "--dirty"),
        "git_dirty": bool(git("status", "--porcelain")),
        "python": platform.python_version(),
        "packages": {p: pkg_version(p) for p in ("google-genai", "requests", "jsonschema", "python-dotenv")},
        "models": {"triage": TRIAGE_MODEL, "extractor": EXTRACTOR_MODEL, "decision": DECISION_MODEL},
        "decision_prompt": DECISION_PROMPT_VERSION, "profile": DECISION_RISK_PROFILE,
        "agent_runs": [r for r, _ in agent_runs()],
        "robustness_variants": ROBUSTNESS_VARIANTS,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def preflight(split: str) -> None:
    env = ROOT / ".env"
    if not env.exists():
        raise SystemExit("No .env found: cp .env.example .env and fill ALPACA_API_KEY, ALPACA_API_SECRET, GEMINI_API_KEY")
    text = env.read_text()
    missing = [k for k in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "GEMINI_API_KEY")
               if f"{k}=" not in text or f"{k}=your_" in text]
    if missing:
        raise SystemExit(f".env still has placeholders for: {', '.join(missing)}")
    sec_ua = next((line.split("=", 1)[1].strip().strip("'\"") for line in text.splitlines()
                   if line.startswith("SEC_USER_AGENT=")), "")
    if not (ROOT / "data" / "reference" / "shares_outstanding.csv").exists() and "@" not in sec_ua:
        raise SystemExit("data/reference/shares_outstanding.csv is missing; set SEC_USER_AGENT='Your Name your@email' "
                         "in .env so the backfill stage can fetch share counts (market-cap baseline)")
    v = pkg_version("google-genai")
    if v != "not installed" and int(v.split(".")[0]) >= 3:
        raise SystemExit(f"google-genai {v} is installed; this project needs <3 (pip install -r requirements.txt)")
    if git("status", "--porcelain"):
        print("warning: working tree has uncommitted changes; the manifest records git_dirty=true", file=sys.stderr)


def run_cmd(cmd: list[str], log) -> int:
    shown = " ".join(cmd[1:] if cmd[0] == sys.executable else cmd)
    print(f"$ python {shown}" if cmd[0] == sys.executable else f"$ {shown}", flush=True)
    log.write(f"$ {shown}\n"); log.flush()
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        sys.stdout.write(line); log.write(line)
    p.wait(); log.write(f"[exit {p.returncode}]\n\n"); log.flush()
    return p.returncode


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="validation", choices=["validation", "test"],
                    help="validation (default). test needs --confirm-test and is meant to run once.")
    ap.add_argument("--confirm-test", action="store_true", help="required with --split test")
    ap.add_argument("--from", dest="from_stage", default=None, help="start at this stage (earlier ones skipped)")
    ap.add_argument("--only", action="append", default=None, help="run only these stages (repeatable)")
    ap.add_argument("--skip-tests", action="store_true", help="skip the pytest stage")
    ap.add_argument("--no-dashboard", action="store_true", help="skip the final dashboard stage")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failing command (audits/backtest checks)")
    ap.add_argument("--dry-run", action="store_true", help="print the commands without running them")
    ap.add_argument("--out", default=None, help="log directory (default results/<split>)")
    a = ap.parse_args(argv)

    if a.split == "test" and not a.confirm_test:
        raise SystemExit("The test split is on hold and runs once, for the final evaluation. "
                         "Pass --split test --confirm-test only when the team has signed off.")
    stages = build_stages(a.split, a.skip_tests, dashboard=not a.no_dashboard)
    names = [n for n, _ in stages]
    for s in (a.only or []) + ([a.from_stage] if a.from_stage else []):
        if s not in names:
            raise SystemExit(f"unknown stage {s!r}; stages: {', '.join(names)}")
    if a.from_stage:
        stages = stages[names.index(a.from_stage):]
    if a.only:
        stages = [(n, c) for n, c in stages if n in a.only]

    if a.dry_run:
        for i, (n, cmds) in enumerate(stages, 1):
            print(f"# {i:02d} {n}")
            for c in cmds:
                print("python " + " ".join(c[1:]) if c[0] == sys.executable else " ".join(c))
        return 0

    preflight(a.split)
    out_dir = ROOT / (a.out or f"results/{a.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    write_manifest(out_dir, a.split, [n for n, _ in stages])
    failures = []
    for i, (n, cmds) in enumerate(stages, 1):
        t0 = time.time()
        print(f"\n=== [{i}/{len(stages)}] {n} ===", flush=True)
        with open(out_dir / f"{names.index(n) + 1:02d}-{n}.log", "w") as log:
            for c in cmds:
                code = run_cmd(c, log)
                if code:
                    failures.append((n, " ".join(c[3:] if c[0] == sys.executable else c), code))
                    if not a.keep_going:
                        print(f"\nStage {n} failed (exit {code}). Fix it and resume with: "
                              f"python scripts/reproduce.py --split {a.split} --from {n}", file=sys.stderr)
                        return code
        print(f"--- {n} done in {time.time() - t0:.0f}s", flush=True)
    print(f"\nLogs and manifest in {out_dir.relative_to(ROOT)}/; NAVs in data/backtests/, proposals in data/decisions/")
    if failures:
        print("Failed commands:", *[f"  {n}: {c} (exit {code})" for n, c, code in failures], sep="\n", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
