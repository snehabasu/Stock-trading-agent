"""Results dashboard: one self-contained HTML page built from the files the pipeline writes.

    python -m src.cli dashboard                       # -> results/dashboard.html
    python -m src.cli dashboard --out results/validation/dashboard.html --samples-ci 2000

Inputs (each section is skipped, with a note, when its input is missing):
  - data/backtests/<run>.csv     daily NAV, benchmark and invested share from `backtest`
  - data/guardrails/<run>.jsonl  GuardrailResults exported by `decide` (H3 dataset)
  - decision_log (market DB)     citation accuracy and fallback rates, as in `evaluate-runs`
  - results/triage_eval.json     written by `label-eval` (else the newest results/*/NN-label-eval.log)
  - results/<split>/manifest.json  git commit and models, from scripts/reproduce.py

Numbers are recomputed from the NAV CSVs with the same code as `backtest --ci`
(backtester.summarize, bootstrap.run_cis / compare, same seed), so they match the backtest log.
No LLM calls, no network, standard library only: the page opens offline from disk.
"""
from __future__ import annotations

import csv
import html
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from src.backtester import clean_run_name, news_pairs, parse_run_name, summarize
from src.bootstrap import compare, run_cis

# Categorical slots (validated light/dark pairs); baselines use neutral inks with dashes.
SERIES = [("#257de0", "#338ced"), ("#f47230", "#e76624"), ("#00b894", "#00a888"), ("#f2a600", "#d28e05"),
          ("#ee7fac", "#e24d8b"), ("#008a17", "#0aac23"), ("#6a4ce2", "#9887ef"), ("#ec4647", "#eb6263")]
BASE_DASH = ["6 4", "2 3", "8 3 2 3", "1 4", "10 4"]


# ---------- loading ----------
def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def load_nav_csv(path) -> dict:
    """A backtest CSV as a result-like dict (run, meta, rows, summary)."""
    path = Path(path)
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            rows.append({"date": r["date"], "nav": _float(r["nav"]), "bench": _float(r["bench"]),
                         "invested": _float(r["invested"]), "traded": _float(r["traded"]),
                         "cost": _float(r["cost"]), "decision": r.get("decision", ""),
                         "hold": {"True": True, "False": False}.get(r.get("hold", ""), "")})
    if len(rows) < 2:
        raise ValueError(f"{path}: fewer than 2 rows")
    run = path.stem
    return {"run": run, "meta": parse_run_name(run), "rows": rows, "summary": summarize({"rows": rows})}


def is_baseline(run: str) -> bool:
    return "-baseline-" in run


def is_perturbed(run: str) -> bool:
    return clean_run_name(run) != run


def perturb_mode(run: str) -> str:
    from src.perturb import PERTURBATIONS
    return next((p for p in run.split("-") if p in PERTURBATIONS), "none")


def load_backtests(directory, runs: Optional[Sequence[str]] = None) -> List[dict]:
    d = Path(directory)
    if not d.exists():
        return []
    paths = sorted(d.glob("*.csv"))
    if runs:
        paths = [p for p in paths if p.stem in set(runs)]
    out = []
    for p in paths:
        try:
            out.append(load_nav_csv(p))
        except (ValueError, KeyError) as e:
            print(f"dashboard: skipping {p}: {e}")
    return out


def load_guardrails(directory, runs: Optional[Sequence[str]] = None) -> Dict[str, dict]:
    """Per run: decisions, status counts, applied violations by rule, draft violations by rule."""
    d = Path(directory)
    out: Dict[str, dict] = {}
    if not d.exists():
        return out
    for p in sorted(d.glob("*.jsonl")):
        if runs and p.stem not in set(runs):
            continue
        s = {"decisions": 0, "status": {}, "rules": {}, "draft_rules": {}, "hold_overridden": 0, "halted": 0,
             "holds": 0, "decisions_with_violation": 0}
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            g = json.loads(line)
            s["decisions"] += 1
            s["status"][g.get("status", "?")] = s["status"].get(g.get("status", "?"), 0) + 1
            s["hold_overridden"] += bool(g.get("hold_overridden"))
            s["halted"] += bool((g.get("drawdown") or {}).get("halted"))
            s["holds"] += g.get("input") == "hold"
            applied = [v for v in g.get("violations") or [] if v.get("action") not in (None, "none")]
            s["decisions_with_violation"] += bool(applied)
            for v in applied:
                s["rules"][v["rule"]] = s["rules"].get(v["rule"], 0) + 1
            for v in g.get("draft_violations") or []:
                s["draft_rules"][v["rule"]] = s["draft_rules"].get(v["rule"], 0) + 1
        out[p.stem] = s
    return out


def jsonable(x):
    """A label-eval report as plain JSON (tuple/bool keys become strings, tuples become lists)."""
    if isinstance(x, dict):
        return {(k if isinstance(k, str) else str(k)): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [jsonable(v) for v in x]
    return x if x is None or isinstance(x, (str, int, float, bool)) else str(x)


def load_label_eval(json_path, results_dir) -> Optional[dict]:
    jp = Path(json_path)
    if jp.exists():
        return {"kind": "json", "path": str(jp), "report": json.loads(jp.read_text())}
    logs = sorted(Path(results_dir).glob("*/*-label-eval.log"), key=lambda p: p.stat().st_mtime)
    if logs:
        return {"kind": "log", "path": str(logs[-1]), "text": logs[-1].read_text()}
    return None


def load_manifest(results_dir) -> Optional[dict]:
    ms = sorted(Path(results_dir).glob("*/manifest.json"), key=lambda p: p.stat().st_mtime)
    return json.loads(ms[-1].read_text()) if ms else None


def load_reliability(db, runs: Sequence[str]) -> Dict[str, dict]:
    """evaluate_runs.reliability per agent run; runs without decision_log rows are left out."""
    if db is None:
        return {}
    from src.evaluate_runs import reliability
    out = {}
    for run in runs:
        try:
            out[run] = reliability(db, run)
        except Exception as e:  # no rows for this run, or no DB tables
            print(f"dashboard: no reliability for {run}: {str(e)[:80]}")
    return out


# ---------- analysis ----------
def _baselines_for(agent: dict, results: Sequence[dict]) -> List[dict]:
    """Baselines in the agent's universe, plus universe-free ones (SPY)."""
    u = agent["meta"]["universe"]
    return [b for b in results if is_baseline(b["run"]) and b["meta"]["universe"] in (u, None)]


def analyze(results: Sequence[dict], samples: Optional[int] = None, block: Optional[int] = None,
            progress=print) -> dict:
    kw = {k: v for k, v in (("samples", samples), ("block", block)) if v}
    by_run = {r["run"]: r for r in results}
    cis = {}
    for r in results:
        if r["summary"]["days"] >= 2:
            cis[r["run"]] = run_cis(r, **kw)
    progress(f"dashboard: CIs for {len(cis)} runs")
    news, robust = [], []
    for p in news_pairs(results):
        c = compare(by_run[p["a"]], by_run[p["b"]], **kw)
        if not c:
            continue
        c["t_stat"] = p["t_stat"]
        if clean_run_name(p["a"]) == p["b"]:
            robust.append(c)          # perturbed news minus clean news
        elif not is_perturbed(p["a"]):
            news.append(c)            # clean news minus no-news (perturbed minus no-news is left out)
    vs_base = []
    for a in results:
        if is_baseline(a["run"]) or is_perturbed(a["run"]):
            continue
        for b in _baselines_for(a, results):
            c = compare(a, b, **kw)
            if c:
                vs_base.append(c)
    progress(f"dashboard: {len(news)} news pairs, {len(robust)} robustness pairs, {len(vs_base)} agent-vs-baseline")
    return {"cis": cis, "news": news, "robust": robust, "vs_base": vs_base}


def collect(backtests_dir="data/backtests", guardrails_dir="data/guardrails", results_dir="results",
            label_eval_json="results/triage_eval.json", db=None, runs=None, samples=None, block=None,
            progress=print) -> dict:
    results = load_backtests(backtests_dir, runs)
    agents = [r["run"] for r in results if not is_baseline(r["run"])]
    return {"generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "sources": {"backtests": str(backtests_dir), "guardrails": str(guardrails_dir),
                        "results": str(results_dir)},
            "results": results, "analysis": analyze(results, samples, block, progress) if results else None,
            "guardrails": load_guardrails(guardrails_dir, runs), "reliability": load_reliability(db, agents),
            "label_eval": load_label_eval(label_eval_json, results_dir), "manifest": load_manifest(results_dir)}


# ---------- rendering helpers ----------
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def pct(x, signed=True, digits=2) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{x:+.{digits}%}" if signed else f"{x:.{digits}%}"


def num(x, digits=2) -> str:
    return "–" if x is None else f"{x:+.{digits}f}"


def ci_text(c: dict, f=pct) -> str:
    return f"{f(c['point'])} <span class=muted>[{f(c['lo'])}, {f(c['hi'])}]</span>"


def universe_of(run: dict) -> str:
    return run["meta"]["universe"] or "other"


def short(run: str) -> str:
    """Drop the parts every run shares (profile, prompt version) to keep labels readable."""
    parts = [p for p in run.split("-") if p not in ("moderate", "conservative", "aggressive")
             and not p.startswith("decide")]
    return "-".join(parts)


def color_slots(results: Sequence[dict]) -> Dict[str, int]:
    """Fixed slot per agent run name (sorted), so a run keeps its color in every chart."""
    agents = sorted({r["run"] for r in results if not is_baseline(r["run"])})
    return {r: i % len(SERIES) for i, r in enumerate(agents)}


def forest_rows(comps: Sequence[dict], key="total_return", label=lambda c: f"{short(c['a'])} − {short(c['b'])}") -> str:
    """Comparison table with a CI whisker per row on one shared x scale (zero line marked)."""
    if not comps:
        return ""
    lo = min(min(c[key]["lo"], 0) for c in comps)
    hi = max(max(c[key]["hi"], 0) for c in comps)
    span = (hi - lo) or 1e-9
    lo, hi = lo - span * 0.05, hi + span * 0.05
    W, H = 240, 22
    x = lambda v: (v - lo) / (hi - lo) * W
    rows = []
    for c in comps:
        s = c[key]
        sig = s["lo"] > 0 or s["hi"] < 0
        cls = "sig" if sig else "ns"
        svg = (f'<svg class="whisker" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" '
               f'aria-label="{esc(pct(s["point"]))} from {esc(pct(s["lo"]))} to {esc(pct(s["hi"]))}">'
               f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="0" y2="{H}"/>'
               f'<line class="ci {cls}" x1="{x(s["lo"]):.1f}" x2="{x(s["hi"]):.1f}" y1="{H/2}" y2="{H/2}"/>'
               f'<circle class="pt {cls}" cx="{x(s["point"]):.1f}" cy="{H/2}" r="4.5"/></svg>')
        md = c["mean_daily"]
        rows.append(f"<tr><td class=run title='{esc(c['a'])} minus {esc(c['b'])}'>{esc(label(c))}</td>"
                    f"<td class=num>{c['days']}</td><td>{svg}</td><td class=num>{ci_text(s)}</td>"
                    f"<td class=num>{md['point']*1e4:+.1f}</td><td class=num>{s.get('p_value', float('nan')):.3f}</td>"
                    f"<td>{'<span class=badge>CI excludes 0</span>' if sig else '<span class=muted>no</span>'}</td></tr>")
    return ("<div class=scroll><table class=forest><thead><tr><th>comparison (a − b)</th><th>days</th>"
            f"<th>total-return difference, 95% CI <span class=muted>({esc(pct(lo))} … {esc(pct(hi))})</span></th>"
            "<th>estimate [CI]</th><th>bps/day</th><th>p</th><th>significant</th></tr></thead><tbody>"
            + "".join(rows) + "</tbody></table></div>")


def line_chart(cid: str, title: str, series: Sequence[dict], yfmt: str = "pct1", zero: Optional[float] = None) -> str:
    """Server-rendered SVG lines (one shared y axis) plus JSON for the hover crosshair."""
    dates = sorted({d for s in series for d, _ in s["points"]})
    if len(dates) < 2:
        return ""
    xi = {d: i for i, d in enumerate(dates)}
    vals = [v for s in series for _, v in s["points"]]
    lo, hi = min(vals), max(vals)
    if zero is not None:
        lo, hi = min(lo, zero), max(hi, zero)
    pad = (hi - lo) * 0.06 or 0.01
    lo, hi = (max(lo - pad, 0.0) if yfmt == "pct0" and lo >= 0 else lo - pad), hi + pad
    W, H, L, R, T, B = 760, 300, 56, 12, 10, 28
    px = lambda i: L + i / (len(dates) - 1) * (W - L - R)
    py = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)
    fmt = (lambda v: f"{v:.0%}") if yfmt == "pct0" else (lambda v: f"{v - 1:+.1%}") if yfmt == "nav" \
        else (lambda v: f"{v:.1%}")
    grid = []
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        grid.append(f'<line class=grid x1="{L}" x2="{W-R}" y1="{py(v):.1f}" y2="{py(v):.1f}"/>'
                    f'<text class=tick x="{L-6}" y="{py(v)+4:.1f}" text-anchor=end>{esc(fmt(v))}</text>')
    step = max(1, (len(dates) - 1) // 5)
    for i in range(0, len(dates), step):
        grid.append(f'<text class=tick x="{px(i):.1f}" y="{H-8}" text-anchor=middle>{esc(dates[i][5:])}</text>')
    if zero is not None:
        grid.append(f'<line class=zero x1="{L}" x2="{W-R}" y1="{py(zero):.1f}" y2="{py(zero):.1f}"/>')
    paths, legend, data = [], [], []
    for s in series:
        pts = " ".join(f"{px(xi[d]):.1f},{py(v):.1f}" for d, v in s["points"])
        style = f'stroke:var(--s{s["slot"]})' if s.get("slot") is not None else "stroke:var(--base)"
        dash = f' stroke-dasharray="{s["dash"]}"' if s.get("dash") else ""
        paths.append(f'<polyline class=series style="{style}"{dash} points="{pts}"/>')
        sw = (f'<svg width=22 height=10><line x1=0 x2=22 y1=5 y2=5 style="{style};stroke-width:2"{dash}/></svg>')
        legend.append(f'<span class=key>{sw}{esc(s["name"])}</span>')
        m = dict(s["points"])
        data.append({"name": s["name"], "v": [m.get(d) for d in dates]})
    payload = json.dumps({"dates": dates, "series": data, "fmt": yfmt, "L": L, "R": R, "W": W, "H": H, "T": T, "B": B})
    return (f'<figure class=chart id="{cid}"><figcaption>{esc(title)}</figcaption>'
            f'<div class=legend>{"".join(legend)}</div>'
            f'<div class=plot><svg viewBox="0 0 {W} {H}" preserveAspectRatio="none" role="img" aria-label="{esc(title)}">'
            f'{"".join(grid)}{"".join(paths)}<line class=cross x1=0 x2=0 y1="{T}" y2="{H-B}" visibility=hidden/></svg>'
            f'<div class=tip hidden></div></div>'
            f'<script type="application/json" class=chartdata>{payload}</script></figure>')


# ---------- page ----------
CSS = """
:root{color-scheme:light;--bg:#f7f7f5;--surface:#ffffff;--text:#191919;--muted:#666666;--line:#e3e3e0;
--grid:#ececea;--base:#5f5f5f;--zero:#9a9a9a;--sig:#257de0;--ns:#9a9a9a;--badge:#e6f0fc;
--s0:#257de0;--s1:#f47230;--s2:#00b894;--s3:#f2a600;--s4:#ee7fac;--s5:#008a17;--s6:#6a4ce2;--s7:#ec4647}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--bg:#111111;--surface:#191919;
--text:#efefef;--muted:#9c9c9c;--line:#2e2e2e;--grid:#262626;--base:#b0b0b0;--zero:#6e6e6e;--sig:#338ced;--ns:#6e6e6e;
--badge:#1d3047;--s0:#338ced;--s1:#e76624;--s2:#00a888;--s3:#d28e05;--s4:#e24d8b;--s5:#0aac23;--s6:#9887ef;--s7:#eb6263}}
:root[data-theme="dark"]{color-scheme:dark;--bg:#111111;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--line:#2e2e2e;
--grid:#262626;--base:#b0b0b0;--zero:#6e6e6e;--sig:#338ced;--ns:#6e6e6e;--badge:#1d3047;--s0:#338ced;--s1:#e76624;
--s2:#00a888;--s3:#d28e05;--s4:#e24d8b;--s5:#0aac23;--s6:#9887ef;--s7:#eb6263}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 6px}h3{font-size:14px;margin:18px 0 6px}
p{margin:4px 0 10px}.muted{color:var(--muted)}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;margin:12px 0 4px;font-size:13px}nav a{color:var(--muted)}
section{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px 16px;margin-top:16px}
section>h2{margin-top:0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:13px}
th,td{padding:5px 8px;border-bottom:1px solid var(--line);text-align:left;vertical-align:middle;white-space:nowrap}
th{font-weight:600;color:var(--muted);font-size:12px}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
td.run{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px}
.badge{background:var(--badge);border-radius:4px;padding:1px 6px;font-size:12px}
.whisker{display:block}.whisker .zero{stroke:var(--zero);stroke-width:1;stroke-dasharray:2 2}
.whisker .ci{stroke-width:2;stroke-linecap:round}.ci.sig{stroke:var(--sig)}.ci.ns{stroke:var(--ns)}
.pt{stroke:var(--surface);stroke-width:2}.pt.sig{fill:var(--sig)}.pt.ns{fill:var(--ns)}
.chart{margin:12px 0 0}.chart figcaption{font-weight:600;margin-bottom:4px}
.legend{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:12px;color:var(--muted);margin-bottom:4px}
.key{display:inline-flex;align-items:center;gap:5px}
.plot{position:relative}.plot svg{width:100%;height:300px;display:block}
.grid{stroke:var(--grid);stroke-width:1}.zero{stroke:var(--zero);stroke-width:1}
.tick{fill:var(--muted);font-size:11px}
.series{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round;vector-effect:non-scaling-stroke}
.cross{stroke:var(--zero);stroke-width:1;vector-effect:non-scaling-stroke}
.tip{position:absolute;top:6px;pointer-events:none;background:var(--surface);border:1px solid var(--line);
border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px rgba(0,0,0,.12);white-space:nowrap}
.tip b{display:block;margin-bottom:2px}
pre{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:10px;overflow-x:auto;font-size:12px}
.note{border-left:3px solid var(--zero);padding:2px 10px;color:var(--muted);margin:8px 0}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin-top:10px}
.kpi{border:1px solid var(--line);border-radius:8px;padding:8px 10px}.kpi .v{font-size:20px;font-weight:600}
.kpi .l{font-size:12px;color:var(--muted)}
"""

JS = """
document.querySelectorAll('figure.chart').forEach(function(fig){
  var d=JSON.parse(fig.querySelector('.chartdata').textContent), svg=fig.querySelector('.plot svg'),
      tip=fig.querySelector('.tip'), cross=fig.querySelector('.cross'), plot=fig.querySelector('.plot');
  function f(v){if(v===null||v===undefined)return '–';
    if(d.fmt==='nav')return ((v-1)*100>=0?'+':'')+((v-1)*100).toFixed(2)+'%';
    return (v*100).toFixed(d.fmt==='pct0'?0:1)+'%';}
  function hide(){tip.hidden=true;cross.setAttribute('visibility','hidden');}
  svg.addEventListener('mouseleave',hide);
  svg.addEventListener('mousemove',function(e){
    var r=svg.getBoundingClientRect(), sx=(e.clientX-r.left)/r.width*d.W, n=d.dates.length;
    var i=Math.round((sx-d.L)/(d.W-d.L-d.R)*(n-1)); if(i<0||i>=n){hide();return;}
    var x=d.L+i/(n-1)*(d.W-d.L-d.R); cross.setAttribute('x1',x);cross.setAttribute('x2',x);
    cross.setAttribute('visibility','visible');
    var h='<b>'+d.dates[i]+'</b>'; d.series.forEach(function(s){h+=s.name+': '+f(s.v[i])+'<br>';});
    tip.innerHTML=h; tip.hidden=false;
    var px=x/d.W*r.width, w=tip.offsetWidth; tip.style.left=Math.max(0,Math.min(r.width-w,px+(px>r.width/2?-w-12:12)))+'px';
  });
});
"""


def _header(data: dict) -> str:
    m = data.get("manifest") or {}
    bits = [f"Generated {esc(data['generated_at'])}"]
    if m:
        bits.append(f"split <b>{esc(m.get('split'))}</b> {esc(m.get('dates', {}).get('start', ''))}…"
                    f"{esc(m.get('dates', {}).get('end', ''))}")
        if m.get("git_commit"):
            bits.append(f"commit <code>{esc(m['git_commit'][:10])}</code>{' (dirty)' if m.get('git_dirty') else ''}")
        models = m.get("models") or {}
        if models:
            bits.append("models " + esc(", ".join(f"{k} {v}" for k, v in models.items())))
        if m.get("decision_prompt"):
            bits.append(f"prompt {esc(m['decision_prompt'])}")
    res = data["results"]
    if res:
        s = [r["summary"] for r in res]
        bits.append(f"backtest dates {esc(min(x['start'] for x in s))}…{esc(max(x['end'] for x in s))}")
    return " · ".join(bits)


def _kpis(data: dict) -> str:
    a = data["analysis"]
    if not a:
        return ""
    news = a["news"]
    sig = sum(1 for c in news if c["total_return"]["lo"] > 0 or c["total_return"]["hi"] < 0)
    avg = sum(c["total_return"]["point"] for c in news) / len(news) if news else None
    agents = [r for r in data["results"] if not is_baseline(r["run"]) and not is_perturbed(r["run"])]
    beat = sum(1 for r in agents if r["summary"]["excess_return"] > 0)
    tiles = [(f"{sig} of {len(news)}", "news vs no-news pairs whose 95% CI excludes 0"),
             (pct(avg), "mean news effect on total return"),
             (f"{beat} of {len(agents)}", "agent runs ahead of equal weight"),
             (pct(sum(1 - r['summary']['avg_invested'] for r in agents) / len(agents), signed=False, digits=0)
              if agents else "–", "average cash held by agent runs")]
    return "<div class=kpis>" + "".join(f"<div class=kpi><div class=v>{v}</div><div class=l>{esc(l)}</div></div>"
                                        for v, l in tiles) + "</div>"


def _news_section(data: dict) -> str:
    a = data["analysis"]
    body = ["<p>Paired block bootstrap on the days both runs trade (same resampled days for both, so the shared "
            "market move cancels). A dot is blue only when its 95% interval leaves zero.</p>"]
    body.append(forest_rows(a["news"]) if a["news"] else
                "<p class=note>No news / no-news pairs found in the backtest CSVs.</p>")
    return "<section id=news><h2>News effect: news minus no-news</h2>" + "".join(body) + "</section>"


def _robust_section(data: dict) -> str:
    a = data["analysis"]
    if not a["robust"]:
        return ("<section id=robust><h2>Robustness: perturbed news minus clean news</h2><p class=note>No perturbed "
                "runs (<code>&lt;run&gt;-shuffle|contradict|duplicate</code>) in the backtest CSVs yet. Run "
                "<code>decide --perturb …</code> and backtest each run with its clean twin.</p></section>")
    groups = {}
    for c in a["robust"]:
        groups.setdefault(perturb_mode(c["a"]), []).append(c)
    body = ["<p>If the agent really uses the news, shuffled or contradicted news should hurt (negative) and "
            "duplicated news should change little.</p>"]
    for mode in sorted(groups):
        body.append(f"<h3>{esc(mode)}</h3>" + forest_rows(groups[mode]))
    return "<section id=robust><h2>Robustness: perturbed news minus clean news</h2>" + "".join(body) + "</section>"


def _runs_section(data: dict) -> str:
    a, res = data["analysis"], data["results"]
    rows = []
    for r in sorted(res, key=lambda r: (universe_of(r), is_baseline(r["run"]), r["run"])):
        s, c = r["summary"], a["cis"].get(r["run"])
        kind = "baseline" if is_baseline(r["run"]) else "perturbed" if is_perturbed(r["run"]) else "agent"
        rows.append(f"<tr><td class=run>{esc(r['run'])}</td><td>{kind}</td><td class=num>{s['days']}</td>"
                    f"<td class=num>{ci_text(c['own']['total_return']) if c else pct(s['total_return'])}</td>"
                    f"<td class=num>{pct(s['bench_return'])}</td>"
                    f"<td class=num>{ci_text(c['excess']['total_return']) if c else pct(s['excess_return'])}</td>"
                    f"<td class=num>{ci_text(c['own']['sharpe'], num) if c else num(s['sharpe'])}</td>"
                    f"<td class=num>{pct(s['max_drawdown'])}</td>"
                    f"<td class=num>{pct(1 - s['avg_invested'], signed=False, digits=0)}</td>"
                    f"<td class=num>{pct(s['avg_traded'], signed=False, digits=1)}</td>"
                    f"<td class=num>{pct(s['total_cost'], signed=False, digits=3)}</td></tr>")
    table = ("<div class=scroll><table><thead><tr><th>run</th><th>kind</th><th class=num>days</th>"
             "<th class=num>total return [95% CI]</th><th class=num>equal weight</th>"
             "<th class=num>excess vs EW [95% CI]</th><th class=num>Sharpe [95% CI]</th><th class=num>max DD</th>"
             "<th class=num>avg cash</th><th class=num>traded/day</th><th class=num>cost</th></tr></thead><tbody>"
             + "".join(rows) + "</tbody></table></div>")
    comps = ""
    if a["vs_base"]:
        by_u = {}
        for c in a["vs_base"]:
            by_u.setdefault(parse_run_name(c["a"])["universe"] or "other", []).append(c)
        comps = "<h3>Agent minus baseline (paired, total return)</h3>" + "".join(
            f"<h3 class=muted>{esc(u)}</h3>" + forest_rows(sorted(cs, key=lambda c: (c['b'], c['a'])))
            for u, cs in sorted(by_u.items()))
    else:
        comps = "<p class=note>No baseline CSVs found (<code>baseline</code> then <code>backtest</code>).</p>"
    return ("<section id=runs><h2>Every run vs baselines</h2><p>Backtester numbers (hold = no trade, 5 bps costs). "
            "Equal weight (EW) is each run's own universe benchmark.</p>" + table + comps + "</section>")


def _series_for(group: Sequence[dict], slots: Dict[str, int], field: str) -> List[dict]:
    out, dash_i = [], 0
    for r in sorted(group, key=lambda r: (is_baseline(r["run"]), r["run"])):
        if field == "nav":  # the first row is the start (NAV 1.0, stamped with the prior session)
            pts = [(x["date"], x["nav"]) for x in r["rows"] if x["date"] != "start"]
        else:               # cash at each close of the backtest window
            pts = [(x["date"], 1 - x["invested"]) for x in r["rows"][1:]]
        if is_baseline(r["run"]):
            out.append({"name": short(r["run"]), "points": pts, "slot": None, "dash": BASE_DASH[dash_i % len(BASE_DASH)]})
            dash_i += 1
        else:
            out.append({"name": short(r["run"]), "points": pts, "slot": slots.get(r["run"])})
    return out


def _nav_section(data: dict) -> str:
    res = data["results"]
    slots = color_slots(res)
    agents_by_u = {}
    for r in res:
        if not is_baseline(r["run"]):
            agents_by_u.setdefault(universe_of(r), []).append(r)
    charts = []
    for u, agents in sorted(agents_by_u.items()):
        clean = [r for r in agents if not is_perturbed(r["run"])]
        bases = _baselines_for(clean[0] if clean else agents[0], res)
        ser = _series_for(clean + bases, slots, "nav")
        # the universe's equal-weight benchmark, from the first agent run's bench column
        ref = (clean or agents)[0]
        ser.append({"name": f"{u} equal weight", "points": [(x["date"], x["bench"]) for x in ref["rows"]
                                                              if x["date"] != "start"], "slot": None, "dash": "3 3"})
        charts.append(line_chart(f"nav-{u}", f"{u}: NAV (return since start)", ser, yfmt="nav", zero=1.0))
        pert = [r for r in agents if is_perturbed(r["run"])]
        if pert:
            charts.append(line_chart(f"navp-{u}", f"{u}: perturbed-news runs", _series_for(pert, slots, "nav"),
                                     yfmt="nav", zero=1.0))
    if not charts:
        return ""
    return ("<section id=nav><h2>NAV curves</h2><p>Hover for daily values. Dashed grey lines are baselines and the "
            "equal-weight benchmark.</p>" + "".join(charts) + "</section>")


def _cash_section(data: dict) -> str:
    res = [r for r in data["results"] if not is_baseline(r["run"])]
    slots = color_slots(data["results"])
    by_u = {}
    for r in res:
        by_u.setdefault(universe_of(r), []).append(r)
    charts = [line_chart(f"cash-{u}", f"{u}: cash share of NAV at each close",
                         _series_for([r for r in rs if not is_perturbed(r["run"])] or rs, slots, "cash"),
                         yfmt="pct0", zero=0.0) for u, rs in sorted(by_u.items())]
    if not any(charts):
        return ""
    return ("<section id=cash><h2>Cash levels</h2><p>Cash earns nothing in the backtest, so a high cash share is a "
            "drag whenever the market rises (the tech runs' gap to equal weight).</p>" + "".join(charts) + "</section>")


RULES = ["position_cap", "sector_cap", "cash_floor", "turnover_cap", "leverage", "drawdown_halt", "short",
         "unknown_ticker", "non_finite"]


def _guardrail_section(data: dict) -> str:
    g = data["guardrails"]
    if not g:
        return ("<section id=guardrails><h2>Guardrail violations</h2><p class=note>No guardrail logs in "
                f"<code>{esc(data['sources']['guardrails'])}</code>; <code>decide</code> exports them per run."
                "</p></section>")
    used = [r for r in RULES if any(s["rules"].get(r) or s["draft_rules"].get(r) for s in g.values())]
    used += sorted({r for s in g.values() for r in list(s["rules"]) + list(s["draft_rules"])} - set(used))
    head = ("<tr><th>run</th><th class=num>decisions</th><th class=num>accepted</th><th class=num>adjusted</th>"
            "<th class=num>rejected</th><th class=num>with a fix</th><th class=num>holds overridden</th>"
            "<th class=num>halted</th>" + "".join(f"<th class=num>{esc(r)}</th>" for r in used) + "</tr>")
    rows = []
    for run, s in sorted(g.items()):
        st = s["status"]
        cells = "".join(f"<td class=num>{s['rules'].get(r, 0)}"
                        f"<span class=muted> / {s['draft_rules'].get(r, 0)}</span></td>" for r in used)
        rows.append(f"<tr><td class=run>{esc(run)}</td><td class=num>{s['decisions']}</td>"
                    f"<td class=num>{st.get('accepted', 0)}</td><td class=num>{st.get('adjusted', 0)}</td>"
                    f"<td class=num>{st.get('rejected', 0)}</td>"
                    f"<td class=num>{pct(s['decisions_with_violation'] / s['decisions'] if s['decisions'] else None, signed=False, digits=0)}</td>"
                    f"<td class=num>{s['hold_overridden']}</td><td class=num>{s['halted']}</td>{cells}</tr>")
    return ("<section id=guardrails><h2>Guardrail violations</h2><p>Per rule: fixes the guardrails applied to the "
            "final proposal <span class=muted>/ breaches in the draft before the what-if review</span>. "
            "Source: <code>data/guardrails/&lt;run&gt;.jsonl</code> (H3 dataset).</p><div class=scroll><table><thead>"
            + head + "</thead><tbody>" + "".join(rows) + "</tbody></table></div></section>")


def _reliability_section(data: dict) -> str:
    rel = data["reliability"]
    if not rel:
        return ("<section id=reliability><h2>Citation accuracy and fallbacks</h2><p class=note>Needs the market DB "
                "(decision_log); run <code>python -m src.cli dashboard</code> on the machine that ran "
                "<code>decide</code>.</p></section>")
    cols = [("citations", "citations", lambda v: str(v)), ("citations_valid", "valid", lambda v: pct(v, False, 0)),
            ("cite_on_target", "on target", lambda v: pct(v, False, 0)),
            ("cite_direction_agree", "direction agrees", lambda v: pct(v, False, 0)),
            ("fallback_rate", "guardrail fallback", lambda v: pct(v, False, 0)),
            ("review_rate", "what-if review", lambda v: pct(v, False, 0)),
            ("missing_rate", "missing days", lambda v: pct(v, False, 0))]
    rows = "".join(f"<tr><td class=run>{esc(run)}</td>" + "".join(
        f"<td class=num>{'–' if m.get(k) is None else f(m[k])}</td>" for k, _, f in cols) + "</tr>"
        for run, m in sorted(rel.items()))
    return ("<section id=reliability><h2>Citation accuracy and fallbacks</h2><p>Same definitions as "
            "<code>evaluate-runs</code>. Valid citations under 100% would be a point-in-time bug.</p>"
            "<div class=scroll><table><thead><tr><th>run</th>" + "".join(f"<th class=num>{esc(h)}</th>" for _, h, _ in cols)
            + "</tr></thead><tbody>" + rows + "</tbody></table></div></section>")


def _triage_section(data: dict) -> str:
    le = data["label_eval"]
    if not le:
        return ("<section id=triage><h2>Triage vs hand labels</h2><p class=note>No label-eval output yet "
                "(<code>python -m src.cli label-eval</code> writes <code>results/triage_eval.json</code>).</p></section>")
    if le["kind"] == "log":
        return (f"<section id=triage><h2>Triage vs hand labels</h2><p class=muted>From {esc(le['path'])}</p>"
                f"<pre>{esc(le['text'])}</pre></section>")
    r = le["report"]
    c = r.get("counts", {})

    def iv(v):
        return f"[{pct(v[0], False, 0)}, {pct(v[1], False, 0)}]" if isinstance(v, list) and len(v) == 2 else ""

    def row(name, x):
        return (f"<tr><td>{esc(name)}</td><td class=num>{x.get('n')}</td><td class=num>{pct(x.get('precision'), False, 0)}"
                f" <span class=muted>{esc(iv(x.get('precision_95ci')))}</span></td><td class=num>{pct(x.get('recall'), False, 0)}"
                f" <span class=muted>{esc(iv(x.get('recall_95ci')))}</span></td><td class=num>{pct(x.get('f1'), False, 0)}</td>"
                f"<td class=num>{pct(x.get('accuracy'), False, 0)}</td><td class=num>{x.get('tp')}/{x.get('fp')}/"
                f"{x.get('fn')}/{x.get('tn')}</td></tr>")
    rows = row("all labels", r) + (row("sure labels only", r["sure_only"]) if r.get("sure_only") else "")
    return (f"<section id=triage><h2>Triage vs hand labels</h2><p>{esc(r.get('version', ''))} on {esc(r.get('model', ''))}: "
            f"{c.get('sure', 0)} sure, {c.get('unsure', 0)} unsure, {c.get('blank', 0)} blank (skipped). "
            f"AUC {pct(r.get('auc'), False, 0)}.</p><div class=scroll><table><thead><tr><th>set</th><th class=num>n</th>"
            "<th class=num>precision [95% CI]</th><th class=num>recall [95% CI]</th><th class=num>F1</th>"
            "<th class=num>accuracy</th><th class=num>TP/FP/FN/TN</th></tr></thead><tbody>" + rows
            + "</tbody></table></div></section>")


def render(data: dict) -> str:
    parts = [f"<header><h1>Stock trading agent: results</h1><p class=muted>{_header(data)}</p>"
             "<nav><a href='#news'>News effect</a><a href='#robust'>Robustness</a><a href='#runs'>Runs vs baselines</a>"
             "<a href='#nav'>NAV</a><a href='#cash'>Cash</a><a href='#guardrails'>Guardrails</a>"
             "<a href='#reliability'>Citations</a><a href='#triage'>Triage</a></nav></header>"]
    if data["results"]:
        parts += [_kpis(data), _news_section(data), _robust_section(data), _runs_section(data), _nav_section(data),
                  _cash_section(data)]
    else:
        parts.append(f"<section><h2>No backtests</h2><p class=note>No CSVs in <code>{esc(data['sources']['backtests'])}"
                     "</code>. Run <code>python -m src.cli backtest --run …</code> first.</p></section>")
    parts += [_guardrail_section(data), _reliability_section(data), _triage_section(data)]
    return ("<!doctype html><html lang=en><head><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'><title>Trading agent results</title>"
            f"<style>{CSS}</style></head><body><main>{''.join(parts)}</main><script>{JS}</script></body></html>")


def build(out="results/dashboard.html", **kw) -> Path:
    data = collect(**kw)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(data))
    return out
