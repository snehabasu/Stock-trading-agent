"""Dashboard on fake backtest CSVs, guardrail logs and a label-eval report (no DB, no LLM)."""
import csv
import json
import random
from pathlib import Path

from src import dashboard as dash

DATES = [f"2026-08-{d:02d}" for d in range(3, 29) if d not in (8, 9, 15, 16, 22, 23)]


def write_nav(path: Path, mu: float, seed: int, invested: float = 0.8) -> None:
    rng, market = random.Random(seed), random.Random(42)  # same market path for every run
    nav = bench = 1.0
    rows = [{"date": "2026-07-31", "nav": 1.0, "bench": 1.0, "invested": 0.0, "traded": 0.0, "cost": 0.0,
             "decision": "", "hold": ""}]
    for i, d in enumerate(DATES):
        m = market.gauss(0.0005, 0.01)
        bench *= 1 + m
        nav *= 1 + invested * m + mu + rng.gauss(0, 0.002)
        rows.append({"date": d, "nav": nav, "bench": bench, "invested": invested + rng.uniform(-0.05, 0.05),
                     "traded": 0.1 if i % 5 == 0 else 0.0, "cost": 0.00005 if i % 5 == 0 else 0.0,
                     "decision": f"{d}T00:00:00Z", "hold": i % 5 != 0})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8f}" if isinstance(v, float) else v) for k, v in r.items()})


def fake_outputs(root: Path) -> dict:
    bt, gr, res = root / "data/backtests", root / "data/guardrails", root / "results"
    runs = {
        "tech-news-named-moderate-decide-v4": 0.002, "tech-nonews-named-moderate-decide-v4": 0.0,
        "non_tech-news-named-moderate-decide-v4": 0.0, "non_tech-nonews-named-moderate-decide-v4": 0.0,
        "tech-news-named-moderate-decide-v4-shuffle": -0.001,
        "spy-baseline-buyhold": 0.0, "tech-baseline-momentum-moderate": 0.0,
        "non_tech-baseline-sentiment-moderate": 0.0,
    }
    for i, (run, mu) in enumerate(runs.items()):
        write_nav(bt / f"{run}.csv", mu, seed=i, invested=1.0 if "baseline" in run else 0.8)
    gr.mkdir(parents=True)
    g = json.loads(Path("data/sample_guardrail_result.json").read_text())
    accepted = {**g, "status": "accepted", "violations": [], "draft_violations": []}
    (gr / "tech-news-named-moderate-decide-v4.jsonl").write_text(
        "\n".join(json.dumps(x) for x in (g, g, accepted)) + "\n")
    (res / "validation").mkdir(parents=True)
    (res / "validation" / "manifest.json").write_text(json.dumps(
        {"split": "validation", "dates": {"start": "2026-08-01", "end": "2026-09-30"}, "git_commit": "abc1234def",
         "models": {"decision": "gemini-3.5-flash-lite"}, "decision_prompt": "decide-v4"}))
    report = {"n": 50, "tp": 14, "fp": 10, "fn": 1, "tn": 25, "precision": 0.58, "recall": 0.96,
              "precision_95ci": (0.39, 0.76), "recall_95ci": (0.7, 0.99), "f1": 0.72, "accuracy": 0.78,
              "counts": {"sure": 45, "unsure": 5, "blank": 0}, "model": "gemini-3.5-flash-lite",
              "version": "triage-v2", "auc": 0.9, "crosstab": {True: {"none": 1}}, "split_pairs": [(("a1", "AAPL"), 3, True)]}
    (res / "triage_eval.json").write_text(json.dumps(dash.jsonable(report)))
    return {"backtests_dir": bt, "guardrails_dir": gr, "results_dir": res,
            "label_eval_json": res / "triage_eval.json"}


def test_analysis_pairs_runs_correctly(tmp_path):
    paths = fake_outputs(tmp_path)
    data = dash.collect(**paths, samples=200, progress=lambda *_: None)
    a = data["analysis"]
    assert {(c["a"], c["b"]) for c in a["news"]} == {
        ("tech-news-named-moderate-decide-v4", "tech-nonews-named-moderate-decide-v4"),
        ("non_tech-news-named-moderate-decide-v4", "non_tech-nonews-named-moderate-decide-v4")}
    assert [(c["a"], c["b"]) for c in a["robust"]] == [
        ("tech-news-named-moderate-decide-v4-shuffle", "tech-news-named-moderate-decide-v4")]
    # agents vs their own universe's baselines plus SPY; perturbed runs are not compared with baselines
    vb = {(c["a"], c["b"]) for c in a["vs_base"]}
    assert ("tech-news-named-moderate-decide-v4", "tech-baseline-momentum-moderate") in vb
    assert ("tech-news-named-moderate-decide-v4", "spy-baseline-buyhold") in vb
    assert ("tech-news-named-moderate-decide-v4", "non_tech-baseline-sentiment-moderate") not in vb
    assert not any("shuffle" in x for x, _ in vb)
    assert len(vb) == 8
    # a strong positive news edge shows up with a CI above zero
    tech = next(c for c in a["news"] if c["a"].startswith("tech"))
    assert tech["total_return"]["lo"] > 0
    g = data["guardrails"]["tech-news-named-moderate-decide-v4"]
    assert g["decisions"] == 3 and g["status"] == {"adjusted": 2, "accepted": 1}
    assert g["rules"] == {"position_cap": 2} and g["draft_rules"]["turnover_cap"] == 2


def test_csv_round_trip_matches_backtester_summary(tmp_path):
    from src.backtester import summarize
    write_nav(tmp_path / "x.csv", 0.001, seed=3)
    r = dash.load_nav_csv(tmp_path / "x.csv")
    assert r["summary"]["days"] == len(DATES)
    assert r["summary"]["holds"] == sum(1 for i in range(len(DATES)) if i % 5)
    assert r["summary"]["total_return"] == summarize({"rows": r["rows"]})["total_return"]


def test_render_has_every_section(tmp_path):
    paths = fake_outputs(tmp_path)
    out = dash.build(tmp_path / "dash.html", **paths, samples=200, progress=lambda *_: None)
    page = out.read_text()
    for sid in ("news", "robust", "runs", "nav", "cash", "guardrails", "reliability", "triage"):
        assert f"id={sid}" in page
    assert "CI excludes 0" in page and "position_cap" in page and "abc1234def" in page
    assert "triage-v2" in page and "[39%, 76%]" in page
    assert page.count("class=chartdata") == 5  # NAV tech, NAV non_tech, perturbed tech, cash x2
    assert "<script src" not in page and "http" not in page.split("<main>")[1]  # offline, self-contained


def test_empty_inputs_render_notes(tmp_path):
    out = dash.build(tmp_path / "d.html", backtests_dir=tmp_path / "none", guardrails_dir=tmp_path / "none",
                     results_dir=tmp_path / "none", label_eval_json=tmp_path / "none.json", progress=lambda *_: None)
    page = out.read_text()
    assert "No backtests" in page and "No guardrail logs" in page and "No label-eval output" in page


def test_label_eval_log_fallback(tmp_path):
    (tmp_path / "validation").mkdir()
    (tmp_path / "validation" / "11-label-eval.log").write_text("Triage triage-v2 vs hand labels\n")
    le = dash.load_label_eval(tmp_path / "missing.json", tmp_path)
    assert le["kind"] == "log" and "triage-v2" in le["text"]
