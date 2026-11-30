import importlib.util
from pathlib import Path

import pytest

from src.decision_agent import DecisionConfig

spec = importlib.util.spec_from_file_location("reproduce", Path(__file__).resolve().parent.parent / "scripts" / "reproduce.py")
rep = importlib.util.module_from_spec(spec); spec.loader.exec_module(rep)


def test_run_names_match_decision_config():
    for name, flags in rep.agent_runs():
        cfg = DecisionConfig(universe=flags[1], use_news="--no-news" not in flags, mask="--mask" in flags)
        assert name == cfg.run_name
    assert len(rep.agent_runs()) == 8


def test_validation_plan_never_touches_test_split():
    stages = dict(rep.build_stages("validation"))
    flat = [x for cmds in stages.values() for c in cmds for x in c]
    assert "--allow-test" not in flat
    assert rep.event_window("2026-08-01", "2026-09-30") == ("2026-07-29", "2026-09-29")
    assert len(stages["decide"]) == 8 and len(stages["audit"]) == 8
    assert all("--reconcile" in c and "--ci" in c for c in stages["backtest"])
    assert "robustness" not in stages  # appears only once variants are registered


def test_test_split_needs_confirmation():
    with pytest.raises(SystemExit, match="on hold"):
        rep.main(["--split", "test", "--dry-run"])
    decide = dict(rep.build_stages("test"))["decide"]
    assert all("--allow-test" in c and "2026-10-01" in c for c in decide)


def test_robustness_hook(monkeypatch):
    monkeypatch.setattr(rep, "ROBUSTNESS_VARIANTS", [{"name": "shuffle", "flags": ["--shuffle-news"], "run_suffix": "-shuffle"}])
    cmds = dict(rep.build_stages("validation"))["robustness"]
    assert any("--shuffle-news" in c for c in cmds)
    assert any("tech-news-named-moderate-decide-v4-shuffle" in c for c in cmds)


def test_dry_run(capsys):
    assert rep.main(["--dry-run", "--from", "backtest"]) == 0
    out = capsys.readouterr().out
    assert "backtest" in out and "decide" not in out.split("# 01")[1].split("\n")[0]


def test_mcap_baseline_in_plan():
    stages = dict(rep.build_stages("validation"))
    assert any("fetch-caps" in c and "--if-missing" in c for c in stages["backfill"])
    assert any("coverage" in c and "--write-manifest" in c for c in stages["backfill"])
    for u in rep.UNIVERSES:
        assert any(f"{u}-baseline-mcap-moderate" in c for c in stages["backtest"])


def test_dashboard_is_the_optional_last_stage():
    stages = rep.build_stages("validation")
    assert stages[-1][0] == "dashboard" and "results/validation/dashboard.html" in stages[-1][1][0]
    assert "dashboard" not in dict(rep.build_stages("validation", dashboard=False))
