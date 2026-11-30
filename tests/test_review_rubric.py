import csv
import json

import pytest

from src.database import Database
from src.review_rubric import (find_pairs, pair_key, read_key, sample_for_review, sign_flip_p, summarize_reviews,
                               weighted_kappa, write_review_files)
from tests.helpers import make_news

DAYS = [f"2026-08-{d:02d}T00:00:00Z" for d in range(3, 23)]


def _write_run(dirpath, run, days, cites=True):
    with (dirpath / f"{run}.jsonl").open("w") as f:
        for i, d in enumerate(days):
            p = {"as_of": d, "run": run, "hold": i % 3 == 0, "weights": {"MSFT": 0.45, "NVDA": 0.45 - 0.01 * (i % 2)},
                 "cash": 0.1 + 0.01 * (i % 2), "rationale": f"{run} reason {i}",
                 "cited_article_ids": ["a1"] if cites and "-news-" in run else []}
            f.write(json.dumps(p) + "\n")


def _fill(path, out, values):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r.update(values(r))
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


def test_pair_key_and_pairs():
    assert pair_key("non_tech-nonews-named-moderate-decide-v2") == ("non_tech-*-named-moderate-decide-v2", "nonews")
    assert pair_key("tech-baseline-momentum-moderate") is None and pair_key("spy-baseline-buyhold") is None
    pairs = find_pairs(["tech-news-named-moderate-decide-v2", "tech-nonews-named-moderate-decide-v2",
                        "all-news-named-moderate-decide-v1"])  # v1 has no twin -> dropped
    assert list(pairs) == ["tech-*-named-moderate-decide-v2"]


def test_sample_is_paired_blind_and_deterministic(tmp_path):
    _write_run(tmp_path, "tech-news-named-moderate-decide-v2", DAYS)
    _write_run(tmp_path, "tech-nonews-named-moderate-decide-v2", DAYS[2:])  # different coverage: common days only
    _write_run(tmp_path, "spy-baseline-buyhold", DAYS)
    s = sample_for_review(tmp_path, days_per_pair=6)
    assert len(s["reasoning"]) == len(s["evidence"]) == 12 and len(s["key"]) == 24
    key = {k["item_id"]: k for k in s["key"]}
    news_days = sorted(k["as_of"] for k in s["key"] if k["sheet"] == "reasoning" and k["condition"] == "news")
    nonews_days = sorted(k["as_of"] for k in s["key"] if k["sheet"] == "reasoning" and k["condition"] == "nonews")
    assert news_days == nonews_days and set(news_days) <= set(DAYS[2:])
    for row in s["reasoning"]:  # nothing on the blind sheet names the run or the citations
        assert "run" not in row and "cited_articles" not in row and "news" not in row["item_id"]
        assert key[row["item_id"]]["sheet"] == "reasoning"
    assert {r["item_id"][0] for r in s["evidence"]} == {"E"}
    assert s == sample_for_review(tmp_path, days_per_pair=6)
    write_review_files(s, tmp_path / "out")
    with pytest.raises(FileExistsError):
        write_review_files(s, tmp_path / "out")


def test_evidence_sheet_shows_headlines_from_db(tmp_path):
    db = Database(tmp_path / "m.sqlite"); db.initialize()
    db.upsert_news(make_news("a1", "2026-08-01T12:00:00Z", tickers=["MSFT"], headline="Microsoft beats"))
    d = tmp_path / "dec"; d.mkdir()
    _write_run(d, "tech-news-named-moderate-decide-v2", DAYS[:3])
    _write_run(d, "tech-nonews-named-moderate-decide-v2", DAYS[:3])
    s = sample_for_review(d, days_per_pair=3, db=db)
    key = {k["item_id"]: k["condition"] for k in s["key"]}
    for r in s["evidence"]:
        if key[r["item_id"]] == "news":
            assert r["cited_articles"] == "[a1] Microsoft beats"
            assert r["other_articles_shown"] == "(decision log not in this database)"
        else:
            assert r["cited_articles"] == "(none)"


def test_summary_paired_diff_and_agreement(tmp_path):
    _write_run(tmp_path, "tech-news-named-moderate-decide-v2", DAYS)
    _write_run(tmp_path, "tech-nonews-named-moderate-decide-v2", DAYS)
    paths = write_review_files(sample_for_review(tmp_path, days_per_pair=8), tmp_path / "r")
    key = read_key(paths["key"])
    # reviewer A: news 4, no-news 3. reviewer B: same, except one disagreement by 1
    score = lambda bump: lambda r: {"R1_coherence": str((4 if key[r["item_id"]]["condition"] == "news" else 3)
                                                        + (bump if r["item_id"] == "R001" else 0)),
                                    "overall": "n/a"}
    _fill(paths["reasoning"], tmp_path / "reasoning_A.csv", score(0))
    _fill(paths["reasoning"], tmp_path / "reasoning_B.csv", score(1))
    _fill(paths["evidence"], tmp_path / "evidence_A.csv",
          lambda r: {"unsupported_claims": "0" if key[r["item_id"]]["condition"] == "news" else "2"})
    res = summarize_reviews([tmp_path / "reasoning_A.csv", tmp_path / "reasoning_B.csv",
                             tmp_path / "evidence_A.csv"], paths["key"])
    by = {c["criterion"]: c for c in res["criteria"]}
    assert res["reviewers"] == ["A", "B"]
    assert "overall" not in by  # all n/a
    r1 = by["R1_coherence"]
    assert r1["n_news"] == r1["n_nonews"] == r1["paired_n"] == 8
    assert r1["paired_diff"] == pytest.approx(1.0, abs=0.07)
    assert r1["p_value"] == pytest.approx(2 / 256)  # exact: all 8 signs positive
    assert r1["exact"] == pytest.approx(15 / 16) and r1["within1"] == 1.0 and r1["kappa"] > 0.8
    assert by["unsupported_claims"]["paired_diff"] == -2.0


def test_bad_scores_are_rejected(tmp_path):
    _write_run(tmp_path, "tech-news-named-moderate-decide-v2", DAYS)
    _write_run(tmp_path, "tech-nonews-named-moderate-decide-v2", DAYS)
    paths = write_review_files(sample_for_review(tmp_path, days_per_pair=2), tmp_path / "r")
    _fill(paths["reasoning"], tmp_path / "bad.csv", lambda r: {"R2_specificity": "6"})
    with pytest.raises(ValueError, match="R2_specificity"):
        summarize_reviews([tmp_path / "bad.csv"], paths["key"])


def test_stats_helpers():
    assert sign_flip_p([1.0] * 5) == pytest.approx(2 / 32)
    assert sign_flip_p([1, -1, 1, -1]) == 1.0
    assert weighted_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == pytest.approx(1.0)
    assert weighted_kappa([1, 5, 1, 5], [5, 1, 5, 1]) < 0
