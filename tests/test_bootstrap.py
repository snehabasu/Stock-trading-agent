import random

import pytest

from src.bootstrap import (_percentile, block_indices, bootstrap_ci, compare, format_cis, paired_bootstrap_ci,
                           run_cis)


def series(n, mu, sd, seed):
    rng = random.Random(seed)
    return [rng.gauss(mu, sd) for _ in range(n)]


def test_block_indices_are_contiguous_and_wrap():
    idx = block_indices(10, 4, random.Random(1))
    assert len(idx) == 10
    for k in range(0, 8, 4):
        blk = idx[k:k + 4]
        assert all((b - a) % 10 == 1 for a, b in zip(blk, blk[1:]))


def test_percentile_interpolates():
    assert _percentile([0, 10], 0.5) == 5
    assert _percentile([1, 2, 3, 4, 5], 0.25) == 2


def test_ci_contains_point_and_is_reproducible():
    r = series(60, 0.001, 0.01, 0)
    a = bootstrap_ci(r, samples=2000, block=5, seed=7)
    b = bootstrap_ci(r, samples=2000, block=5, seed=7)
    assert a == b
    for k in ("total_return", "mean_daily", "sharpe"):
        assert a[k]["lo"] <= a[k]["point"] <= a[k]["hi"]
    total = 1.0
    for x in r:
        total *= 1 + x
    assert a["total_return"]["point"] == pytest.approx(total - 1)


def test_paired_difference_detects_a_real_edge_and_not_noise():
    market = series(120, 0.0005, 0.012, 1)
    noise = series(120, 0.0, 0.001, 2)
    edge = [m + 0.002 + e for m, e in zip(market, noise)]      # +20 bps/day on top of the same market
    same = [m + e for m, e in zip(market, noise)]
    hit = paired_bootstrap_ci(edge, market, samples=2000)
    assert hit["mean_daily"]["lo"] > 0 and hit["mean_daily"]["p_value"] < 0.01
    null = paired_bootstrap_ci(same, market, samples=2000)
    assert null["mean_daily"]["lo"] < 0 < null["mean_daily"]["hi"] and null["mean_daily"]["p_value"] > 0.05


def test_pairing_cancels_the_shared_market_move():
    """Two runs with identical big market exposure and a small edge: the paired CI is far
    tighter than the gap between their separate CIs would suggest."""
    market = series(60, 0.0, 0.02, 3)
    a = [m + 0.001 for m in market]
    sep = bootstrap_ci(a, samples=1000)["mean_daily"]
    pair = paired_bootstrap_ci(a, market, samples=1000)["mean_daily"]
    assert pair["hi"] - pair["lo"] < (sep["hi"] - sep["lo"]) / 10
    assert pair["point"] == pytest.approx(0.001)


def test_compare_aligns_dates_and_formats():
    def res(run, dates, daily):
        return {"run": run, "summary": {"dates": dates, "daily": daily, "bench_daily": [0.0] * len(daily)}}
    a = res("tech-news-x", ["d1", "d2", "d3", "d4"], [0.01, 0.0, 0.02, -0.01])
    b = res("tech-nonews-x", ["d2", "d3", "d4", "d5"], [0.0, 0.01, -0.01, 0.5])
    c = compare(a, b, samples=200)
    assert c["days"] == 3 and c["start"] == "d2" and c["end"] == "d4"
    assert c["mean_daily"]["point"] == pytest.approx((0 + 0.01 + 0) / 3)
    text = format_cis([run_cis(a, samples=200)], [c])
    assert "tech-news-x minus tech-nonews-x (3 days)" in text and "p=" in text
    assert compare(a, res("z", ["d9"], [0.1])) is None


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([0.1, 0.2], [0.1])
    with pytest.raises(ValueError):
        bootstrap_ci([0.1])
