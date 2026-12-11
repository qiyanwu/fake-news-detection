from fakenews.evaluate import compute_metrics, wilson_ci


def test_wilson_ci_contains_point_estimate():
    for k, n in [(0, 10), (10, 10), (97, 100), (6720, 6735), (1, 2)]:
        lo, hi = wilson_ci(k, n)
        assert 0.0 <= lo <= k / n <= hi <= 1.0


def test_wilson_ci_known_value():
    lo, hi = wilson_ci(50, 100)
    assert abs(lo - 0.4038) < 1e-3 and abs(hi - 0.5962) < 1e-3


def test_n_errors_in_metrics():
    m = compute_metrics([0, 1, 1, 0], [0, 1, 0, 1], [0.1, 0.9, 0.4, 0.6])
    assert m["n_errors"] == 2
