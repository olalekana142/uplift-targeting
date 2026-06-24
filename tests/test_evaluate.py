"""Unit tests for the uplift metrics — the part most likely to be subtly wrong."""
import numpy as np

from src.evaluate import qini_curve, uplift_at_k, auuc


def _synthetic(n=4000, seed=0):
    """Make data where a known subgroup is genuinely persuadable, so a good ranking
    must beat a random one. Feature `x` drives the true uplift."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    t = rng.integers(0, 2, n)
    # control conversion ~0.1; treatment adds up to +0.3 for high-x users.
    p = 0.1 + 0.3 * x * t
    y = (rng.uniform(0, 1, n) < p).astype(int)
    true_uplift = x            # higher x -> higher real uplift
    return true_uplift, t, y


def test_qini_endpoints():
    u, t, y = _synthetic()
    x, q = qini_curve(u, t, y, n_bins=20)
    assert x[0] == 0.0 and q[0] == 0.0          # curve starts at origin
    assert abs(x[-1] - 1.0) < 1e-9               # ends at full population


def test_good_ranking_beats_random_auuc():
    u, t, y = _synthetic()
    rng = np.random.default_rng(1)
    good = auuc(u, t, y)
    rand = auuc(rng.normal(size=len(u)), t, y)
    assert good > rand                            # the signal must be detectable


def test_uplift_at_k_top_is_higher():
    u, t, y = _synthetic()
    top = uplift_at_k(u, t, y, 0.2)
    bottom = uplift_at_k(-u, t, y, 0.2)           # worst-ranked first
    assert top > bottom
