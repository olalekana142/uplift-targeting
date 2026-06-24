"""Uplift-specific evaluation: Qini, AUUC, and uplift@k.

These replace AUC/accuracy because we are scoring a *ranking of who to treat*, not a
classifier. On a randomized test set, the realized incremental conversions from
targeting the top-k by predicted uplift are an unbiased estimate of policy value.
"""
from __future__ import annotations

import numpy as np

# numpy>=2.0 renamed trapz -> trapezoid; support both.
_trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))


def _order_by_uplift(uplift: np.ndarray) -> np.ndarray:
    return np.argsort(-uplift)   # descending: best-to-treat first


def qini_curve(uplift, treatment, outcome, n_bins: int = 50):
    """Return (x, y) points of the Qini curve.

    At each fraction of the population (ranked by predicted uplift) the Qini value is:
        Y_t - Y_c * (N_t / N_c)
    i.e. incremental outcomes among treated, minus the control rate scaled to the
    treated count — the cumulative *incremental* conversions captured so far.
    """
    order = _order_by_uplift(np.asarray(uplift))
    t = np.asarray(treatment)[order]
    y = np.asarray(outcome)[order]
    n = len(t)

    xs, ys = [0.0], [0.0]
    for b in range(1, n_bins + 1):
        k = int(round(n * b / n_bins))
        tk, yk = t[:k], y[:k]
        n_t, n_c = tk.sum(), (1 - tk).sum()
        y_t = yk[tk == 1].sum()
        y_c = yk[tk == 0].sum()
        qini = y_t - (y_c * n_t / n_c if n_c > 0 else 0.0)
        xs.append(k / n)
        ys.append(qini)
    return np.array(xs), np.array(ys)


def auuc(uplift, treatment, outcome, n_bins: int = 50) -> float:
    """Area Under the Uplift Curve (trapezoidal), normalized to [0,1] of the x-axis.
    Higher = the model ranks genuinely persuadable users first."""
    x, y = qini_curve(uplift, treatment, outcome, n_bins)
    # Normalize y by the final reachable incremental outcomes so models are comparable.
    denom = abs(y[-1]) if y[-1] != 0 else 1.0
    return float(_trapz(y / denom, x))


def uplift_at_k(uplift, treatment, outcome, k_fraction: float) -> float:
    """Incremental conversion *rate* if we treat the top-k_fraction by predicted uplift.

    = (conversion rate among treated in top-k) - (conversion rate among control in top-k).
    This is the number a stakeholder actually cares about.
    """
    order = _order_by_uplift(np.asarray(uplift))
    k = int(round(len(order) * k_fraction))
    idx = order[:k]
    t = np.asarray(treatment)[idx]
    y = np.asarray(outcome)[idx]
    rate_t = y[t == 1].mean() if (t == 1).any() else 0.0
    rate_c = y[t == 0].mean() if (t == 0).any() else 0.0
    return float(rate_t - rate_c)


def evaluate_all(uplift, treatment, outcome, cfg: dict) -> dict:
    ev = cfg["evaluation"]
    metrics = {
        "auuc": auuc(uplift, treatment, outcome, ev["n_qini_bins"]),
        "uplift_at_k": {
            f"{int(f*100)}%": uplift_at_k(uplift, treatment, outcome, f)
            for f in ev["k_fractions"]
        },
    }
    return metrics


def save_qini_plot(uplift, treatment, outcome, path: str, n_bins: int = 50) -> None:
    """Persist the Qini curve vs the random-targeting diagonal."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, y = qini_curve(uplift, treatment, outcome, n_bins)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x, y, label="model (uplift ranking)", lw=2)
    ax.plot([0, 1], [0, y[-1]], "--", color="gray", label="random targeting")
    ax.set_xlabel("fraction of population targeted")
    ax.set_ylabel("cumulative incremental conversions")
    ax.set_title("Qini curve")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
