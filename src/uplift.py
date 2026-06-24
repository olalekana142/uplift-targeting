"""Uplift meta-learners (S-, T-, X-learner) built on a swappable base estimator.

Why meta-learners instead of a black-box uplift package? Because the whole point of
this project is to *show the reasoning*. Meta-learners reduce uplift to ordinary
supervised learning in a way that's transparent and easy to defend in an interview:

  S-learner  : one model, treatment as a feature.            tau(x) = f(x,1) - f(x,0)
  T-learner  : two models, one per arm.                      tau(x) = f_t(x) - f_c(x)
  X-learner  : T-learner + cross-imputed effects, propensity-weighted. Better on
               imbalanced treatment/control sizes.

All learners expose `.fit(X, t, y)` and `.predict_uplift(X)` so the rest of the
pipeline never depends on which one is configured.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression


def make_base_estimator(cfg: dict):
    """Factory for the per-arm base classifier, driven by config."""
    kind = cfg["model"]["base_estimator"]
    if kind == "logistic":
        return LogisticRegression(max_iter=1000)
    if kind == "lightgbm":
        from lightgbm import LGBMClassifier
        p = cfg["model"]["lightgbm"]
        return LGBMClassifier(
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            num_leaves=p["num_leaves"],
            subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"],
            min_child_samples=p["min_child_samples"],
            random_state=cfg["seed"],
            verbosity=-1,
        )
    raise ValueError(f"unknown base_estimator: {kind}")


def _proba1(model, X) -> np.ndarray:
    """P(y=1 | X) regardless of class ordering."""
    classes = list(model.classes_)
    return model.predict_proba(X)[:, classes.index(1)]


class SLearner:
    def __init__(self, base): self.base = base
    def fit(self, X, t, y):
        Xt = np.column_stack([np.asarray(X), t])
        self.model = clone(self.base).fit(Xt, y)
        return self
    def predict_uplift(self, X):
        X = np.asarray(X)
        ones = np.column_stack([X, np.ones(len(X))])
        zeros = np.column_stack([X, np.zeros(len(X))])
        return _proba1(self.model, ones) - _proba1(self.model, zeros)


class TLearner:
    def __init__(self, base): self.base = base
    def fit(self, X, t, y):
        X = np.asarray(X); t = np.asarray(t)
        self.m_t = clone(self.base).fit(X[t == 1], y[t == 1])
        self.m_c = clone(self.base).fit(X[t == 0], y[t == 0])
        return self
    def predict_uplift(self, X):
        X = np.asarray(X)
        return _proba1(self.m_t, X) - _proba1(self.m_c, X)


class XLearner:
    """X-learner (Künzel et al., 2019). Stage 1: outcome models per arm.
    Stage 2: impute individual treatment effects and regress them. Combine with
    a propensity weight g(x) so the better-estimated arm dominates."""
    def __init__(self, base): self.base = base
    def fit(self, X, t, y):
        X = np.asarray(X); t = np.asarray(t); y = np.asarray(y)
        # Stage 1
        self.m_t = clone(self.base).fit(X[t == 1], y[t == 1])
        self.m_c = clone(self.base).fit(X[t == 0], y[t == 0])
        # Stage 2: imputed treatment effects
        d_t = y[t == 1] - _proba1(self.m_c, X[t == 1])   # treated: actual - predicted-as-control
        d_c = _proba1(self.m_t, X[t == 0]) - y[t == 0]   # control: predicted-as-treated - actual
        from sklearn.base import is_classifier
        # Effects are continuous -> use regressors. Fall back to the base if it regresses.
        self.tau_t = _as_regressor(self.base, self.m_t).fit(X[t == 1], d_t)
        self.tau_c = _as_regressor(self.base, self.m_c).fit(X[t == 0], d_c)
        # Propensity g(x)
        self.prop = clone(self.base).fit(X, t)
        return self
    def predict_uplift(self, X):
        X = np.asarray(X)
        g = _proba1(self.prop, X)
        return g * self.tau_c.predict(X) + (1 - g) * self.tau_t.predict(X)


def _as_regressor(base_cfg_estimator, fitted_classifier):
    """X-learner stage 2 needs a regressor. Mirror the base family."""
    from lightgbm import LGBMRegressor
    from sklearn.linear_model import LinearRegression
    name = type(fitted_classifier).__name__.lower()
    if "lgbm" in name:
        return LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=31,
                             random_state=0, verbosity=-1)
    return LinearRegression()


LEARNERS = {"s_learner": SLearner, "t_learner": TLearner, "x_learner": XLearner}


def build_learner(cfg: dict):
    name = cfg["model"]["learner"]
    if name not in LEARNERS:
        raise ValueError(f"unknown learner: {name}")
    return LEARNERS[name](make_base_estimator(cfg))
