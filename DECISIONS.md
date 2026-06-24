# Design Decisions & Tradeoffs

Notes on the non-obvious choices in this project and the reasoning behind them. If you're
reviewing the code, this is the context that isn't visible in the diffs.

## 1. Why uplift, not churn/conversion prediction?

The business action is *contacting a user under a fixed budget*. The value of an action
depends on whether the user's behavior **changes** because of it — the incremental
effect — not on their baseline propensity. Targeting by predicted conversion wastes
budget on "sure things" and can hurt via "sleeping dogs" (users who react negatively).
We therefore model `tau(x) = P(y=1 | do(treat), x) - P(y=1 | do(control), x)` directly.

## 2. Why meta-learners (S/T/X) instead of a black-box uplift library?

Transparency and defensibility. Meta-learners reduce uplift to ordinary supervised
learning, so every modeling choice is explainable. T-learner is the workhorse;
X-learner is included because it handles **treatment/control imbalance** better by
cross-imputing effects and weighting by propensity — relevant when we scale to Criteo,
where the control group is small.

## 3. Why evaluate with Qini/AUUC/uplift@k, not AUC?

We are scoring a **ranking of whom to treat**, not a classifier. Because the test set
comes from a **randomized** experiment, the realized incremental conversions among the
top-k by predicted uplift are an *unbiased* estimate of the policy's value. AUC would
measure outcome separability, which is the wrong question.

## 4. Why two deliberately strong baselines?

- **Random targeting** — the floor; shows the model captures some signal at all.
- **Naive conversion targeting** — ranking by P(convert) instead of by uplift. This is the
  intuitive approach, so beating it on Qini is the point of the whole exercise.

If the uplift model can't beat naive-conversion targeting, the premise doesn't hold, and
the metrics will show that plainly rather than hiding it.

## 5. Leakage discipline

Only **pre-treatment** features enter the model. `visit`, `conversion`, and `spend` are
outcomes and never features. The treatment column is the randomized assignment, used as
a label/condition, never as an input feature (except inside the S-learner, by design).

## 6. Why Hillstrom first, Criteo later?

Get the *entire* pipeline (data -> model -> eval -> API -> container) working on 64k rows in
days, then scale to Criteo's 14M rows by changing one config block and adding a loader
that honors the same `(X, treatment, outcome)` contract. The idea is to validate the whole
system on cheap data before spending compute on the large one.

## 7. Serving & hosting

The production artifact is a **FastAPI + Docker** service with Pydantic validation and a
`/health` endpoint. The same image deploys to **HuggingFace Spaces (Docker SDK)** for a
free public URL — the deployed thing *is* the real backend, not a separate toy. The model
artifact is versioned on the **HF Hub**. Rationale: a clickable live link plus a real,
testable API beats either one alone.

## 8. Experiment tracking: DagsHub MLflow + Colab compute

Training logs params, metrics (AUUC, uplift@k for the model and both baselines), and
artifacts (model, `qini.png`) to a **free DagsHub-hosted MLflow** server. Compute runs on
**Colab** (`notebooks/colab_train.ipynb`). Rationale: this demonstrates *remote* experiment
tracking and reproducible cloud training — standard team practice — at zero cost.

Tracking is **opt-in via env vars** (`src/tracking.py`): with `MLFLOW_TRACKING_URI` unset,
every tracking call is a no-op, so local dev and CI run offline with zero config. This keeps
the pipeline decoupled from any one tracking vendor.

Honest caveats: Colab sessions are ephemeral (re-clone + reinstall each session; persist the
artifact to the HF Hub or DagsHub, not Colab disk), and DagsHub's free MLflow has rate
limits — fine at this project's scale, but I wouldn't run a 1000-trial sweep against it.

## 9. Open risks / what I'd do next (honesty section)

- Hillstrom's effect sizes are small; confidence intervals on Qini (via bootstrapping)
  should be added before claiming a win.
- Propensity in the X-learner is estimated, not known; on Hillstrom assignment is ~50/50
  so this is mild, but it matters on Criteo.
- No drift monitoring yet — a `/metrics` endpoint logging input distributions is the
  Week-4 task, so retraining can be triggered on covariate shift.
- SHAP explanations are stubbed in the README response shape but not yet wired into
  `serve.py`; that's a deliberate next step, not a claimed feature.
