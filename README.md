# uplift-targeting

An end-to-end uplift modeling service: data -> model -> evaluation -> REST API -> Docker.
It predicts the *incremental effect* of contacting a customer, not just their probability
of converting.

## The problem

A marketing or retention team has a fixed budget and can only contact a fraction of its
customers. The obvious approach is to target the people most likely to convert. But many
of them would have converted anyway, so contacting them is wasted spend — and a few react
badly to being contacted at all ("sleeping dogs").

What we actually want is to find the customers whose behavior *changes* because of the
contact — the incremental treatment effect, or uplift. This project models uplift directly
and uses it to decide who to contact under a budget.

## Results

Hillstrom dataset, outcome = `visit`, 48k train / 16k test, randomized treatment.
Metric = **AUUC** (area under the uplift curve) and **uplift@k** (incremental conversion rate
in the top-k by predicted uplift). Learner sweep (`s/t/x`) selected the **S-learner**.

| Model                         | AUUC      | Uplift@10%  | Uplift@30%  |
|-------------------------------|:----------:|:------------:|:------------:|
| Random targeting              |   0.480    |    0.053     |    0.044     |
| Target-by-conversion (naive)  |   0.538    |    0.071     |  **0.081**   |
| **S-learner (uplift)**       | **0.558**  |  **0.087**   |    0.072     |
| T-learner (uplift)            |   0.529    |    0.074     |    0.074     |
| X-learner (uplift)            |   0.547    |    0.074     |    0.074     |

The S-learner beats naive conversion-targeting on full-curve AUUC (0.558 vs 0.538) and is
strongest at the top of the ranking (uplift@10% of 0.087 vs 0.071), which is the part that
matters when you can only contact a small fraction of customers.

One caveat worth being upfront about: naive targeting edges ahead at uplift@30%. The uplift
model concentrates its lift in the top decile while naive spreads it out, so which one wins
depends on your contact budget. The gaps are also small on this dataset — bootstrap
confidence intervals are the next step before calling the AUUC difference significant. See
[DECISIONS.md](DECISIONS.md).

See [reports/qini.png](reports/qini.png) for the Qini curve vs random targeting.

## How the model is trained

Training has two layers — a **base learning algorithm** wrapped by an **uplift strategy**:

1. **Base estimator — LightGBM** (gradient-boosted decision trees). The actual learner: it
   builds many small trees in sequence, each correcting the previous one's errors. Chosen
   because it's strong on tabular data out of the box. Swappable to logistic regression via
   `conf/config.yaml`.
2. **Uplift meta-learner — S- / T- / X-learner** (default **S-learner**). A wrapper that turns
   ordinary prediction into *treatment-effect* prediction:
   - **S-learner** ("Single") — one model; the treatment flag is just another feature.
     `uplift = f(x, treat=1) - f(x, treat=0)`.
   - **T-learner** ("Two") — two models, one per arm. `uplift = f_treated(x) - f_control(x)`.
   - **X-learner** — T-learner plus cross-imputed effects; better under treatment/control imbalance.

> In one line: *an S-learner uplift model with a LightGBM base estimator, trained on the
> randomized Hillstrom email dataset (48k train / 16k test).*

## Metrics glossary

| Term | Meaning |
|---|---|
| **Treatment / Control** | Customers who got the email (treatment) vs who didn't (control). Assignment is **randomized** — this is what makes unbiased uplift estimation possible. |
| **Uplift (tau)** | The incremental effect for a customer: `P(visit | emailed) - P(visit | not emailed)`. We predict whether the email *changes* behavior, not just whether they'll visit. |
| **Qini curve** | Cumulative *incremental* conversions as you target more of the population, ranked best-first by predicted uplift. A good model bows above the random-targeting diagonal. |
| **AUUC** | *Area Under the Uplift Curve* — one number summarizing the whole Qini curve. Higher = the model ranks genuinely persuadable customers first. |
| **Uplift@k** | Incremental conversion rate if you contact only the top **k%** by predicted uplift. E.g. `uplift@10% = 0.087` -> targeting the best 10% yields ~8.7 extra conversions per 100 contacted. The budget-aware number stakeholders care about. |

## Quickstart

```bash
# 1. install
pip install -r requirements.txt

# 2. get data + train (Hillstrom by default; swap to Criteo via conf/config.yaml)
make data
make train          # writes models/uplift_model.joblib + reports/metrics.json

# 3. evaluate
make evaluate       # Qini curve, AUUC, uplift@k -> reports/

# 4. serve
make serve          # FastAPI on http://localhost:8000  (/docs for Swagger)

# 5. container
make docker-build && make docker-run
```

On Windows without `make`, run the underlying commands directly (see the [Makefile](Makefile)).

## API

`POST /predict` — given a user's features, returns predicted uplift and a budget-aware recommended action:

```json
{
  "uplift": 0.043,
  "p_treated": 0.151,
  "p_control": 0.108,
  "recommend_contact": true,
  "explanation": { "recency": -0.02, "history": 0.03, "channel_Web": 0.01 }
}
```

## Design notes

A few choices that the project is built around, explained in full in [DECISIONS.md](DECISIONS.md):

1. **Problem framing** — we model treatment effect under a budget, not outcome probability.
2. **Evaluation** — Qini / AUUC / uplift@k on a randomized treatment/control split, rather than AUC.
3. **Baselines** — random and naive-conversion targeting are included so the lift is measurable.
4. **Production** — config-driven, seeded, tested, containerized, and deployable to HF Spaces.
5. **Tradeoffs** — the non-obvious decisions are written down rather than left implicit.

## Repo layout

```
.
├── conf/config.yaml        # all knobs: dataset, model, split, paths
├── src/
│   ├── data.py             # download, clean, feature-engineer, T/C split
│   ├── uplift.py           # S-/T-/X-learner meta-learners
│   ├── evaluate.py         # Qini, AUUC, uplift@k
│   ├── train.py            # orchestration entrypoint
│   └── serve.py            # FastAPI app
├── tests/                  # pytest: schema, model contract, API
├── reports/                # metrics + plots (generated)
├── models/                 # versioned artifacts (generated)
├── Dockerfile
├── Makefile
├── requirements.txt
├── DECISIONS.md            # <- the tradeoffs writeup (read this in interviews)
└── README.md
```

## Roadmap

- [ ] Week 1 — data, EDA, leakage audit, baselines, define uplift metric
- [ ] Week 2 — T-/X-learner, hyperparameter tuning, Qini evaluation
- [ ] Week 3 — FastAPI + Docker + tests + CI
- [ ] Week 4 — Criteo scale-up, monitoring stub, HF Spaces deploy, writeup
