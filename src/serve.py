"""FastAPI service: load the trained uplift artifact and score users.

POST /predict -> predicted uplift + budget-aware recommended action.
GET  /health  -> liveness/readiness for containers and HF Spaces.

Run:  uvicorn src.serve:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.data import sanitize_columns

MODEL_PATH = os.environ.get("MODEL_PATH", "models/uplift_model.joblib")

app = FastAPI(
    title="Uplift Targeting Service",
    description="Predicts incremental treatment effect (uplift) and recommends contact under budget.",
    version="0.1.0",
)

_ARTIFACT: dict | None = None


def _load():
    global _ARTIFACT
    if _ARTIFACT is None:
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError(f"model artifact not found at {MODEL_PATH}; run `make train` first")
        _ARTIFACT = joblib.load(MODEL_PATH)
    return _ARTIFACT


class UserFeatures(BaseModel):
    """Pre-treatment features. Extra keys are ignored; missing one-hot columns default to 0."""
    recency: int = Field(..., ge=0, description="months since last purchase")
    history: float = Field(..., ge=0, description="historical spend ($)")
    mens: int = Field(0, ge=0, le=1)
    womens: int = Field(0, ge=0, le=1)
    newbie: int = Field(0, ge=0, le=1, description="1 = new customer in last 12 months")
    history_segment: str = Field("2) $100 - $200")
    zip_code: str = Field("Surburban")
    channel: str = Field("Web")

    model_config = {"json_schema_extra": {"example": {
        "recency": 6, "history": 142.4, "mens": 1, "womens": 0, "newbie": 0,
        "history_segment": "2) $100 - $200", "zip_code": "Surburban", "channel": "Web"}}}


class UpliftResponse(BaseModel):
    uplift: float
    recommend_contact: bool
    threshold: float


def _to_feature_row(user: UserFeatures, feature_names: list[str]) -> pd.DataFrame:
    """Align an incoming record to the trained one-hot schema (unseen categories -> all-zeros)."""
    raw = pd.DataFrame([user.model_dump()])
    encoded = pd.get_dummies(raw)
    encoded.columns = sanitize_columns(encoded.columns)
    return encoded.reindex(columns=feature_names, fill_value=0)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": os.path.exists(MODEL_PATH)}


@app.post("/predict", response_model=UpliftResponse)
def predict(user: UserFeatures):
    try:
        art = _load()
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))

    row = _to_feature_row(user, art["feature_names"])
    uplift = float(art["learner"].predict_uplift(row)[0])
    threshold = art["config"]["serving"]["budget_threshold"]
    return UpliftResponse(
        uplift=uplift,
        recommend_contact=uplift > threshold,
        threshold=threshold,
    )
