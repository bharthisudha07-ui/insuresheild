"""FastAPI scoring service.   Run: uvicorn api.main:app --reload"""
import time
from contextlib import asynccontextmanager
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.inference import Scorer

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state["scorer"] = Scorer()
    except FileNotFoundError:
        state["scorer"] = None  # /health will report the model is missing
    yield


app = FastAPI(title="InsureShield - Insurance Claims Fraud API", version="1.0.0", lifespan=lifespan)


class Claim(BaseModel):
    policy_type: Literal["auto", "health", "property"]
    region: Literal["north", "south", "east", "west"]
    policy_age_days: int = Field(ge=0)
    claimant_age: int = Field(ge=16, le=110)
    prior_claims_12m: int = Field(ge=0)
    days_to_file: int = Field(ge=0)
    incident_hour: int = Field(ge=0, le=23)
    police_report: int = Field(ge=0, le=1)
    witnesses: int = Field(ge=0)
    provider_risk_score: float = Field(ge=0, le=1)
    vehicle_age: int = Field(ge=0)
    annual_premium: float = Field(gt=0)
    claim_amount: float = Field(gt=0)

    model_config = {"json_schema_extra": {"example": {
        "policy_type": "auto", "region": "north", "policy_age_days": 30, "claimant_age": 34,
        "prior_claims_12m": 3, "days_to_file": 1, "incident_hour": 2, "police_report": 0,
        "witnesses": 0, "provider_risk_score": 0.8, "vehicle_age": 6,
        "annual_premium": 1100, "claim_amount": 14500}}}


class ScoreResponse(BaseModel):
    fraud_probability: float
    risk_band: Literal["LOW", "REVIEW", "HIGH"]
    flagged_for_review: bool
    reason_codes: list[str]
    latency_ms: float


@app.get("/health")
def health():
    s = state.get("scorer")
    return {"status": "ok" if s else "model_missing",
            "model_type": s.meta["model_type"] if s else None,
            "threshold": s.threshold if s else None}


@app.post("/score", response_model=ScoreResponse)
def score(claim: Claim):
    s = state.get("scorer")
    if s is None:
        raise HTTPException(503, "Model not loaded. Run `python -m src.train` first.")
    t0 = time.perf_counter()
    df = pd.DataFrame([claim.model_dump()])
    p = float(s.score(df)[0])
    reasons = s.reason_codes(df)[0]
    return ScoreResponse(fraud_probability=round(p, 4), risk_band=s.risk_band(p),
                         flagged_for_review=p >= s.threshold, reason_codes=reasons,
                         latency_ms=round((time.perf_counter() - t0) * 1000, 2))
