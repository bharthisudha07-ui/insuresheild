import json
from pathlib import Path

import pandas as pd
import pytest

from src.features import FEATURES, build_features
from src.generate_data import generate

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_FRAUDY = {
    "policy_type": "auto", "region": "north", "policy_age_days": 20, "claimant_age": 34,
    "prior_claims_12m": 4, "days_to_file": 1, "incident_hour": 2, "police_report": 0,
    "witnesses": 0, "provider_risk_score": 0.85, "vehicle_age": 6,
    "annual_premium": 1100, "claim_amount": 16000,
}
SAMPLE_CLEAN = {**SAMPLE_FRAUDY, "policy_age_days": 1500, "prior_claims_12m": 0, "days_to_file": 10,
                "incident_hour": 14, "police_report": 1, "witnesses": 2, "provider_risk_score": 0.1,
                "claim_amount": 1500}


def test_generator_fraud_rate_and_columns():
    df = generate(5000, fraud_rate=0.03, seed=1)
    assert 0.015 < df.is_fraud.mean() < 0.05
    assert df.claim_id.is_unique


def test_features_shape_and_no_nans():
    X = build_features(generate(500, seed=2))
    assert list(X.columns) == FEATURES
    assert not X.isna().any().any()


needs_model = pytest.mark.skipif(not (ROOT / "models" / "model.joblib").exists(),
                                 reason="run `python -m src.train` first")


@needs_model
def test_fraudy_claim_scores_higher_than_clean_claim():
    from src.inference import Scorer
    s = Scorer()
    p = s.score(pd.DataFrame([SAMPLE_FRAUDY, SAMPLE_CLEAN]))
    assert p[0] > p[1]
    assert p[0] >= s.threshold


@needs_model
def test_metrics_meet_targets():
    m = json.loads((ROOT / "models" / "metrics.json").read_text())
    main = [v for k, v in m.items() if "threshold" in v][0]
    assert main["recall"] > 0.80
    assert main["false_positive_rate"] < 0.05


@needs_model
def test_api_score_endpoint():
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/score", json=SAMPLE_FRAUDY)
        assert r.status_code == 200
        body = r.json()
        assert body["flagged_for_review"] is True
        assert 0 <= body["fraud_probability"] <= 1
        assert client.post("/score", json={**SAMPLE_FRAUDY, "claim_amount": -5}).status_code == 422
