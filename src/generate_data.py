"""Generate a synthetic insurance-claims dataset (~2.5% fraud).

Run:  python -m src.generate_data --n 20000
Swap in a real dataset (e.g. Kaggle vehicle-insurance-claim-fraud) by mapping its
columns to RAW_COLUMNS in src/features.py and saving it as data/claims.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def generate(n: int = 20000, fraud_rate: float = 0.025, seed: int = 42) -> pd.DataFrame:
    """Labels are drawn first; each fraudulent claim then shows *some* (not all) red flags,
    so fraud overlaps with honest claims the way it does in real data."""
    rng = np.random.default_rng(seed)
    f = rng.random(n) < fraud_rate  # True = fraud

    def flag(p):  # does this fraud claim show this red flag?
        return f & (rng.random(n) < p)

    policy_type = rng.choice(["auto", "health", "property"], size=n, p=[0.55, 0.30, 0.15])
    region = rng.choice(["north", "south", "east", "west"], size=n)
    claimant_age = np.clip(rng.normal(42, 13, n), 18, 85).astype(int)

    policy_age_days = np.where(flag(0.65), rng.integers(1, 90, n),
                               np.clip(rng.exponential(900, n), 1, 3650)).astype(int)
    prior_claims_12m = np.where(flag(0.55), rng.integers(2, 6, n), rng.poisson(0.3, n))
    days_to_file = np.where(flag(0.6), rng.integers(0, 3, n),
                            np.clip(rng.exponential(9, n), 0, 90)).astype(int)
    incident_hour = np.where(flag(0.5), rng.integers(0, 6, n), rng.integers(0, 24, n))
    police_report = np.where(flag(0.6) & (policy_type == "auto"), 0,
                             rng.binomial(1, np.where(policy_type == "auto", 0.75, 0.3)))
    witnesses = np.where(flag(0.6), 0, rng.poisson(0.9, n))
    provider_risk_score = np.where(flag(0.6), rng.beta(6, 3, n), rng.beta(2, 7, n)).round(3)
    vehicle_age = np.where(policy_type == "auto", rng.integers(0, 18, n), 0)
    annual_premium = np.clip(rng.normal(1200, 350, n), 300, 4000).round(2)
    claim_amount = np.where(flag(0.6), rng.lognormal(9.6, 0.5, n),
                            rng.lognormal(7.9, 0.9, n))
    claim_amount = np.clip(claim_amount, 200, 80000).round(2)

    return pd.DataFrame(
        {
            "claim_id": [f"CLM{100000 + i}" for i in range(n)],
            "policy_type": policy_type,
            "region": region,
            "policy_age_days": policy_age_days,
            "claimant_age": claimant_age,
            "prior_claims_12m": prior_claims_12m,
            "days_to_file": days_to_file,
            "incident_hour": incident_hour,
            "police_report": police_report,
            "witnesses": witnesses,
            "provider_risk_score": provider_risk_score,
            "vehicle_age": vehicle_age,
            "annual_premium": annual_premium,
            "claim_amount": claim_amount,
            "is_fraud": f.astype(int),
        }
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--fraud-rate", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    DATA_DIR.mkdir(exist_ok=True)
    df = generate(args.n, args.fraud_rate, args.seed)
    df.to_csv(DATA_DIR / "claims.csv", index=False)
    print(f"Saved {len(df)} claims to data/claims.csv | fraud rate = {df.is_fraud.mean():.2%}")
