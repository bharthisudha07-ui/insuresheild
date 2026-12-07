"""Feature engineering shared by training, API and dashboard."""
import numpy as np
import pandas as pd

POLICY_TYPES = {"auto": 0, "health": 1, "property": 2}
REGIONS = {"north": 0, "south": 1, "east": 2, "west": 3}

RAW_COLUMNS = [
    "policy_type", "region", "policy_age_days", "claimant_age", "prior_claims_12m",
    "days_to_file", "incident_hour", "police_report", "witnesses",
    "provider_risk_score", "vehicle_age", "annual_premium", "claim_amount",
]

FEATURES = [
    "claim_amount", "claim_amount_log", "annual_premium", "claim_to_premium_ratio",
    "policy_age_days", "new_policy_flag", "claimant_age", "prior_claims_12m",
    "days_to_file", "filed_within_2_days", "incident_hour", "late_night_flag",
    "police_report", "witnesses", "provider_risk_score", "vehicle_age",
    "policy_type_code", "region_code",
]

# Plain-language templates used for adjuster-facing reason codes.
REASON_TEMPLATES = {
    "claim_amount": "Claim amount is high (${claim_amount:,.0f})",
    "claim_amount_log": "Claim amount is unusual for this kind of policy",
    "annual_premium": "Premium level is unusual relative to the claim",
    "claim_to_premium_ratio": "Claim is {claim_to_premium_ratio:.1f}x the annual premium",
    "policy_age_days": "Policy is only {policy_age_days:.0f} days old",
    "new_policy_flag": "Claim filed within the first 90 days of the policy",
    "claimant_age": "Claimant age profile is associated with higher risk",
    "prior_claims_12m": "{prior_claims_12m:.0f} prior claims in the last 12 months",
    "days_to_file": "Filed {days_to_file:.0f} days after the incident",
    "filed_within_2_days": "Filed within 2 days of the incident",
    "incident_hour": "Incident reported at an unusual hour ({incident_hour:.0f}:00)",
    "late_night_flag": "Incident happened late at night (00:00-05:59)",
    "police_report": "No police report on file",
    "witnesses": "Few or no witnesses ({witnesses:.0f})",
    "provider_risk_score": "Repair shop / provider risk score is high ({provider_risk_score:.2f})",
    "vehicle_age": "Vehicle age ({vehicle_age:.0f} yrs) raises risk",
    "policy_type_code": "Policy type is associated with higher fraud rates",
    "region_code": "Region is associated with higher fraud rates",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["claim_amount"] = df["claim_amount"].astype(float)
    out["claim_amount_log"] = np.log1p(out["claim_amount"])
    out["annual_premium"] = df["annual_premium"].astype(float)
    out["claim_to_premium_ratio"] = out["claim_amount"] / out["annual_premium"].clip(lower=1)
    out["policy_age_days"] = df["policy_age_days"]
    out["new_policy_flag"] = (df["policy_age_days"] < 90).astype(int)
    out["claimant_age"] = df["claimant_age"]
    out["prior_claims_12m"] = df["prior_claims_12m"]
    out["days_to_file"] = df["days_to_file"]
    out["filed_within_2_days"] = (df["days_to_file"] <= 2).astype(int)
    out["incident_hour"] = df["incident_hour"]
    out["late_night_flag"] = (df["incident_hour"] <= 5).astype(int)
    out["police_report"] = df["police_report"]
    out["witnesses"] = df["witnesses"]
    out["provider_risk_score"] = df["provider_risk_score"]
    out["vehicle_age"] = df["vehicle_age"]
    out["policy_type_code"] = df["policy_type"].map(POLICY_TYPES).fillna(-1).astype(int)
    out["region_code"] = df["region"].map(REGIONS).fillna(-1).astype(int)
    return out[FEATURES]
