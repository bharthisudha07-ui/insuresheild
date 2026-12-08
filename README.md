# 🛡️ InsureShield - Insurance Claims Fraud Intelligence & Explainable Risk Scoring

An end-to-end ML system that scores insurance claims for fraud risk in real time, explains every
flag in plain language, and gives adjusters a review queue ranked by **fraud risk x claim amount**.
Built as the insurance-claims variant of the *SentinelGuard* fraud-detection project. 

## Business problem
A mid-sized insurer handles ~20,000 claims a month; roughly 2-3% are fraudulent (staged accidents,
inflated repair bills, duplicate claims). Manual review is slow and rule-based checks flag too many
honest customers. InsureShield:

- scores each claim in **< 100 ms**
- explains each flag with **SHAP-based reason codes** (audit / compliance friendly)
- balances missed fraud against review workload via **cost-sensitive threshold tuning**
- ranks flagged claims for adjusters by **risk x payout**
- monitors **data drift** to signal when to retrain

| Target | Goal |
|---|---|
| Fraud recall | > 80% |
| False positive rate | < 5% |
| Inference latency | < 100 ms |

## Architecture
```
claims.csv -> features.py -> train.py (LogReg / RandomForest baselines + XGBoost, Optuna, threshold tuning)
                                 |
                          models/ (model.joblib, metadata.json, metrics.json)
                                 |
              +------------------+------------------+
        api/main.py (FastAPI)           app/dashboard.py (Streamlit)
        POST /score, GET /health        adjuster queue, claim scoring, metrics
                                 |
                monitoring/drift_report.py (PSI + optional Evidently)
```

## Quick start
```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.generate_data --n 20000     # synthetic claims -> data/claims.csv
python -m src.train                       # add --tune for Optuna search
python -m pytest -q                                 # tests

uvicorn api.main:app --reload             # API docs at http://localhost:8000/docs
streamlit run app/dashboard.py            # dashboard at http://localhost:8501
python -m monitoring.drift_report         # drift check
```

Example request:
```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{
  "policy_type":"auto","region":"north","policy_age_days":30,"claimant_age":34,
  "prior_claims_12m":3,"days_to_file":1,"incident_hour":2,"police_report":0,
  "witnesses":0,"provider_risk_score":0.8,"vehicle_age":6,"annual_premium":1100,"claim_amount":14500}'
```

## Docker
```bash
docker build -t insureshield .
docker run -p 8000:8000 insureshield
```

## Modeling approach
1. **Imbalance:** ~2.5% fraud, handled with class weighting / `scale_pos_weight` (SMOTE from `imbalanced-learn` can be swapped in as a comparison).
2. **Models:** Logistic Regression and Random Forest baselines, then tuned XGBoost.
3. **Cost-sensitive threshold:** chosen on a validation set to minimise `missed-fraud payouts + $150 review cost per flagged claim`, subject to FPR below 5%.
4. **Explainability:** SHAP `TreeExplainer` -> top contributing features -> readable reason codes (e.g. "Policy is only 20 days old").
5. **Evaluation:** stratified 60/20/20 train/validation/test split; PR-AUC, ROC-AUC, recall at 5% FPR and dollars of fraud caught/missed.

## Results
Fill this in after running `python -m src.train` (values are in `models/metrics.json`):

| Model | ROC-AUC | PR-AUC | Recall @ 5% FPR |
|---|---|---|---|
| Logistic Regression | 0.9745 | 0.7675 | 0.86 |
| Random Forest | 0.9826 | 0.7884 | 0.88 |
| XGBoost | 0.9792 | 0.8045 | 0.86 |

**Final XGBoost model (cost-optimised threshold):** 84% recall, 39.6% precision, 3.3% false positive rate. On the 4,000-claim test set it flagged 212 claims, caught about $1.02M in fraudulent payouts and missed about $148K.

*Results are on synthetic data. They show the pipeline works end to end, not real-world fraud performance.*

## Data
The repo ships a **synthetic** claims generator (`src/generate_data.py`) so it runs with zero setup.
To use a real dataset (e.g. Kaggle "Vehicle Insurance Claim Fraud Detection"), save it as
`data/claims.csv` with the columns listed in `RAW_COLUMNS` in `src/features.py` (rename or derive
columns as needed) and an `is_fraud` label. Results on synthetic data demonstrate the pipeline,
not real-world fraud performance - report real-data numbers if you switch.

## AWS free-tier deployment (Week 4)
- Model artifacts -> S3; API container -> EC2 t2.micro (or Lambda + API Gateway)
- Logs/metrics -> CloudWatch; schedule `monitoring/drift_report.py` and retrain on drift

## Roadmap
- Isolation Forest / Autoencoder for unlabeled anomalies
- Graph features to detect fraud rings (shared providers, addresses, phones)
- Online learning with River; Prometheus + Grafana metrics
