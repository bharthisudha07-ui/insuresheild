"""Train baselines + XGBoost, pick a cost-sensitive threshold, save artifacts.

Run:  python -m src.train            (add --tune for Optuna search)
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
DATA, MODELS = ROOT / "data", ROOT / "models"
SEED = 42
REVIEW_COST = 150.0   # cost (USD) of an adjuster reviewing one flagged claim
MAX_FPR = 0.05        # business constraint: false positive rate < 5%
SELECT_FPR = 0.045    # pick the threshold with a safety margin below the constraint


def make_xgb(scale_pos_weight, params=None):
    p = dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
             colsample_bytree=0.8, min_child_weight=2)
    p.update(params or {})
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(**p, scale_pos_weight=scale_pos_weight, eval_metric="aucpr",
                             n_jobs=-1, random_state=SEED), "xgboost"
    except ImportError:
        warnings.warn("xgboost not installed - falling back to HistGradientBoosting")
        return HistGradientBoostingClassifier(max_depth=p["max_depth"], learning_rate=p["learning_rate"],
                                              max_iter=300, random_state=SEED), "hist_gb_fallback"


def tune_xgb(X, y, spw, trials=25):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    cv = StratifiedKFold(3, shuffle=True, random_state=SEED)

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 150, 600),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            min_child_weight=trial.suggest_int("min_child_weight", 1, 10),
        )
        model, _ = make_xgb(spw, params)
        return cross_val_score(model, X, y, cv=cv, scoring="average_precision").mean()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=trials)
    print(f"Best CV PR-AUC {study.best_value:.4f} with {study.best_params}")
    return study.best_params


def recall_at_fpr(y, p, max_fpr=MAX_FPR):
    fpr, tpr, _ = roc_curve(y, p)
    return float(tpr[fpr <= max_fpr].max())


def pick_threshold(y, p, amounts):
    """Cheapest threshold (missed-fraud payouts + review cost) with FPR <= SELECT_FPR."""
    y, p, amounts = np.asarray(y), np.asarray(p), np.asarray(amounts)
    neg = (y == 0).sum()
    best = None
    for t in np.unique(np.round(np.quantile(p, np.linspace(0.5, 0.9999, 400)), 6)):
        flagged = p >= t
        fpr = (flagged & (y == 0)).sum() / neg
        if fpr > SELECT_FPR:
            continue
        cost = amounts[(~flagged) & (y == 1)].sum() + REVIEW_COST * flagged.sum()
        if best is None or cost < best[1]:
            best = (float(t), float(cost))
    return best[0] if best else 0.5


def evaluate(y, p, t, amounts):
    y, p, amounts = np.asarray(y), np.asarray(p), np.asarray(amounts)
    flagged = p >= t
    tp, fp = (flagged & (y == 1)).sum(), (flagged & (y == 0)).sum()
    fn, tn = ((~flagged) & (y == 1)).sum(), ((~flagged) & (y == 0)).sum()
    return {
        "roc_auc": round(float(roc_auc_score(y, p)), 4),
        "pr_auc": round(float(average_precision_score(y, p)), 4),
        "threshold": round(float(t), 4),
        "recall": round(float(tp / max(tp + fn, 1)), 4),
        "precision": round(float(tp / max(tp + fp, 1)), 4),
        "false_positive_rate": round(float(fp / max(fp + tn, 1)), 4),
        "claims_flagged": int(flagged.sum()),
        "fraud_payout_missed_usd": round(float(amounts[(~flagged) & (y == 1)].sum()), 2),
        "fraud_payout_caught_usd": round(float(amounts[flagged & (y == 1)].sum()), 2),
    }


def main(tune: bool, trials: int):
    df = pd.read_csv(DATA / "claims.csv")
    train_val, test = train_test_split(df, test_size=0.2, stratify=df.is_fraud, random_state=SEED)
    train, val = train_test_split(train_val, test_size=0.25, stratify=train_val.is_fraud, random_state=SEED)
    X_tr, y_tr = build_features(train), train.is_fraud.values
    X_va, y_va = build_features(val), val.is_fraud.values
    X_te, y_te = build_features(test), test.is_fraud.values
    spw = float((y_tr == 0).sum() / max((y_tr == 1).sum(), 1))
    print(f"train={len(train)} val={len(val)} test={len(test)} | fraud rate={y_tr.mean():.2%} | scale_pos_weight={spw:.1f}")

    # --- baselines (class-weighted; swap in SMOTE from imbalanced-learn if you want to compare) ---
    baselines = {
        "logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
    }
    results = {}
    for name, m in baselines.items():
        m.fit(X_tr, y_tr)
        p = m.predict_proba(X_te)[:, 1]
        results[name] = {"roc_auc": round(float(roc_auc_score(y_te, p)), 4),
                         "pr_auc": round(float(average_precision_score(y_te, p)), 4),
                         "recall_at_5pct_fpr": round(recall_at_fpr(y_te, p), 4)}

    # --- main model ---
    params = tune_xgb(X_tr, y_tr, spw, trials) if tune else None
    model, kind = make_xgb(spw, params)
    if kind == "xgboost":
        model.fit(X_tr, y_tr)
    else:
        model.fit(X_tr, y_tr, sample_weight=np.where(y_tr == 1, spw, 1.0))

    t = pick_threshold(y_va, model.predict_proba(X_va)[:, 1], val.claim_amount.values)
    p_te = model.predict_proba(X_te)[:, 1]
    final = evaluate(y_te, p_te, t, test.claim_amount.values)
    final["recall_at_5pct_fpr"] = round(recall_at_fpr(y_te, p_te), 4)
    results[kind] = final

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "model.joblib")
    meta = {"model_type": kind, "threshold": t, "features": FEATURES,
            "review_cost_usd": REVIEW_COST, "max_fpr": MAX_FPR}
    (MODELS / "metadata.json").write_text(json.dumps(meta, indent=2))
    (MODELS / "metrics.json").write_text(json.dumps(results, indent=2))
    train.sample(min(5000, len(train)), random_state=SEED).to_csv(DATA / "reference.csv", index=False)
    test.to_csv(DATA / "holdout_claims.csv", index=False)

    print("\n=== Test-set results ===")
    print(json.dumps(results, indent=2))
    ok = final["recall"] > 0.80 and final["false_positive_rate"] < 0.05
    print(f"\nTargets (recall > 80%, FPR < 5%): {'MET' if ok else 'NOT MET - tune or adjust features'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true", help="Optuna hyperparameter search")
    ap.add_argument("--trials", type=int, default=25)
    a = ap.parse_args()
    main(a.tune, a.trials)
