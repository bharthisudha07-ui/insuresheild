"""Loads trained artifacts and scores claims. Used by the API and the dashboard."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features import FEATURES, REASON_TEMPLATES, build_features

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


class Scorer:
    def __init__(self, model_dir: Path = MODEL_DIR):
        self.model = joblib.load(model_dir / "model.joblib")
        self.meta = json.loads((model_dir / "metadata.json").read_text())
        self.threshold = float(self.meta["threshold"])
        self.explainer = None
        try:
            import shap
            self.explainer = shap.TreeExplainer(self.model)
        except Exception:  # shap missing or model type unsupported
            pass

    def score(self, raw: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(build_features(raw))[:, 1]

    def risk_band(self, p: float) -> str:
        if p >= max(self.threshold * 1.5, 0.8):
            return "HIGH"
        return "REVIEW" if p >= self.threshold else "LOW"

    def reason_codes(self, raw: pd.DataFrame, k: int = 3) -> list[list[str]]:
        """Top-k plain-language reasons per claim, ranked by positive SHAP contribution."""
        if self.explainer is None:
            return [[] for _ in range(len(raw))]
        X = build_features(raw)
        sv = self.explainer.shap_values(X)
        if isinstance(sv, list):  # older shap: [class0, class1]
            sv = sv[1]
        out = []
        for i in range(len(X)):
            row = X.iloc[i]
            reasons = []
            for j in np.argsort(-sv[i])[:k]:
                if sv[i][j] <= 0:
                    break
                feat = FEATURES[j]
                reasons.append(REASON_TEMPLATES[feat].format(**row.to_dict()))
            out.append(reasons)
        return out
