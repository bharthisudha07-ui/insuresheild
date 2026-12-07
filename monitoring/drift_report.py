"""Data-drift check using Population Stability Index (PSI), with an optional Evidently HTML report.

Run:  python -m monitoring.drift_report                 # simulates drifted data
      python -m monitoring.drift_report --current data/new_claims.csv
PSI < 0.1 stable | 0.1-0.25 moderate shift | > 0.25 significant drift -> retrain
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]


def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def simulate_drift(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["claim_amount"] = d["claim_amount"] * 1.4              # inflation in claim sizes
    d["days_to_file"] = (d["days_to_file"] * 0.5).astype(int)  # claims filed faster
    return d


def main(current_path):
    ref = pd.read_csv(ROOT / "data" / "reference.csv")
    cur = pd.read_csv(current_path) if current_path else simulate_drift(pd.read_csv(ROOT / "data" / "holdout_claims.csv"))
    Xr, Xc = build_features(ref), build_features(cur)
    rows = [(f, psi(Xr[f].values, Xc[f].values)) for f in FEATURES]
    report = pd.DataFrame(rows, columns=["feature", "psi"]).sort_values("psi", ascending=False)
    report["status"] = np.where(report.psi > 0.25, "DRIFT", np.where(report.psi > 0.1, "watch", "ok"))
    print(report.to_string(index=False))
    if (report.psi > 0.25).any():
        print("\nALERT: significant drift detected - consider retraining (python -m src.train).")

    try:  # optional richer report
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset
        out = ROOT / "reports"
        out.mkdir(exist_ok=True)
        r = Report(metrics=[DataDriftPreset()])
        r.run(reference_data=Xr, current_data=Xc)
        r.save_html(str(out / "drift_report.html"))
        print(f"Evidently report saved to {out / 'drift_report.html'}")
    except Exception:
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", default=None)
    main(ap.parse_args().current)
