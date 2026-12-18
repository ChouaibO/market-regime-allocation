"""Détection d'anomalies par distribution gaussienne multivariée (cours, p. 311-314).

Algorithme du cours appliqué aux crises :
  1. standardiser les variables (scaler ajusté sur le TRAIN) ;
  2. estimer mu et Sigma sur le TRAIN (estimateurs du maximum de vraisemblance) ;
  3. calculer la densité p(x) de chaque jour ;
  4. jour « anomalie » (crise) si p(x) <= epsilon ; epsilon est choisi sur la
     VALIDATION pour maximiser le F1 face aux fenêtres de crise connues ;
  5. évaluer par précision, rappel et F1 (src/evaluation/).

C'est un baseline à un seul « régime normal » : contrairement au GMM, il ne
cherche pas plusieurs groupes, il repère les jours éloignés du centre.
Sorties au format commun (2 régimes : 0 = normal, 1 = anomalie) dans
models/anomaly/, plus la log-densité de chaque jour.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import HMM_FEATURES as FEATURES
from src.evaluation.crisis import best_f1_threshold, classification_scores, crisis_labels
from src.models.Common import ROOT, regime_durations, to_regime_frame

DATA_DIR = ROOT / "data" / "processed" / "gmm"
OUT_DIR = ROOT / "models" / "anomaly"
SPLITS = ("train", "validation", "test")


class GaussianAnomalyDetector:
    """Densité gaussienne multivariée estimée sur les données d'entraînement."""

    def fit(self, X: pd.DataFrame) -> "GaussianAnomalyDetector":
        self.scaler_ = StandardScaler().fit(X)
        Z = self.scaler_.transform(X)
        self.mu_ = Z.mean(axis=0)
        self.sigma_ = np.cov(Z, rowvar=False, bias=True)  # 1/n, comme le cours
        return self

    def log_density(self, X: pd.DataFrame) -> pd.Series:
        Z = self.scaler_.transform(X)
        logp = multivariate_normal.logpdf(Z, mean=self.mu_, cov=self.sigma_)
        return pd.Series(logp, index=X.index, name="log_density")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        s: pd.read_csv(DATA_DIR / f"{s}_features.csv", index_col=0, parse_dates=True)[FEATURES].sort_index()
        for s in SPLITS
    }
    detector = GaussianAnomalyDetector().fit(data["train"])
    logp = {s: detector.log_density(df) for s, df in data.items()}

    # Seuil choisi sur la VALIDATION : score d'anomalie = -log p(x)
    y_val = crisis_labels(logp["validation"].index, "validation")
    threshold, f1_val = best_f1_threshold(y_val, -logp["validation"])
    log_eps = -threshold

    rows = []
    for s in SPLITS:
        flagged = (logp[s] <= log_eps).astype(int)
        frame = to_regime_frame(np.eye(2)[flagged.to_numpy()], logp[s].index)
        frame.to_csv(OUT_DIR / f"{s}_regimes_anomaly_2.csv")
        metrics = classification_scores(crisis_labels(logp[s].index, s), -logp[s], flagged)
        rows.append({"split": s, **metrics, "avg_duration": regime_durations(flagged)})

    pd.concat(logp.values()).sort_index().to_csv(OUT_DIR / "log_density.csv")
    (OUT_DIR / "threshold.json").write_text(
        json.dumps(
            {
                "log_epsilon": round(float(log_eps), 4),
                "chosen_on": "validation (F1 maximal face aux fenêtres de crise)",
                "validation_f1": round(float(f1_val), 4),
                "features": FEATURES,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    report = pd.DataFrame(rows)
    print(f"=== Anomalies gaussiennes : log(epsilon) = {log_eps:.3f} (choisi sur la validation) ===")
    print(report.round(3).to_string(index=False))
    print(f"\nSorties sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    main()
