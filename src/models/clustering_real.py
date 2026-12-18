"""Application des baselines (seuil de volatilité et K-means sur fenêtres
glissantes) aux données réelles Fama-French + FRED.

Aucune fuite de données :
  - Fenêtres glissantes strictement arrière (trailing, `window=21` jours).
  - Seuil de volatilité : quantiles estimés sur TRAIN uniquement.
  - K-means (k = 2, 3, 4) : TRAIN = modèle estimé sur le train ; VALIDATION
    et TEST = ré-estimation walk-forward sur le passé (fenêtre et fréquence
    choisies sur la validation par model_selection.py), clusters triés par
    volatilité réalisée du lendemain.
  - Sorties sauvegardées au format commun dans `models/clustering/`.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Clustering import (
    fit_sorted_kmeans,
    rolling_features,
    volatility_threshold,
    walk_forward_kmeans,
)
from src.models.Common import ROOT, load_model_selection, regime_durations, to_regime_frame

SPLITS_DIR = ROOT / "data" / "processed" / "splits"
OUT_DIR = ROOT / "models" / "clustering"

# Variation quotidienne de la pente plutôt que son niveau : sur 21 jours, sa
# moyenne mesure le mouvement de la pente et son écart-type sa volatilité.
# Le niveau, qui dérive sur des décennies, décalait les régimes du test.
COLUMNS = ["Mkt-RF", "SMB", "HML", "Slope_Chg_1d"]
VOL_COL = "Mkt-RF_std"
K_MODELS = (2, 3, 4)


def save(tag: str, frames: dict[str, pd.DataFrame]) -> None:
    for split, frame in frames.items():
        frame.to_csv(OUT_DIR / f"{split}_regimes_{tag}.csv")
    print(
        f"{tag:14s} | durées moy. train={regime_durations(frames['train']['regime'])} "
        f"| val={regime_durations(frames['validation']['regime'])} "
        f"| test={regime_durations(frames['test']['regime'])}"
    )


def main(window: int = 21, n_regimes_thr: int = 3) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    raw = {
        s: pd.read_csv(SPLITS_DIR / f"{s}_raw.csv", index_col=0, parse_dates=True)
        for s in ("train", "validation", "test")
    }
    full = pd.concat(raw.values()).sort_index()
    full["Slope_Chg_1d"] = full["Yield_Slope"].diff()
    feats_all = rolling_features(full, COLUMNS, window=window)
    returns = full["Mkt-RF"].reindex(feats_all.index).to_numpy()

    idx = {
        "train": feats_all.index[feats_all.index <= raw["train"].index[-1]],
        "validation": feats_all.index[(feats_all.index >= raw["validation"].index[0])
                                      & (feats_all.index <= raw["validation"].index[-1])],
        "test": feats_all.index[feats_all.index >= raw["test"].index[0]],
    }
    n_train = len(idx["train"])

    # 1. Seuil de volatilité (calibré sur train)
    thr = {s: volatility_threshold(feats_all.loc[idx["train"], VOL_COL], feats_all.loc[i, VOL_COL],
                                   n_regimes=n_regimes_thr) for s, i in idx.items()}
    save(f"volthresh_{n_regimes_thr}", thr)

    # 2. K-means : train figé, puis walk-forward
    chosen = load_model_selection("KMEANS")
    refit = chosen.get("refit_every", 126)
    win = chosen.get("window")
    print(f"K-means : fenêtre {'expansive' if win is None else f'glissante {win} j'}, "
          f"ré-estimation tous les {refit} jours ; k retenu sur la validation : {chosen.get('k', '-')}")
    for k in K_MODELS:
        scaler, km, rank = fit_sorted_kmeans(feats_all.loc[idx["train"]], returns[:n_train], k)
        labels = walk_forward_kmeans(feats_all, returns, k, n_train, refit, win)
        labels[:n_train] = rank[km.labels_]
        frames = {s: to_regime_frame(np.eye(k)[labels[feats_all.index.get_indexer(i)]], i)
                  for s, i in idx.items()}
        save(f"kmeans_{k}", frames)

    print(f"\nSorties clustering sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    main()
