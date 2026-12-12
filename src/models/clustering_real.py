"""Application des baselines (seuil de volatilité et K-means sur fenêtres
glissantes) aux données réelles Fama-French + FRED.

Aucune fuite de données :
  - Fenêtres glissantes strictement arrière (trailing, `window=21` jours).
  - Seuils quantiles, normalisation et centres K-means estimés sur TRAIN uniquement.
  - Sorties sauvegardées au format commun dans `models/clustering/`.
"""

import sys
from pathlib import Path

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Clustering import (
    kmeans_regimes,
    rolling_features,
    volatility_threshold,
)
from src.models.Common import ROOT, regime_durations

SPLITS_DIR = ROOT / "data" / "processed" / "splits"
OUT_DIR = ROOT / "models" / "clustering"

COLUMNS = ["Mkt-RF", "SMB", "HML", "Yield_Slope"]
VOL_COL = "Mkt-RF_std"


def main(window: int = 21, n_regimes: int = 3) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = pd.read_csv(SPLITS_DIR / "train_raw.csv", index_col=0, parse_dates=True)
    val_raw = pd.read_csv(SPLITS_DIR / "validation_raw.csv", index_col=0, parse_dates=True)
    test_raw = pd.read_csv(SPLITS_DIR / "test_raw.csv", index_col=0, parse_dates=True)

    full = pd.concat([train_raw, val_raw, test_raw]).sort_index()
    feats_all = rolling_features(full, COLUMNS, window=window)

    feats_train = feats_all.loc[feats_all.index <= train_raw.index[-1]]
    feats_val = feats_all.loc[(feats_all.index >= val_raw.index[0]) & (feats_all.index <= val_raw.index[-1])]
    feats_test = feats_all.loc[feats_all.index >= test_raw.index[0]]

    # 1. Baseline Seuil de volatilité (calibré sur train)
    thr_train = volatility_threshold(feats_train[VOL_COL], feats_train[VOL_COL], n_regimes=n_regimes)
    thr_val = volatility_threshold(feats_train[VOL_COL], feats_val[VOL_COL], n_regimes=n_regimes)
    thr_test = volatility_threshold(feats_train[VOL_COL], feats_test[VOL_COL], n_regimes=n_regimes)

    # 2. Baseline K-means sur fenêtres glissantes (calibré sur train)
    km_train = kmeans_regimes(feats_train, feats_train, VOL_COL, n_regimes=n_regimes)
    km_val = kmeans_regimes(feats_train, feats_val, VOL_COL, n_regimes=n_regimes)
    km_test = kmeans_regimes(feats_train, feats_test, VOL_COL, n_regimes=n_regimes)

    for tag, tr, va, te in [
        (f"volthresh_{n_regimes}", thr_train, thr_val, thr_test),
        (f"kmeans_{n_regimes}", km_train, km_val, km_test),
    ]:
        tr.to_csv(OUT_DIR / f"train_regimes_{tag}.csv")
        va.to_csv(OUT_DIR / f"validation_regimes_{tag}.csv")
        te.to_csv(OUT_DIR / f"test_regimes_{tag}.csv")
        print(
            f"{tag:14s} | durées moy. train={regime_durations(tr['regime'])} "
            f"| val={regime_durations(va['regime'])} "
            f"| test={regime_durations(te['regime'])}"
        )

    print(f"\nSorties clustering sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    main()
