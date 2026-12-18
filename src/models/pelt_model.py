"""Détection causale de ruptures (algorithme PELT, bibliothèque `ruptures`).

Principe anti-fuite :
  - À chaque date t (avec pas de ré-actualisation `step` jours), PELT est
    exécuté uniquement sur une fenêtre glissante arrière [t - window + 1, t].
  - On extrait la volatilité du segment courant (depuis la dernière rupture
    détectée jusqu'à t).
  - La classification du segment en k régimes (0 = calme .. k-1 = crise) est
    calibrée exclusivement sur le TRAIN (K-means 1D sur les volatilités de
    segments du train, triées par ordre croissant).
  - Validé d'abord sur données synthétiques (ARI, accuracy), puis appliqué aux
    données réelles (train / validation / test).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import ruptures as rpt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import HMM_FEATURES as FEATURES
from src.models.Common import (
    ROOT,
    load_model_selection,
    chronological_split,
    evaluate_detection,
    load_synthetic,
    regime_durations,
    to_regime_frame,
)

DATA_DIR = ROOT / "data" / "processed" / "gmm"
OUT_DIR = ROOT / "models" / "pelt"


def causal_pelt_segment_volatility(
    Z: np.ndarray,
    ret_series: np.ndarray,
    window: int = 252,
    pen: float = 4.0,
    min_size: int = 21,
    jump: int = 5,
    step: int = 5,
) -> tuple[np.ndarray, list[int]]:
    """Détecte causalement les ruptures sur fenêtre glissante arrière et retourne
    la volatilité du segment courant à chaque date t, ainsi que la liste des
    dernières dates de rupture détectées."""
    n = len(Z)
    seg_vol = np.empty(n, dtype=float)
    last_bkp = 0
    detected_bkps: list[int] = []

    for t in range(n):
        if t >= min_size and (t % step == 0 or t == min_size):
            w_start = max(0, t - window + 1)
            Z_win = Z[w_start : t + 1]
            if len(Z_win) >= 2 * min_size:
                bkps = rpt.Pelt(model="rbf", min_size=min_size, jump=jump).fit(Z_win).predict(pen=pen)
                if len(bkps) >= 2:
                    candidate = w_start + int(bkps[-2])
                    if candidate > last_bkp:
                        last_bkp = candidate
                        detected_bkps.append(last_bkp)
                elif last_bkp < w_start:
                    last_bkp = w_start

        seg_len = t - last_bkp + 1
        if seg_len >= 5:
            vol_t = float(np.std(ret_series[last_bkp : t + 1], ddof=1))
        else:
            lb = max(0, t - min_size + 1)
            vol_t = float(np.std(ret_series[lb : t + 1], ddof=1)) if t > lb else 0.0
        seg_vol[t] = vol_t

    return seg_vol, detected_bkps


def classify_segment_volatilities(
    train_seg_vol: np.ndarray,
    all_seg_vol: np.ndarray,
    n_regimes: int = 3,
    seed: int = 42,
) -> np.ndarray:
    """Calibre un K-means 1D sur les volatilités de segments du TRAIN uniquement,
    trie les centroïdes par volatilité croissante (0 = calme, k-1 = crise),
    et étiquette toute la série."""
    km = KMeans(n_clusters=n_regimes, n_init=20, random_state=seed)
    km.fit(train_seg_vol.reshape(-1, 1))
    order = np.argsort(km.cluster_centers_.ravel())
    rank = np.empty(n_regimes, dtype=int)
    rank[order] = np.arange(n_regimes)
    return rank[km.predict(all_seg_vol.reshape(-1, 1))]


def run_synthetic_validation(pen: float = 1.5) -> None:
    """Valide PELT causal sur la série synthétique (ARI & accuracy sur TEST)."""
    df = load_synthetic()
    train, test = chronological_split(df)
    cols = ["Market_Return", "Volatility_Factor"]

    scaler = StandardScaler().fit(train[cols])
    Z_all = scaler.transform(df[cols])

    seg_vol, _ = causal_pelt_segment_volatility(
        Z_all,
        df["Market_Return"].to_numpy(dtype=float),
        window=252,
        pen=pen,
        min_size=15,
        jump=5,
        step=5,
    )
    n_train = len(train)
    labels = classify_segment_volatilities(seg_vol[:n_train], seg_vol, n_regimes=3)
    y_pred_test = labels[n_train:]
    y_true_test = test["True_Regime"].to_numpy()

    metrics = evaluate_detection(y_true_test, y_pred_test)
    print("=== PELT causal sur données SYNTHÉTIQUES (TEST) ===")
    print(f"pen={pen} | {metrics} | durées moy.: {regime_durations(y_pred_test)}")


def run_real_data(pen: float = 4.0, window: int = 252, step: int = 5, n_regimes: int = 3) -> None:
    """Applique PELT causal aux données réelles et sauvegarde au format commun."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(DATA_DIR / "train_features.csv", index_col=0, parse_dates=True)[FEATURES].sort_index()
    val = pd.read_csv(DATA_DIR / "validation_features.csv", index_col=0, parse_dates=True)[FEATURES].sort_index()
    test = pd.read_csv(DATA_DIR / "test_features.csv", index_col=0, parse_dates=True)[FEATURES].sort_index()

    full = pd.concat([train, val, test]).sort_index()
    scaler = StandardScaler().fit(train)
    Z_all = scaler.transform(full)

    seg_vol, bkps = causal_pelt_segment_volatility(
        Z_all,
        full["Mkt-RF"].to_numpy(dtype=float),
        window=window,
        pen=pen,
        min_size=21,
        jump=5,
        step=step,
    )

    n_train = len(train)
    n_val = len(val)
    labels = classify_segment_volatilities(seg_vol[:n_train], seg_vol, n_regimes=n_regimes)
    proba = np.eye(n_regimes, dtype=float)[labels]

    tr_frame = to_regime_frame(proba[:n_train], train.index)
    va_frame = to_regime_frame(proba[n_train : n_train + n_val], val.index)
    te_frame = to_regime_frame(proba[n_train + n_val :], test.index)

    tr_frame.to_csv(OUT_DIR / f"train_regimes_pelt_{n_regimes}.csv")
    va_frame.to_csv(OUT_DIR / f"validation_regimes_pelt_{n_regimes}.csv")
    te_frame.to_csv(OUT_DIR / f"test_regimes_pelt_{n_regimes}.csv")

    print("\n=== PELT causal sur données RÉELLES ===")
    print(f"pen={pen}, window={window}, step={step} | ruptures détectées={len(bkps)}")
    print("Durées moy. TRAIN      :", regime_durations(tr_frame["regime"]))
    print("Durées moy. VALIDATION :", regime_durations(va_frame["regime"]))
    print("Durées moy. TEST       :", regime_durations(te_frame["regime"]))
    print(f"Sorties PELT sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Détection causale de ruptures PELT.")
    parser.add_argument("--pen-synth", type=float, default=1.5)
    parser.add_argument("--pen-real", type=float, default=None,
                        help="Par défaut : pénalité choisie sur la validation (models/model_selection.json), sinon 4.0.")
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--step", type=int, default=5)
    args = parser.parse_args()

    run_synthetic_validation(pen=args.pen_synth)
    pen_real = args.pen_real or load_model_selection("PELT").get("pen", 4.0)
    run_real_data(pen=pen_real, window=args.window, step=args.step)
