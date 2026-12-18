"""Baselines simples de détection de régimes.

1) Seuil sur la volatilité réalisée (la plus simple des baselines)
2) K-means sur fenêtres glissantes (moyenne + écart-type)

Aucune fuite de données : les fenêtres sont « trailing » (uniquement le passé),
la normalisation et les seuils/centres sont estimés sur le TRAIN seulement.
Format de sortie commun : regime + proba_0..k-1, régimes triés par volatilité.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Common import (
    chronological_split,
    evaluate_detection,
    load_synthetic,
    realized_vol_order,
    regime_durations,
    to_regime_frame,
)


# ------------------------------------------------------------------
# Variables : statistiques sur fenêtre glissante (passé uniquement)
# ------------------------------------------------------------------
def rolling_features(df, columns, window=21):
    """Pour chaque colonne : moyenne et écart-type sur les `window` derniers
    jours (fenêtre arrière). Les premières lignes (NaN) sont supprimées."""
    feats = {}
    for col in columns:
        roll = df[col].rolling(window)
        feats[f"{col}_mean"] = roll.mean()
        feats[f"{col}_std"] = roll.std()
    return pd.DataFrame(feats).dropna()


# ------------------------------------------------------------------
# Baseline 1 : seuil de volatilité
# ------------------------------------------------------------------
def volatility_threshold(train_vol, all_vol, n_regimes=3):
    """Régime = tranche de volatilité. Les seuils sont les quantiles de la
    volatilité du TRAIN (ex. 3 régimes : tiers inférieur / médian / supérieur)."""
    qs = np.linspace(0, 1, n_regimes + 1)[1:-1]
    cuts = np.quantile(train_vol, qs)
    regime = np.searchsorted(cuts, all_vol.values)  # 0 = calme ... k-1 = forte vol
    proba = np.eye(n_regimes)[regime]               # affectation dure (one-hot)
    return to_regime_frame(proba, all_vol.index)


# ------------------------------------------------------------------
# Baseline 2 : K-means sur fenêtres glissantes
# ------------------------------------------------------------------
def kmeans_regimes(feats_train, feats_all, vol_col, n_regimes=3, seed=42):
    """K-means ajusté sur le train. Clusters triés par volatilité moyenne
    (colonne `vol_col`) pour avoir 0 = calme, k-1 = crise.
    K-means ne donne pas de probabilités : affectation dure (one-hot)."""
    scaler = StandardScaler().fit(feats_train)
    km = KMeans(n_clusters=n_regimes, n_init=20, random_state=seed)
    km.fit(scaler.transform(feats_train))

    train_labels = km.labels_
    mean_vol = [feats_train[vol_col].values[train_labels == c].mean()
                for c in range(n_regimes)]
    rank = np.empty(n_regimes, dtype=int)
    rank[np.argsort(mean_vol)] = np.arange(n_regimes)   # cluster -> rang de vol

    labels = rank[km.predict(scaler.transform(feats_all))]
    proba = np.eye(n_regimes)[labels]
    return to_regime_frame(proba, feats_all.index)


def fit_sorted_kmeans(feats, returns, n_regimes=3, seed=42):
    """K-means (normalisation comprise) estimé sur `feats`, clusters triés par
    volatilité réalisée du lendemain (`realized_vol_order`).
    Retourne (scaler, km, rank) : rank[cluster] = numéro de régime."""
    scaler = StandardScaler().fit(feats)
    km = KMeans(n_clusters=n_regimes, n_init=10, random_state=seed)
    km.fit(scaler.transform(feats))
    order = realized_vol_order(np.eye(n_regimes)[km.labels_], returns)
    rank = np.empty(n_regimes, dtype=int)
    rank[order] = np.arange(n_regimes)
    return scaler, km, rank


def walk_forward_kmeans(feats, returns, n_regimes, initial_train, refit_every=126,
                        window=None, seed=42):
    """K-means ré-estimé tous les `refit_every` jours sur le passé strict :
    feats[:t0] (fenêtre expansive) ou feats[t0-window:t0] (glissante).
    Retourne les régimes (n,) ; -1 avant `initial_train`."""
    feats = pd.DataFrame(feats)
    returns = np.asarray(returns, dtype=float)
    n = len(feats)
    labels = np.full(n, -1, dtype=int)
    for t0 in range(initial_train, n, refit_every):
        t1 = min(t0 + refit_every, n)
        start = 0 if window is None else max(0, t0 - window)
        scaler, km, rank = fit_sorted_kmeans(feats.iloc[start:t0], returns[start:t0], n_regimes, seed)
        labels[t0:t1] = rank[km.predict(scaler.transform(feats.iloc[t0:t1]))]
    return labels


# ------------------------------------------------------------------
# Démonstration sur données synthétiques
# ------------------------------------------------------------------
def main(window=21, n_regimes=3):
    df = load_synthetic()
    train, test = chronological_split(df)
    columns = ["Market_Return", "Volatility_Factor"]

    # Fenêtres calculées sur la série entière (fenêtre arrière : causal),
    # puis découpées avec le même point de coupure que le train/test.
    feats_all = rolling_features(df, columns, window)
    feats_train = feats_all[feats_all.index < test.index[0]]
    feats_test = feats_all[feats_all.index >= test.index[0]]
    y_test = df.loc[feats_test.index, "True_Regime"].values

    vol_col = "Market_Return_std"

    res_thr = volatility_threshold(feats_train[vol_col], feats_test[vol_col], n_regimes)
    res_km = kmeans_regimes(feats_train, feats_test, vol_col, n_regimes)

    print(f"=== Baselines (fenêtre {window} jours, {n_regimes} régimes) - TEST ===")
    for name, res in [("Seuil de volatilité", res_thr), ("K-means fenêtres  ", res_km)]:
        print(name, evaluate_detection(y_test, res["regime"]),
              "durées moy.:", regime_durations(res["regime"]))


if __name__ == "__main__":
    main()