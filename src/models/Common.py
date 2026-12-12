"""Utilitaires communs aux modèles de régimes (HMM, clustering, GMM, PELT...).

Format de sortie commun de tous les modèles :
    DataFrame indexé par date, colonnes : regime, proba_0, ..., proba_{k-1}
    Régimes triés par volatilité croissante : 0 = calme, k-1 = crise.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
SYNTH_FILE = ROOT / "data" / "synthetic" / "synthetic_market_data.csv"


# ------------------------------------------------------------------
# Données
# ------------------------------------------------------------------
def load_synthetic(path=SYNTH_FILE):
    """Charge les données synthétiques et leur donne un index de dates
    (jours ouvrés fictifs) pour respecter le format commun."""
    df = pd.read_csv(path)
    df.index = pd.bdate_range("2000-01-03", periods=len(df), name="Date")
    return df


def chronological_split(df, train_frac=0.70):
    """Découpage dans l'ordre du temps (jamais aléatoire)."""
    n_train = int(len(df) * train_frac)
    return df.iloc[:n_train], df.iloc[n_train:]


# ------------------------------------------------------------------
# Format de sortie commun
# ------------------------------------------------------------------
def to_regime_frame(proba, index):
    """proba : tableau (n, k) -> DataFrame au format commun."""
    proba = np.asarray(proba)
    out = pd.DataFrame(
        proba, index=index, columns=[f"proba_{j}" for j in range(proba.shape[1])]
    )
    out.insert(0, "regime", proba.argmax(axis=1))
    return out


# ------------------------------------------------------------------
# Évaluation (valable uniquement sur données synthétiques)
# ------------------------------------------------------------------
def evaluate_detection(y_true, y_pred):
    """ARI et précision après appariement optimal des étiquettes
    (les numéros de régimes sont arbitraires : on cherche la meilleure
    correspondance)."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    ari = adjusted_rand_score(y_true, y_pred)

    cm = confusion_matrix(y_true, y_pred)
    rows, cols = linear_sum_assignment(-cm)
    accuracy = cm[rows, cols].sum() / len(y_true)
    return {"ARI": round(float(ari), 4), "accuracy": round(float(accuracy), 4)}


def regime_durations(regime):
    """Durée moyenne (en jours) des épisodes de chaque régime.
    Des durées de 1-2 jours signalent des régimes inutilisables."""
    regime = pd.Series(np.asarray(regime))
    groups = (regime != regime.shift()).cumsum()
    episodes = regime.groupby(groups).agg(["first", "size"])
    return episodes.groupby("first")["size"].mean().round(1).to_dict()