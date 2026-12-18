"""Utilitaires communs aux modèles de régimes (HMM, clustering, GMM, PELT...).

Format de sortie commun de tous les modèles :
    DataFrame indexé par date, colonnes : regime, proba_0, ..., proba_{k-1}
    Régimes triés par volatilité réalisée croissante (voir realized_vol_order) :
    0 = calme, k-1 = crise.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
SYNTH_FILE = ROOT / "data" / "synthetic" / "synthetic_market_data.csv"
MODEL_SELECTION_FILE = ROOT / "models" / "model_selection.json"


def load_model_selection(family: str) -> dict:
    """Hyperparamètres choisis sur la validation par model_selection.py
    (k, window, refit_every ou pen) ; dictionnaire vide si absent."""
    if not MODEL_SELECTION_FILE.exists():
        return {}
    return json.loads(MODEL_SELECTION_FILE.read_text(encoding="utf-8")).get(family, {})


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


def realized_vol_order(proba, returns):
    """Ordre des états par volatilité réalisée croissante.

    La volatilité de l'état j est l'écart-type du rendement du LENDEMAIN
    r_{t+1}, pondéré par P(état j en t), sur la fenêtre d'estimation. C'est la
    quantité qui compte pour l'allocation (décision en t, rendement en t+1).
    Tous les modèles utilisent ce critère : « 0 = calme, k-1 = crise » signifie
    la même chose partout. Il est appliqué à chaque (ré-)estimation, sur le
    passé uniquement ; hors échantillon, l'ordre n'est donc pas garanti.

    proba : (n, k) probabilités des états sur la fenêtre d'estimation.
    returns : (n,) rendements quotidiens alignés sur `proba`.
    Retourne `order` : order[0] est l'ancien indice de l'état le plus calme.
    """
    proba = np.asarray(proba, dtype=float)[:-1]
    r = np.asarray(returns, dtype=float)[1:]
    weight = proba.sum(axis=0)
    safe = np.maximum(weight, 1e-12)
    mean = (proba * r[:, None]).sum(axis=0) / safe
    var = (proba * (r[:, None] - mean) ** 2).sum(axis=0) / safe
    var = np.where(weight > 1e-8, var, np.inf)  # état vide : en dernier
    return np.argsort(var, kind="stable")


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