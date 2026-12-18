"""Détection des crises évaluée comme une classification binaire.

Vérité terrain : les jours compris dans des fenêtres de crise connues.
Score : `proba_{k-1}` (probabilité du régime le plus volatil) ou tout autre
score de stress (densité gaussienne, part du premier facteur de l'ACP...).
Décision : régime le plus volatil (argmax), ou score au-delà d'un seuil.

Les fenêtres sont fixées a priori, avant tout calcul ; elles sont datées
grossièrement, ce qui limite la précision maximale atteignable.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve

CRISIS_WINDOWS = {
    "train": [
        ("1987 Krach d'octobre", "1987-10-01", "1987-12-31"),
        ("2001 Attentats / bulle internet", "2001-09-01", "2001-10-31"),
        ("2002 Marché baissier", "2002-06-01", "2002-10-31"),
        ("2008 Crise financière", "2008-09-01", "2009-03-31"),
        ("2010 Flash crash / dette européenne", "2010-05-01", "2010-07-31"),
        ("2011 Dette américaine", "2011-08-01", "2011-10-31"),
    ],
    "validation": [
        ("2015-2016 Chine / pétrole", "2015-08-15", "2016-02-15"),
        ("T4 2018", "2018-10-01", "2018-12-31"),
    ],
    "test": [
        ("2020 Covid", "2020-02-20", "2020-04-30"),
        ("2022 Marché baissier", "2022-01-01", "2022-10-31"),
    ],
}


def crisis_labels(index: pd.DatetimeIndex, split: str | None = None) -> pd.Series:
    """1 pour les jours dans une fenêtre de crise (du split, ou de tous), 0 sinon."""
    splits = [split] if split else list(CRISIS_WINDOWS)
    y = pd.Series(0, index=index, name="crisis", dtype=int)
    for s in splits:
        for _, start, end in CRISIS_WINDOWS[s]:
            y.loc[start:end] = 1
    return y


def classification_scores(
    y_true: pd.Series, score: pd.Series | None, y_pred: pd.Series
) -> dict[str, float]:
    """Précision, rappel, F1 (décision binaire) et AUC (score continu)."""
    frame = pd.DataFrame({"y": y_true, "pred": y_pred})
    if score is not None:
        frame["score"] = score
    frame = frame.dropna()
    y = frame["y"].astype(int)
    pred = frame["pred"].astype(int)
    out = {
        "n_days": int(len(frame)),
        "crisis_days": int(y.sum()),
        "flagged_days": int(pred.sum()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    if score is not None and y.nunique() == 2:
        out["auc"] = float(roc_auc_score(y, frame["score"]))
    else:
        out["auc"] = np.nan
    return out


def roc_points(y_true: pd.Series, score: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame({"y": y_true, "score": score}).dropna()
    fpr, tpr, _ = roc_curve(frame["y"].astype(int), frame["score"])
    return fpr, tpr


def best_f1_threshold(y_true: pd.Series, score: pd.Series, n_grid: int = 200) -> tuple[float, float]:
    """Seuil sur `score` (alerte si score >= seuil) maximisant le F1.

    À n'utiliser que sur la validation (ou le train), jamais sur le test.
    """
    frame = pd.DataFrame({"y": y_true, "score": score}).dropna()
    grid = np.unique(np.quantile(frame["score"], np.linspace(0.5, 0.995, n_grid)))
    best_thr, best_f1 = float(grid[0]), -1.0
    for thr in grid:
        f1 = f1_score(frame["y"].astype(int), (frame["score"] >= thr).astype(int), zero_division=0)
        if f1 > best_f1:
            best_thr, best_f1 = float(thr), float(f1)
    return best_thr, best_f1
