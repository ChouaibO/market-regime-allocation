"""Métriques internes de clustering (cours, p. 266 et 271-277).

- Silhouette : cohésion contre séparation, entre -1 et 1, à maximiser.
  Deux moyennes : celle de scikit-learn (sur tous les points) et celle du
  cours, S = (1/K) Σ_k S_k (moyenne des silhouettes moyennes des groupes).
- Davies–Bouldin : à minimiser (0 = parfait).
- Calinski–Harabasz : à maximiser, mais il favorise les k élevés (cours).
- Inertie W_k (somme des carrés intra-groupes) : règle du coude.

Les métriques se calculent dans l'espace des variables normalisées propre à
chaque modèle : elles comparent les valeurs de k d'un même modèle, pas les
modèles entre eux.
"""

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
)


def within_cluster_ss(Z: np.ndarray, labels: np.ndarray) -> float:
    """W_k = Σ_i Σ_{x ∈ C_i} ||x - c_i||^2."""
    total = 0.0
    for c in np.unique(labels):
        pts = Z[labels == c]
        total += float(((pts - pts.mean(axis=0)) ** 2).sum())
    return total


def internal_metrics(Z: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    Z = np.asarray(Z, dtype=float)
    labels = np.asarray(labels)
    present = np.unique(labels)
    out = {"n_clusters_present": int(len(present)), "inertia": within_cluster_ss(Z, labels)}
    if len(present) < 2 or len(present) >= len(Z):
        out.update(silhouette=np.nan, silhouette_course=np.nan,
                   davies_bouldin=np.nan, calinski_harabasz=np.nan)
        return out
    s = silhouette_samples(Z, labels)
    out["silhouette"] = float(s.mean())
    out["silhouette_course"] = float(np.mean([s[labels == c].mean() for c in present]))
    out["davies_bouldin"] = float(davies_bouldin_score(Z, labels))
    out["calinski_harabasz"] = float(calinski_harabasz_score(Z, labels))
    return out
