
"""
Simulation de données synthétiques à changement de régime markovien.

La fonction simulate() génère une chaîne de Markov cachée à émissions
gaussiennes et retourne les observations ainsi que les vrais régimes.
"""

import numpy as np
import pandas as pd


# ==================================================
# PARAMÈTRES PAR DÉFAUT
# ==================================================

N = 5000
N_REGIMES = 3

TRANSITION_MATRIX = np.array([
    [0.96, 0.03, 0.01],
    [0.03, 0.94, 0.03],
    [0.02, 0.08, 0.90]
])

MEANS = np.array([
    [0.001, 0.0005],
    [-0.002, 0.001],
    [-0.005, -0.003]
])

COVARIANCES = np.array([
    [[0.005**2, 0], [0, 0.004**2]],
    [[0.015**2, 0], [0, 0.010**2]],
    [[0.035**2, 0], [0, 0.025**2]]
])

COLUMNS = ["Market_Return", "Volatility_Factor"]


def validate_parameters(
    n,
    transition_matrix,
    means,
    covariances,
    initial_state,
    columns
):
    """Vérifie la cohérence des paramètres de simulation."""

    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or n <= 0:
        raise ValueError("n doit être un entier strictement positif.")

    if not isinstance(initial_state, (int, np.integer)) or isinstance(initial_state, bool):
        raise ValueError("initial_state doit être un entier.")

    if not isinstance(columns, (list, tuple)) or len(columns) == 0:
        raise ValueError("columns doit contenir au moins un nom de variable.")

    if len(set(columns)) != len(columns):
        raise ValueError("Les noms de colonnes doivent être uniques.")

    if not all(isinstance(col, str) and col.strip() for col in columns):
        raise ValueError("Chaque nom de colonne doit être une chaîne non vide.")

    # Vérifier la dimension avant de lire shape[0] (sinon IndexError sur un scalaire)
    if transition_matrix.ndim != 2 or transition_matrix.shape[0] != transition_matrix.shape[1]:
        raise ValueError("transition_matrix doit être une matrice carrée.")

    k = transition_matrix.shape[0]

    if k == 0:
        raise ValueError("Il faut au moins un régime.")

    if means.ndim != 2 or means.shape[0] != k:
        raise ValueError("means doit avoir une ligne par régime.")

    d = means.shape[1]

    if d == 0 or len(columns) != d:
        raise ValueError("Le nombre de colonnes doit correspondre aux variables simulées.")

    if covariances.shape != (k, d, d):
        raise ValueError("covariances doit avoir la forme (K, d, d).")

    if not np.isfinite(transition_matrix).all():
        raise ValueError("La matrice de transition contient des valeurs non finies.")

    if not np.isfinite(means).all():
        raise ValueError("means contient des valeurs non finies.")

    if not np.isfinite(covariances).all():
        raise ValueError("covariances contient des valeurs non finies.")

    if (transition_matrix < 0).any() or (transition_matrix > 1).any():
        raise ValueError("Les probabilités de transition doivent être entre 0 et 1.")

    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError("Chaque ligne de transition_matrix doit sommer à 1.")

    for i, covariance in enumerate(covariances):
        if not np.allclose(covariance, covariance.T):
            raise ValueError(f"La covariance du régime {i} n'est pas symétrique.")

        if np.linalg.eigvalsh(covariance).min() <= 0:
            raise ValueError(f"La covariance du régime {i} doit être définie positive.")

    if not 0 <= initial_state < k:
        raise ValueError("initial_state ne correspond à aucun régime.")


def simulate(
    n=N,
    transition_matrix=TRANSITION_MATRIX,
    means=MEANS,
    covariances=COVARIANCES,
    seed=42,
    initial_state=0,
    columns=COLUMNS,
):
    """
    Simule une chaîne de Markov cachée à émissions gaussiennes.

    Retourne :
        series : DataFrame des observations simulées.
        true_regimes : tableau des vrais régimes cachés.
    """

    transition_matrix = np.asarray(transition_matrix, dtype=float)
    means = np.asarray(means, dtype=float)
    covariances = np.asarray(covariances, dtype=float)

    validate_parameters(
        n,
        transition_matrix,
        means,
        covariances,
        initial_state,
        columns
    )

    rng = np.random.RandomState(seed)

    n_regimes = len(transition_matrix)
    n_features = means.shape[1]

    # Génération des régimes cachés
    true_regimes = np.zeros(n, dtype=int)
    true_regimes[0] = initial_state

    for t in range(1, n):
        true_regimes[t] = rng.choice(
            n_regimes,
            p=transition_matrix[true_regimes[t - 1]]
        )

    # Génération des observations conditionnelles aux régimes
    observations = np.zeros((n, n_features))

    for t in range(n):
        state = true_regimes[t]

        observations[t] = rng.multivariate_normal(
            mean=means[state],
            cov=covariances[state]
        )

    series = pd.DataFrame(observations, columns=list(columns))

    return series, true_regimes
