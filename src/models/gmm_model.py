
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.mixture import GaussianMixture

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODEL_DIR = ROOT / "models" / "gmm"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Chargement des données normalisées
X_train = pd.read_csv(
    DATA_DIR / "train_scaled.csv",
    index_col=0,
    parse_dates=True
)

X_validation = pd.read_csv(
    DATA_DIR / "validation_scaled.csv",
    index_col=0,
    parse_dates=True
)

# Données de test : utilisées UNIQUEMENT pour la vérification de bon sens
# sur la crise de 2020 (jamais pour entraîner ni pour choisir le modèle)
X_test = pd.read_csv(
    DATA_DIR / "test_scaled.csv",
    index_col=0,
    parse_dates=True
)

# Nombre de composantes à comparer
N_COMPONENTS = [2, 3, 4]

# Variable de référence pour mesurer la volatilité d'un régime
VOL_REFERENCE = "Mkt-RF"


def sort_components_by_volatility(gmm, columns):
    """
    Réordonne les composantes du GMM par volatilité croissante.

    La volatilité d'une composante est l'écart-type de Mkt-RF dans cette
    composante (racine de la diagonale de sa covariance). Après le tri,
    le régime 0 est le plus calme et le régime k-1 le plus volatil, quel
    que soit le modèle : les numéros de régimes sont donc comparables
    d'un modèle (et d'un nombre de composantes) à l'autre.
    """

    idx = list(columns).index(VOL_REFERENCE)
    volatility = np.sqrt(gmm.covariances_[:, idx, idx])
    order = np.argsort(volatility)

    gmm.weights_ = gmm.weights_[order]
    gmm.means_ = gmm.means_[order]
    gmm.covariances_ = gmm.covariances_[order]
    gmm.precisions_ = gmm.precisions_[order]
    gmm.precisions_cholesky_ = gmm.precisions_cholesky_[order]

    return gmm


def regime_output(gmm, X):
    """Régime + probabilités a posteriori proba_0 ... proba_{k-1}."""

    output = pd.DataFrame({"regime": gmm.predict(X)}, index=X.index)

    probabilities = gmm.predict_proba(X)

    for j in range(probabilities.shape[1]):
        output[f"proba_{j}"] = probabilities[:, j]

    return output


def check_crises(gmm, k):
    """
    Vérifie que les crises de 2008 (train) et de 2020 (test) tombent
    dans le régime à forte volatilité (le dernier, après le tri).
    """

    top = k - 1

    periods = [
        ("2008 (année)", X_train, "2008-01-01", "2008-12-31"),
        ("2008 (sept.-déc.)", X_train, "2008-09-01", "2008-12-31"),
        ("2020 (année)", X_test, "2020-01-01", "2020-12-31"),
        ("2020 (crash fév.-avr.)", X_test, "2020-02-20", "2020-04-30"),
    ]

    print(f"\nVérification des crises - régime le plus volatil = {top}")

    for name, data, start, end in periods:

        window = data.loc[start:end]

        if window.empty:
            print(f"  {name} : aucune observation")
            continue

        labels = pd.Series(gmm.predict(window))
        shares = (
            labels.value_counts(normalize=True)
            .reindex(range(k), fill_value=0.0)
            .mul(100)
            .round(1)
        )

        print(
            f"  {name} : {len(window)} jours | "
            f"% en régime {top} = {shares[top]} | "
            f"répartition (%) = {shares.to_dict()}"
        )

results = []
models = {}

for k in N_COMPONENTS:

    print(f"\n========== GMM AVEC {k} COMPOSANTES ==========")

    # Construction du modèle
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=10,
        max_iter=500,
        random_state=42,
        reg_covar=1e-6
    )

    # Entraînement uniquement sur TRAIN
    gmm.fit(X_train)

    # Tri des régimes par volatilité croissante (avant toute prédiction)
    gmm = sort_components_by_volatility(gmm, X_train.columns)

    # Critères calculés sur TRAIN
    bic_train = gmm.bic(X_train)
    aic_train = gmm.aic(X_train)

    # Log-vraisemblance moyenne sur VALIDATION
    validation_log_likelihood = gmm.score(X_validation)

    # Prédictions sur TRAIN et VALIDATION
    train_labels = gmm.predict(X_train)
    validation_labels = gmm.predict(X_validation)

    print("Convergence :", gmm.converged_)
    print("Nombre d'itérations :", gmm.n_iter_)
    print("BIC train :", round(bic_train, 2))
    print("AIC train :", round(aic_train, 2))
    print(
        "Log-vraisemblance moyenne validation :",
        round(validation_log_likelihood, 4)
    )

    print("\nRépartition des états - TRAIN")
    print(
        pd.Series(train_labels)
        .value_counts()
        .sort_index()
    )

    print("\nRépartition des états - VALIDATION")
    print(
        pd.Series(validation_labels)
        .value_counts()
        .sort_index()
    )

    # Vérification de bon sens : crises de 2008 et 2020
    check_crises(gmm, k)

    # Sauvegarde du modèle
    model_path = MODEL_DIR / f"gmm_{k}_components.joblib"
    joblib.dump(gmm, model_path)

    models[k] = gmm

    # Sauvegarde des résultats
    results.append({
        "n_components": k,
        "BIC_train": bic_train,
        "AIC_train": aic_train,
        "validation_log_likelihood": validation_log_likelihood,
        "converged": gmm.converged_,
        "n_iter": gmm.n_iter_
    })

    # Sauvegarde des prédictions : régime (trié par volatilité croissante)
    # et probabilités a posteriori proba_0, proba_1, ... (predict_proba)
    train_output = regime_output(gmm, X_train)
    validation_output = regime_output(gmm, X_validation)

    train_output.to_csv(
        MODEL_DIR / f"train_regimes_gmm_{k}.csv"
    )

    validation_output.to_csv(
        MODEL_DIR / f"validation_regimes_gmm_{k}.csv"
    )

# Tableau comparatif
results_df = pd.DataFrame(results)

results_df = results_df.sort_values("BIC_train")

results_df.to_csv(
    MODEL_DIR / "gmm_comparison.csv",
    index=False
)

print("\n========== COMPARAISON FINALE ==========")
print(results_df.to_string(index=False))

best_k = int(
    results_df.iloc[0]["n_components"]
)

print(f"\nMeilleur modèle selon le BIC train : GMM à {best_k} composantes")
print("\nModèles et résultats sauvegardés dans :", MODEL_DIR)
