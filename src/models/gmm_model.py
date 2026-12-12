
from pathlib import Path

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

# Nombre de composantes à comparer
N_COMPONENTS = [2, 3, 4]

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

    # Sauvegarde des prédictions
    train_output = pd.DataFrame(
        {"regime": train_labels},
        index=X_train.index
    )

    validation_output = pd.DataFrame(
        {"regime": validation_labels},
        index=X_validation.index
    )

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
