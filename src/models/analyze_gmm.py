
"""Analyse détaillée du GMM retenu.

TRAIN : modèle estimé sur le train. VALIDATION : régimes walk-forward écrits
par gmm_model.py (mêmes régimes que ceux utilisés par le backtest).
"""
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import GMM_FEATURES as FEATURES  # noqa: E402
from src.models.Common import load_model_selection  # noqa: E402

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODEL_DIR = ROOT / "models" / "gmm"

# Nombre de composantes : celui choisi sur la validation par
# model_selection.py (même règle que le reste du projet). À défaut, meilleure
# log-vraisemblance de validation parmi 2 à 4.
K = load_model_selection("GMM").get("k")
if K is None:
    comparison = pd.read_csv(MODEL_DIR / "gmm_comparison.csv")
    comparison = comparison[comparison["n_components"].between(2, 4)]
    K = int(comparison.sort_values("validation_log_likelihood", ascending=False).iloc[0]["n_components"])
print(f"GMM analysé : k = {K} (choisi sur la validation, models/model_selection.json)")

# Chargement des données
train = pd.read_csv(
    DATA_DIR / "train_scaled.csv",
    index_col=0,
    parse_dates=True
)

validation = pd.read_csv(
    DATA_DIR / "validation_scaled.csv",
    index_col=0,
    parse_dates=True
)

# Chargement du meilleur modèle GMM (régimes triés par volatilité croissante)
gmm = joblib.load(
    MODEL_DIR / f"gmm_{K}_components.joblib"
)

print(f"Modèle analysé : GMM à {K} composantes")

# Chargement du scaler
scaler = joblib.load(
    DATA_DIR / "standard_scaler.joblib"
)

# Prédictions et probabilités
train_labels = gmm.predict(train)
train_proba = gmm.predict_proba(train)

validation_regimes = pd.read_csv(
    MODEL_DIR / f"validation_regimes_gmm_{K}.csv",
    index_col=0,
    parse_dates=True
).reindex(validation.index)
validation_labels = validation_regimes["regime"].to_numpy()
validation_proba = validation_regimes.filter(like="proba_").to_numpy()

# ==================================================
# 1. MOYENNES DES REGIMES DANS LES UNITES ORIGINALES
# ==================================================

means_original = scaler.inverse_transform(gmm.means_)

means_df = pd.DataFrame(
    means_original,
    columns=FEATURES,
    index=[f"Regime {i}" for i in range(K)]
)

print("\n========== MOYENNES DES REGIMES ==========")
print(means_df.round(5))

# ==================================================
# 2. REPARTITION TRAIN / VALIDATION
# ==================================================

print("\n========== REPARTITION TRAIN ==========")

train_counts = pd.Series(train_labels).value_counts().sort_index()

print(train_counts)
print("\nProportions (%) :")
print((train_counts / len(train) * 100).round(2))

print("\n========== REPARTITION VALIDATION ==========")

validation_counts = (
    pd.Series(validation_labels)
    .value_counts()
    .sort_index()
)

print(validation_counts)
print("\nProportions (%) :")
print((validation_counts / len(validation) * 100).round(2))

# ==================================================
# 3. CONFIANCE DES PREDICTIONS
# ==================================================

train_confidence = train_proba.max(axis=1)
validation_confidence = validation_proba.max(axis=1)

print("\n========== CONFIANCE DES PREDICTIONS ==========")

print(
    "Confiance moyenne TRAIN :",
    round(train_confidence.mean(), 4)
)

print(
    "Confiance moyenne VALIDATION :",
    round(validation_confidence.mean(), 4)
)

# Confiance des observations affectées à chaque régime
validation_details = pd.DataFrame(
    {
        "regime": validation_labels,
        "confidence": validation_confidence
    },
    index=validation.index
)

print("\nConfiance moyenne par régime - VALIDATION :")
print(
    validation_details.groupby("regime")["confidence"]
    .agg(["count", "mean", "min", "max"])
    .round(4)
)

# ==================================================
# 4. DATES DES OBSERVATIONS PAR REGIME EN VALIDATION
# ==================================================

print("\n========== REPARTITION PAR ANNEE - VALIDATION ==========")

validation_yearly = pd.crosstab(
    validation.index.year,
    validation_labels
)

print(validation_yearly)

# ==================================================
# 5. ANALYSE DES REGIMES RARES EN VALIDATION
# ==================================================

print("\n========== ANALYSE DES REGIMES RARES ==========")

regime_counts = (
    pd.Series(validation_labels)
    .value_counts()
    .reindex(range(K), fill_value=0)
)

print("Nombre d'observations par régime :")
print(regime_counts)

absent_regimes = regime_counts[regime_counts == 0].index.tolist()

if absent_regimes:
    print("\nRégimes absents de la validation :", absent_regimes)

present_regimes = regime_counts[regime_counts > 0]

if not present_regimes.empty:
    rare_regime = int(present_regimes.idxmin())

    print(f"\nRégime le moins fréquent : {rare_regime}")

    rare_regime_dates = validation.index[
        validation_labels == rare_regime
    ]

    print("Nombre d'observations :", len(rare_regime_dates))
    print("Dates :")
    print(rare_regime_dates)
# ==================================================
# 6. ANALYSE DE LA VOLATILITE DES REGIMES
# ==================================================

# Recharger les variables dans leurs unités originales (écrites par
# prepare_gmm.py, avec la volatilité glissante et les mêmes dates que
# train_scaled.csv / validation_scaled.csv)
train_original = pd.read_csv(
    DATA_DIR / "train_features.csv",
    index_col=0,
    parse_dates=True
)

validation_original = pd.read_csv(
    DATA_DIR / "validation_features.csv",
    index_col=0,
    parse_dates=True
)

# Ajouter les étiquettes aux données originales (et le rendement du
# lendemain, celui que l'allocation décidée en t subit en t+1)
train_analysis = train_original[FEATURES].copy()
train_analysis["regime"] = train_labels
train_analysis["Mkt-RF_next"] = train_original["Mkt-RF"].shift(-1)

validation_analysis = validation_original[FEATURES].copy()
validation_analysis["regime"] = validation_labels
validation_analysis["Mkt-RF_next"] = validation_original["Mkt-RF"].shift(-1)

# Statistiques par régime
for name, data in [
    ("TRAIN", train_analysis),
    ("VALIDATION", validation_analysis)
]:

    print(f"\n========== VOLATILITE PAR REGIME - {name} ==========")

    stats = data.groupby("regime")[FEATURES].agg(
        ["mean", "std", "min", "max"]
    )

    print(stats.round(5))

# ==================================================
# 7. VOLATILITE DU RENDEMENT DU MARCHE PAR REGIME
# ==================================================

print("\n========== VOLATILITE ANNUALISEE DE MKT-RF DU LENDEMAIN PAR REGIME ==========")

for name, data in [("TRAIN", train_analysis), ("VALIDATION", validation_analysis)]:
    volatility = data.groupby("regime")["Mkt-RF_next"].std() * np.sqrt(252)
    print(f"{name} :")
    print(volatility.round(4))

# ==================================================
# 8. MATRICES DE COVARIANCE DES COMPOSANTES
# ==================================================

print("\n========== DISPERSION THEORIQUE DES COMPOSANTES ==========")

for i in range(K):

    covariance = gmm.covariances_[i]

    # Écart-type dans les unités normalisées
    std_scaled = np.sqrt(np.diag(covariance))

    # Conversion dans les unités originales
    std_original = std_scaled * scaler.scale_

    print(f"\nRégime {i} :")
    print(
        pd.Series(
            std_original,
            index=FEATURES
        ).round(5)
    )


# ==================================================
# 9. ANALYSE TEMPORELLE DES REGIMES
# ==================================================

print("\n========== ANALYSE TEMPORELLE DES REGIMES ==========")

def analyze_regime_periods(labels, dates, name):

    regime_series = pd.Series(
        labels,
        index=dates,
        name="regime"
    )

    # Répartition annuelle
    print(f"\nRépartition annuelle - {name}")

    print(
        pd.crosstab(
            regime_series.index.year,
            regime_series
        )
    )

    # Détection des épisodes consécutifs
    groups = regime_series.ne(
        regime_series.shift()
    ).cumsum()

    episodes = (
        regime_series.groupby(groups)
        .agg(
            regime="first",
            start=lambda x: x.index[0],
            end=lambda x: x.index[-1],
            duration="size"
        )
        .reset_index(drop=True)
    )

    print(f"\nDurée moyenne des épisodes - {name}")

    print(
        episodes.groupby("regime")["duration"]
        .agg(["count", "mean", "median", "max"])
        .round(2)
    )

    print("\nLes 10 épisodes les plus longs :")

    print(
        episodes.sort_values(
            "duration",
            ascending=False
        ).head(10).to_string(index=False)
    )

    return episodes


train_episodes = analyze_regime_periods(
    train_labels,
    train.index,
    "TRAIN"
)

validation_episodes = analyze_regime_periods(
    validation_labels,
    validation.index,
    "VALIDATION"
)

# Sauvegarde des épisodes
train_episodes.to_csv(
    MODEL_DIR / "train_regime_episodes.csv",
    index=False
)

validation_episodes.to_csv(
    MODEL_DIR / "validation_regime_episodes.csv",
    index=False
)
