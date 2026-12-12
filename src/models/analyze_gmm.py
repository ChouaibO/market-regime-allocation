
from pathlib import Path

import pandas as pd
import numpy as np
import joblib

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODEL_DIR = ROOT / "models" / "gmm"

FEATURES = [
    "Mkt-RF",
    "SMB",
    "HML",
    "DGS10",
    "Yield_Slope"
]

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

# Chargement du modèle GMM à 4 composantes
gmm = joblib.load(
    MODEL_DIR / "gmm_4_components.joblib"
)

# Chargement du scaler
scaler = joblib.load(
    DATA_DIR / "standard_scaler.joblib"
)

# Prédictions et probabilités
train_labels = gmm.predict(train)
validation_labels = gmm.predict(validation)

train_proba = gmm.predict_proba(train)
validation_proba = gmm.predict_proba(validation)

# ==================================================
# 1. MOYENNES DES REGIMES DANS LES UNITES ORIGINALES
# ==================================================

means_original = scaler.inverse_transform(gmm.means_)

means_df = pd.DataFrame(
    means_original,
    columns=FEATURES,
    index=[f"Regime {i}" for i in range(4)]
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
# 5. DATE DE L'OBSERVATION DU REGIME 1 EN VALIDATION
# ==================================================

print("\n========== OBSERVATIONS DU REGIME 1 ==========")

regime_1_dates = validation.index[
    validation_labels == 1
]

print("Nombre d'observations :", len(regime_1_dates))

if len(regime_1_dates) > 0:
    print("Dates :")
    print(regime_1_dates)

print("\nAnalyse terminée.")

# ==================================================
# 6. ANALYSE DE LA VOLATILITE DES REGIMES
# ==================================================

# Recharger les données dans leurs unités originales
train_original = pd.read_csv(
    ROOT / "data" / "processed" / "splits" / "train_raw.csv",
    index_col=0,
    parse_dates=True
)

validation_original = pd.read_csv(
    ROOT / "data" / "processed" / "splits" / "validation_raw.csv",
    index_col=0,
    parse_dates=True
)

# Ajouter les étiquettes aux données originales
train_analysis = train_original[FEATURES].copy()
train_analysis["regime"] = train_labels

validation_analysis = validation_original[FEATURES].copy()
validation_analysis["regime"] = validation_labels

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

print("\n========== VOLATILITE MKT-RF PAR REGIME ==========")

volatility = train_analysis.groupby("regime")["Mkt-RF"].std()

print(volatility.sort_values(ascending=False).round(6))

# ==================================================
# 8. MATRICES DE COVARIANCE DES COMPOSANTES
# ==================================================

print("\n========== DISPERSION THEORIQUE DES COMPOSANTES ==========")

for i in range(gmm.n_components):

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
