
from pathlib import Path

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "gmm"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Variables retenues pour le premier modèle GMM
FEATURES = [
    "Mkt-RF",
    "SMB",
    "HML",
    "DGS10",
    "Yield_Slope"
]

# Chargement des trois ensembles bruts
train = pd.read_csv(
    SPLIT_DIR / "train_raw.csv",
    index_col=0,
    parse_dates=True
)

validation = pd.read_csv(
    SPLIT_DIR / "validation_raw.csv",
    index_col=0,
    parse_dates=True
)

test = pd.read_csv(
    SPLIT_DIR / "test_raw.csv",
    index_col=0,
    parse_dates=True
)

# Sélection des variables
X_train = train[FEATURES].copy()
X_validation = validation[FEATURES].copy()
X_test = test[FEATURES].copy()

# Vérification des valeurs manquantes
for name, data in [
    ("Train", X_train),
    ("Validation", X_validation),
    ("Test", X_test)
]:
    if data.isna().any().any():
        raise ValueError(f"Valeurs manquantes dans {name}")

# Normalisation : ajustement uniquement sur TRAIN
scaler = StandardScaler()

X_train_scaled = pd.DataFrame(
    scaler.fit_transform(X_train),
    index=X_train.index,
    columns=FEATURES
)

# Application du même scaler aux autres ensembles
X_validation_scaled = pd.DataFrame(
    scaler.transform(X_validation),
    index=X_validation.index,
    columns=FEATURES
)

X_test_scaled = pd.DataFrame(
    scaler.transform(X_test),
    index=X_test.index,
    columns=FEATURES
)

# Sauvegarde des données normalisées
X_train_scaled.to_csv(OUTPUT_DIR / "train_scaled.csv")
X_validation_scaled.to_csv(OUTPUT_DIR / "validation_scaled.csv")
X_test_scaled.to_csv(OUTPUT_DIR / "test_scaled.csv")

# Sauvegarde du scaler pour réutilisation
joblib.dump(scaler, OUTPUT_DIR / "standard_scaler.joblib")

print("========== NORMALISATION TERMINEE ==========")

for name, data in [
    ("TRAIN", X_train_scaled),
    ("VALIDATION", X_validation_scaled),
    ("TEST", X_test_scaled)
]:
    print(f"\n{name}")
    print("Dimensions :", data.shape)
    print("Valeurs manquantes :", data.isna().sum().sum())

print("\n========== MOYENNES ET ECARTS-TYPES DU TRAIN ==========")
print(X_train_scaled.agg(["mean", "std"]).round(4))

print("\nFichiers enregistrés dans :", OUTPUT_DIR)
