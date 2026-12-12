
from pathlib import Path

import pandas as pd
import joblib

from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

SPLIT_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "gmm"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Fenêtre (en jours de bourse) de la volatilité glissante
VOL_WINDOW = 21
VOL_FEATURE = f"Vol_{VOL_WINDOW}d"

# Variables retenues pour le modèle GMM.
# "DGS10" est volontairement exclu : le niveau des taux est une tendance
# de long terme (15 % -> 2 %), il ferait détecter des "ères de taux" et non
# des régimes de stress. Il est remplacé par la volatilité glissante de Mkt-RF.
# Cette liste doit rester identique à celle de src/models/analyze_gmm.py.
FEATURES = [
    "Mkt-RF",
    "SMB",
    "HML",
    "Yield_Slope",
    VOL_FEATURE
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

# Volatilité glissante de Mkt-RF, calculée avec le passé uniquement.
# L'écart-type à la date t utilise les rendements de t-20 à t (fenêtre
# arrière, aucune observation future). Le calcul est fait sur la série
# chronologique complète pour que la validation et le test disposent de
# leur historique dès leur premier jour, sans fuite d'information :
# la valeur à la date t ne dépend jamais de t+1 ou après.
full = pd.concat([train, validation, test]).sort_index()

if full.index.duplicated().any():
    raise ValueError("Dates dupliquées entre les ensembles")

volatility = full["Mkt-RF"].rolling(window=VOL_WINDOW).std()

train[VOL_FEATURE] = volatility.reindex(train.index)
validation[VOL_FEATURE] = volatility.reindex(validation.index)
test[VOL_FEATURE] = volatility.reindex(test.index)

# Sélection des variables
X_train = train[FEATURES].copy()
X_validation = validation[FEATURES].copy()
X_test = test[FEATURES].copy()

# Les VOL_WINDOW - 1 premiers jours du train n'ont pas assez d'historique
n_warmup = len(X_train)
X_train = X_train.dropna()
n_warmup -= len(X_train)
print(f"Jours de chauffe retirés du train (volatilité) : {n_warmup}")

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

# Sauvegarde des variables dans leurs unités originales
# (utilisées par analyze_gmm.py pour interpréter les régimes)
X_train.to_csv(OUTPUT_DIR / "train_features.csv")
X_validation.to_csv(OUTPUT_DIR / "validation_features.csv")
X_test.to_csv(OUTPUT_DIR / "test_features.csv")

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
