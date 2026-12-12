
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

TRAIN_FILE = (
    ROOT / "data" / "processed" / "splits" / "train_raw.csv"
)

df = pd.read_csv(TRAIN_FILE, index_col=0, parse_dates=True)

print("========== DIMENSIONS ==========")
print(df.shape)

print("\n========== VARIABLES ==========")
print(list(df.columns))

# Calcul de la matrice de corrélation
corr = df.corr(numeric_only=True)
corr_abs = corr.abs()

# Extraire uniquement les paires uniques
upper_indices = np.triu_indices_from(corr_abs, k=1)

pairs = pd.Series(
    corr_abs.values[upper_indices],
    index=[
        (corr_abs.index[i], corr_abs.columns[j])
        for i, j in zip(*upper_indices)
    ]
).sort_values(ascending=False)

print("\n========== TOP 20 DES CORRELATIONS ==========")
print(pairs.head(20).to_string())

print("\n========== VARIABLES AVEC VALEURS MANQUANTES ==========")
missing = df.isna().sum()
print(missing[missing > 0] if missing.any() else "Aucune valeur manquante.")

print("\n========== STATISTIQUES DESCRIPTIVES ==========")
print(df.describe().T[["mean", "std", "min", "max"]])
