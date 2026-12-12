
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "market_dataset_daily.csv"


def inspect_dataset():

    df = pd.read_csv(DATA_FILE, index_col="Date", parse_dates=True)

    print("\n========== DIMENSIONS ==========")
    print(df.shape)

    print("\n========== PERIODE ==========")
    print("Début :", df.index.min())
    print("Fin :", df.index.max())

    print("\n========== COLONNES ==========")
    print(df.columns.tolist())

    print("\n========== VALEURS MANQUANTES ==========")
    missing = df.isna().sum()
    print(missing[missing > 0].sort_values(ascending=False))

    print("\n========== STATISTIQUES DESCRIPTIVES ==========")
    print(df.describe().T)

    print("\n========== DOUBLONS ==========")
    print("Dates dupliquées :", df.index.duplicated().sum())

    print("\n========== APERÇU ==========")
    print(df.head())


if __name__ == "__main__":
    inspect_dataset()
