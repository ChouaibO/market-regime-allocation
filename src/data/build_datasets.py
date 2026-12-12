
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "market_dataset_daily.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def build_datasets():

    df = pd.read_csv(
        INPUT_FILE,
        index_col="Date",
        parse_dates=True
    ).sort_index()

    # --------------------------------------
    # Dataset 1 : historique financier
    # --------------------------------------

    market_only = df.drop(
        columns=["DGS10", "DGS3MO", "Yield_Slope"]
    ).copy()

    market_only.to_csv(
        OUTPUT_DIR / "market_dataset_full_history.csv"
    )

    # --------------------------------------
    # Dataset 2 : macro-financier
    # --------------------------------------

    macro = df.loc["1981-09-01":].copy()

    # Remplissage uniquement vers l'avant
    macro[["DGS10", "DGS3MO"]] = (
        macro[["DGS10", "DGS3MO"]].ffill(limit=1)
    )

    # Recalcul de la pente après remplissage
    macro["Yield_Slope"] = (
        macro["DGS10"] - macro["DGS3MO"]
    )

    # Vérification des taux
    macro = macro.dropna(
        subset=["DGS10", "DGS3MO"]
    )

    macro.to_csv(
        OUTPUT_DIR / "market_dataset_macro.csv"
    )

    # --------------------------------------
    # Rapport de qualité
    # --------------------------------------

    print("\n========== DATASET FINANCIER ==========")
    print("Dimensions :", market_only.shape)
    print("Période :", market_only.index.min(), "->", market_only.index.max())

    print("\n========== DATASET MACRO-FINANCIER ==========")
    print("Dimensions :", macro.shape)
    print("Période :", macro.index.min(), "->", macro.index.max())

    print("\nValeurs manquantes :")
    print(macro.isna().sum()[macro.isna().sum() > 0])

    print("\nDates dupliquées :", macro.index.duplicated().sum())

    print("\nDataset enregistré dans :", OUTPUT_DIR)


if __name__ == "__main__":
    build_datasets()
