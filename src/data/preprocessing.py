
from pathlib import Path
from zipfile import ZipFile
import csv
import re

import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. Chemins du projet
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

FAMA_DIR = PROJECT_ROOT / "data" / "raw" / "fama_french"
FRED_DIR = PROJECT_ROOT / "data" / "raw" / "fred"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

FACTORS_FILE = FAMA_DIR / "F-F_Research_Data_Factors_daily_CSV.zip"
PORTFOLIOS_FILE = FAMA_DIR / "25_Portfolios_5x5_Daily_CSV.zip"

DGS10_FILE = FRED_DIR / "DGS10.csv"
DGS3MO_FILE = FRED_DIR / "DGS3MO.csv"


# --------------------------------------------------
# 2. Lecture des fichiers Fama-French
# --------------------------------------------------


def read_fama_french_zip(zip_path):
    """
    Lit le bloc quotidien d'une archive Fama-French.
    Ignore les lignes vides et les métadonnées.
    """

    if not zip_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {zip_path}")

    with ZipFile(zip_path) as archive:
        csv_files = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv")
        ]

        if not csv_files:
            raise ValueError(f"Aucun CSV trouvé dans {zip_path.name}")

        with archive.open(csv_files[0]) as file:
            lines = file.read().decode(
                "utf-8-sig", errors="replace"
            ).splitlines()

    date_pattern = re.compile(r"^\d{8}$")

    data_start = None

    # Recherche de la première ligne contenant une date valide
    for i, line in enumerate(lines):

        if not line.strip():
            continue

        row = next(csv.reader([line]), [])

        if not row:
            continue

        first_cell = row[0].strip()

        if date_pattern.fullmatch(first_cell):
            data_start = i
            break

    if data_start is None:
        raise ValueError(
            f"Aucune observation quotidienne trouvée dans {zip_path.name}"
        )

    # Recherche de l'en-tête avant la première observation
    header_index = data_start - 1

    while header_index >= 0 and not lines[header_index].strip():
        header_index -= 1

    if header_index < 0:
        raise ValueError("En-tête introuvable.")

    header = next(csv.reader([lines[header_index]]))
    header[0] = "Date"

    records = []

    for line in lines[data_start:]:

        if not line.strip():
            break

        row = next(csv.reader([line]), [])

        if not row:
            break

        if len(row) != len(header):
            break

        if not date_pattern.fullmatch(row[0].strip()):
            break

        records.append(row)

    if not records:
        raise ValueError("Aucune observation récupérée.")

    df = pd.DataFrame(records, columns=header)

    df["Date"] = pd.to_datetime(
        df["Date"].str.strip(),
        format="%Y%m%d",
        errors="coerce"
    )

    df = df.dropna(subset=["Date"]).set_index("Date")

    for col in df.columns:
        df[col] = pd.to_numeric(
            df[col].astype(str).str.strip(),
            errors="coerce"
        )

    df = df.replace([-99.99, -999], np.nan)

    return df


# --------------------------------------------------
# 3. Lecture des séries FRED
# --------------------------------------------------

def read_fred_file(file_path, column_name):

    if not file_path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file_path}")

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    if "observation_date" in df.columns:
        date_col = "observation_date"
    elif "DATE" in df.columns:
        date_col = "DATE"
    elif "observation_date" not in df.columns and "Date" in df.columns:
        date_col = "Date"
    else:
        raise ValueError(
            f"Colonne de date introuvable dans {file_path.name}. "
            f"Colonnes trouvées : {list(df.columns)}"
        )

    if column_name not in df.columns:
        raise ValueError(
            f"Colonne {column_name} introuvable dans {file_path.name}. "
            f"Colonnes trouvées : {list(df.columns)}"
        )

    df = df[[date_col, column_name]].copy()

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df[column_name] = pd.to_numeric(df[column_name], errors="coerce")

    df = df.dropna(subset=[date_col])
    df = df.rename(columns={date_col: "Date"})
    df = df.set_index("Date").sort_index()

    return df


# --------------------------------------------------
# 4. Construction du dataset final
# --------------------------------------------------

def build_dataset():

    print("Lecture des facteurs Fama-French...")
    factors = read_fama_french_zip(FACTORS_FILE)

    print("Lecture des 25 portefeuilles...")
    portfolios = read_fama_french_zip(PORTFOLIOS_FILE)

    print("Lecture de DGS10...")
    dgs10 = read_fred_file(DGS10_FILE, "DGS10")

    print("Lecture de DGS3MO...")
    dgs3mo = read_fred_file(DGS3MO_FILE, "DGS3MO")

    # Fusion sur les dates des facteurs Fama-French
    df = factors.join(portfolios, how="inner")
    df = df.join(dgs10, how="left")
    df = df.join(dgs3mo, how="left")

    # Pente de la courbe des taux, en points de pourcentage
    df["Yield_Slope"] = df["DGS10"] - df["DGS3MO"]

    # Conversion des rendements Fama-French de % en décimal
    return_columns = [
        col for col in df.columns
        if col not in ["DGS10", "DGS3MO", "Yield_Slope"]
    ]

    df[return_columns] = df[return_columns] / 100

    df = df.sort_index()
    df.index.name = "Date"

    return df


# --------------------------------------------------
# 5. Exécution et sauvegarde
# --------------------------------------------------

if __name__ == "__main__":

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = build_dataset()

    output_file = OUTPUT_DIR / "market_dataset_daily.csv"
    dataset.to_csv(output_file)

    print("\nPrétraitement terminé.")
    print("Dimensions :", dataset.shape)
    print("Période :", dataset.index.min(), "à", dataset.index.max())
    print("\nValeurs manquantes :")
    print(dataset.isna().sum())
    print("\nAperçu :")
    print(dataset.head())

    print("\nFichier sauvegardé :", output_file)
