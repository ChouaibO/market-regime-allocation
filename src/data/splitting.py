
from pathlib import Path
import pandas as pd

# Chemins
ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = ROOT / "data" / "processed" / "market_dataset_macro.csv"
OUTPUT_DIR = ROOT / "data" / "processed" / "splits"


def chronological_split():

    # Lecture du dataset
    df = pd.read_csv(
        INPUT_FILE,
        index_col="Date",
        parse_dates=True
    ).sort_index()

    # Vérification
    if df.index.duplicated().any():
        raise ValueError("Le dataset contient des dates dupliquées.")

    if df.isna().any().any():
        raise ValueError("Le dataset contient encore des valeurs manquantes.")

    # Calcul des tailles
    n = len(df)

    train_end = int(n * 0.70)
    validation_end = train_end + int(n * 0.15)

    # Découpage chronologique
    train = df.iloc[:train_end].copy()

    validation = df.iloc[train_end:validation_end].copy()

    test = df.iloc[validation_end:].copy()

    # Création du dossier de sortie
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Sauvegarde des données brutes
    train.to_csv(OUTPUT_DIR / "train_raw.csv")
    validation.to_csv(OUTPUT_DIR / "validation_raw.csv")
    test.to_csv(OUTPUT_DIR / "test_raw.csv")

    # Rapport
    print("\n========== DECOUPAGE CHRONOLOGIQUE ==========")

    for name, dataset in [
        ("TRAIN", train),
        ("VALIDATION", validation),
        ("TEST", test)
    ]:

        print(f"\n{name}")
        print("Nombre d'observations :", len(dataset))
        print("Début :", dataset.index.min())
        print("Fin :", dataset.index.max())

    print("\n========== VERIFICATION ==========")

    print("Total initial :", n)

    print(
        "Total après découpage :",
        len(train) + len(validation) + len(test)
    )

    print("\nFichiers enregistrés dans :", OUTPUT_DIR)


if __name__ == "__main__":
    chronological_split()
