"""Construction des variables et normalisation (scaler ajusté sur TRAIN).

Sorties dans data/processed/gmm/ :
  - {split}_features.csv : toutes les variables, unités d'origine
    (lues par le HMM, PELT et l'interprétation) ;
  - {split}_scaled.csv : variables du GMM normalisées avec le scaler du train ;
  - standard_scaler.joblib : ce scaler.
"""
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.features import (  # noqa: E402
    ALL_FEATURE_COLUMNS,
    GMM_FEATURES,
    build_features,
)

SPLIT_DIR = ROOT / "data" / "processed" / "splits"
OUTPUT_DIR = ROOT / "data" / "processed" / "gmm"


def load_split(name: str) -> pd.DataFrame:
    return pd.read_csv(
        SPLIT_DIR / f"{name}_raw.csv", index_col=0, parse_dates=True
    ).sort_index()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {name: load_split(name) for name in ("train", "validation", "test")}
    full = pd.concat(splits.values()).sort_index()
    if full.index.duplicated().any():
        raise ValueError("Dates dupliquées entre les ensembles")

    features = build_features(full)

    frames = {
        name: features.reindex(data.index) for name, data in splits.items()
    }

    # Les premiers jours du train n'ont pas assez d'historique (fenêtres de 21 jours)
    n_before = len(frames["train"])
    frames["train"] = frames["train"].dropna()
    print(f"Jours de chauffe retirés du train : {n_before - len(frames['train'])}")

    for name, data in frames.items():
        if data.isna().any().any():
            raise ValueError(f"Valeurs manquantes dans {name}")

    # Normalisation des variables du GMM : ajustement uniquement sur TRAIN
    scaler = StandardScaler().fit(frames["train"][GMM_FEATURES])

    for name, data in frames.items():
        data[ALL_FEATURE_COLUMNS].to_csv(OUTPUT_DIR / f"{name}_features.csv")
        scaled = pd.DataFrame(
            scaler.transform(data[GMM_FEATURES]),
            index=data.index,
            columns=GMM_FEATURES,
        )
        scaled.to_csv(OUTPUT_DIR / f"{name}_scaled.csv")
        print(f"{name.upper():10s} {data.shape} | {data.index.min().date()} -> {data.index.max().date()}")

    joblib.dump(scaler, OUTPUT_DIR / "standard_scaler.joblib")

    print("\nMoyenne des variables normalisées par ensemble (dérive hors train) :")
    summary = pd.DataFrame(
        {
            name: pd.DataFrame(
                scaler.transform(data[GMM_FEATURES]), columns=GMM_FEATURES
            ).mean()
            for name, data in frames.items()
        }
    )
    print(summary.round(2))
    print("\nFichiers enregistrés dans :", OUTPUT_DIR)


if __name__ == "__main__":
    main()
