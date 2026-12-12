
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

file = ROOT / "data" / "processed" / "market_dataset_daily.csv"

df = pd.read_csv(file, index_col="Date", parse_dates=True)
df = df.loc["1981-09-01":]

for col in ["DGS10", "DGS3MO"]:

    print(f"\n========== {col} ==========")

    missing = df[col].isna()

    # Identifier les séquences consécutives de valeurs manquantes
    groups = (missing != missing.shift()).cumsum()

    gaps = (
        df.loc[missing]
        .groupby(groups[missing])
        .agg(
            debut=(col, lambda x: x.index.min()),
            fin=(col, lambda x: x.index.max()),
            nombre_jours=(col, "size")
        )
        .sort_values("nombre_jours", ascending=False)
    )

    print("Nombre total de valeurs manquantes :", missing.sum())
    print("\nLes 10 interruptions les plus longues :")
    print(gaps.head(10))
