"""Application du HMM gaussien (2 à 4 états) aux données réelles Fama-French + FRED.

Respecte strictement la séparation chronologique et le principe anti-fuite :
  - Sélection du nombre d'états par BIC sur `train` uniquement.
  - Probabilités sur `train` par filtrage causal (`forward_filter`).
  - Probabilités sur `validation` et `test` par filtrage walk-forward
    (`walk_forward_filter`), avec normalisation et ré-estimation périodique
    exclusivement sur le passé disponible.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Common import ROOT, regime_durations, to_regime_frame
from src.models.Hmm import fit_hmm, forward_filter, hmm_bic, walk_forward_filter

DATA_DIR = ROOT / "data" / "processed" / "gmm"
OUT_DIR = ROOT / "models" / "hmm"

FEATURES = ["Mkt-RF", "SMB", "HML", "Yield_Slope", "Vol_21d"]


def load_real_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les variables non normalisées de train, validation et test."""
    train = pd.read_csv(DATA_DIR / "train_features.csv", index_col=0, parse_dates=True)[FEATURES]
    val = pd.read_csv(DATA_DIR / "validation_features.csv", index_col=0, parse_dates=True)[FEATURES]
    test = pd.read_csv(DATA_DIR / "test_features.csv", index_col=0, parse_dates=True)[FEATURES]
    return train.sort_index(), val.sort_index(), test.sort_index()


def check_crises(df_regimes: pd.DataFrame, k: int, split_name: str, windows: list[tuple[str, str, str]]) -> None:
    """Vérifie la proportion de jours classés dans le régime le plus volatil durant les crises."""
    top = k - 1
    print(f"\nVérification des crises ({split_name}, k={k}, régime crise = {top}) :")
    for label, start, end in windows:
        sub = df_regimes.loc[start:end, "regime"]
        if sub.empty:
            continue
        shares = sub.value_counts(normalize=True).reindex(range(k), fill_value=0.0).mul(100).round(1)
        print(f"  {label} ({len(sub)} j) : crise={shares[top]}% | répartition={shares.to_dict()}")


def main(refit_every: int = 126, n_init: int = 3, skip_existing: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train, val, test = load_real_splits()
    full = pd.concat([train, val, test]).sort_index()

    n_train = len(train)
    n_val = len(val)

    scaler_train = StandardScaler().fit(train)
    Z_train = scaler_train.transform(train)

    comp_path = OUT_DIR / "hmm_comparison.csv"
    if skip_existing and comp_path.exists():
        comp_df = pd.read_csv(comp_path).sort_values("BIC_train")
        best_k = int(comp_df.iloc[0]["n_states"])
        print(f"=== Résultats BIC existants réutilisés (meilleur k={best_k}) ===")
        train_models = {}
    else:
        bic_rows = []
        train_models = {}

        print("=== Sélection du nombre d'états HMM par BIC (TRAIN uniquement) ===")
        for k in (2, 3, 4):
            params, ll, _ = fit_hmm(Z_train, n_states=k, n_init=max(n_init, 5), seed=42)
            bic = hmm_bic(ll, n_train, k, len(FEATURES))
            train_models[k] = params

            p_train = forward_filter(Z_train, params)
            train_frame = to_regime_frame(p_train, train.index)
            train_frame.to_csv(OUT_DIR / f"train_regimes_hmm_{k}.csv")

            bic_rows.append(
                {
                    "n_states": k,
                    "log_likelihood_train": ll,
                    "BIC_train": bic,
                    "avg_duration_train": regime_durations(train_frame["regime"]),
                }
            )
            print(f"k={k} | LL={ll:.1f} | BIC={bic:.1f} | durées moy. train={bic_rows[-1]['avg_duration_train']}")

        comp_df = pd.DataFrame(bic_rows).sort_values("BIC_train")
        comp_df.to_csv(comp_path, index=False)
        best_k = int(comp_df.iloc[0]["n_states"])
        print(f"\nMeilleur HMM selon le BIC train : k={best_k}")

    print(f"\n=== Filtrage walk-forward sur VALIDATION + TEST (refit_every={refit_every}j, n_init={n_init}) ===")
    for k in (2, 3, 4):
        val_path = OUT_DIR / f"validation_regimes_hmm_{k}.csv"
        test_path = OUT_DIR / f"test_regimes_hmm_{k}.csv"
        if skip_existing and val_path.exists() and test_path.exists():
            print(f"\nHMM k={k} déjà présent, ignoré.")
            continue

        print(f"\nCalcul walk-forward pour HMM k={k}...")
        p_wf = walk_forward_filter(
            full,
            n_states=k,
            initial_train=n_train,
            refit_every=refit_every,
            n_init=n_init,
        )
        p_val = p_wf[n_train : n_train + n_val]
        p_test = p_wf[n_train + n_val :]

        val_frame = to_regime_frame(p_val, val.index)
        test_frame = to_regime_frame(p_test, test.index)

        val_frame.to_csv(val_path)
        test_frame.to_csv(test_path)

        print(f"  k={k} VALIDATION durées moy. : {regime_durations(val_frame['regime'])}")
        print(f"  k={k} TEST       durées moy. : {regime_durations(test_frame['regime'])}")

        if k == best_k or k == 3:
            train_frame = pd.read_csv(OUT_DIR / f"train_regimes_hmm_{k}.csv", index_col=0, parse_dates=True)
            check_crises(
                train_frame,
                k,
                "TRAIN",
                [("2008 (année)", "2008-01-01", "2008-12-31"), ("2008 (sept.-déc.)", "2008-09-01", "2008-12-31")],
            )
            check_crises(
                test_frame,
                k,
                "TEST",
                [("2020 (crash fév.-avr.)", "2020-02-20", "2020-04-30"), ("2022 (marché baissier)", "2022-01-01", "2022-12-31")],
            )

    if 3 in train_models:
        print("\nMatrice de transition (train, k=3) :")
        print(np.round(train_models[3]["transmat"], 4))
    print(f"\nSorties HMM sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HMM walk-forward sur données réelles.")
    parser.add_argument("--refit-every", type=int, default=126, help="Pas de ré-estimation en jours (défaut: 126).")
    parser.add_argument("--n-init", type=int, default=3, help="Nombre d'initialisations EM par bloc (défaut: 3).")
    parser.add_argument("--skip-existing", action="store_true", help="Ignore les modèles k déjà sauvegardés.")
    args = parser.parse_args()
    main(refit_every=args.refit_every, n_init=args.n_init, skip_existing=args.skip_existing)
