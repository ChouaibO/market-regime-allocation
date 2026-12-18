"""Application du HMM gaussien (2 à 4 états) aux données réelles Fama-French + FRED.

Respecte strictement la séparation chronologique et le principe anti-fuite :
  - Diagnostic du nombre d'états sur k = 2..6 : BIC sur `train` et
    log-vraisemblance prédictive de `validation` (modèle estimé sur `train`,
    validation filtrée à la suite du train). Le BIC décroît avec k ; la
    vraisemblance hors échantillon est le critère retenu, parmi k = 2..4.
  - Probabilités sur `train` par filtrage causal (`forward_filter`).
  - Probabilités sur `validation` et `test` par filtrage walk-forward
    (`walk_forward_filter`), avec normalisation et ré-estimation périodique
    exclusivement sur le passé disponible.
  - États triés à chaque estimation par volatilité réalisée du lendemain
    (`realized_vol_order`), comme les autres modèles.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import HMM_FEATURES as FEATURES
from src.models.Common import ROOT, load_model_selection, regime_durations, to_regime_frame
from src.models.Hmm import fit_hmm, forward_filter, hmm_bic, walk_forward_filter

DATA_DIR = ROOT / "data" / "processed" / "gmm"
OUT_DIR = ROOT / "models" / "hmm"

K_MODELS = (2, 3, 4)          # modèles produits (plage du cahier des charges)
K_DIAGNOSTIC = (2, 3, 4, 5, 6)  # plage élargie pour le diagnostic BIC / validation


def load_real_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les variables non normalisées de train, validation et test."""
    out = []
    for split in ("train", "validation", "test"):
        df = pd.read_csv(DATA_DIR / f"{split}_features.csv", index_col=0, parse_dates=True)
        out.append(df[FEATURES].sort_index())
    return tuple(out)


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


def main(refit_every: int | None = None, n_init: int = 3) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chosen = load_model_selection("HMM")
    refit_every = refit_every or chosen.get("refit_every", 126)
    window = chosen.get("window")
    print(f"Fenêtre : {'expansive' if window is None else f'glissante {window} j'}, "
          f"ré-estimation tous les {refit_every} jours ; k retenu sur la validation : {chosen.get('k', '-')}")
    train, val, test = load_real_splits()
    full = pd.concat([train, val, test]).sort_index()

    n_train = len(train)
    n_val = len(val)

    scaler_train = StandardScaler().fit(train)
    Z_train = scaler_train.transform(train)
    Z_trval = scaler_train.transform(pd.concat([train, val]))
    ret_train = train["Mkt-RF"].to_numpy()

    rows = []
    print("=== Nombre d'états : BIC (train) et log-vraisemblance de validation ===")
    for k in K_DIAGNOSTIC:
        params, ll, model = fit_hmm(Z_train, n_states=k, n_init=max(n_init, 5), seed=42, returns=ret_train)
        bic = hmm_bic(ll, n_train, k, len(FEATURES))
        # Vraisemblance prédictive : log p(validation | train), par observation
        val_ll = (model.score(Z_trval) - ll) / n_val

        row = {
            "n_states": k,
            "log_likelihood_train": ll,
            "BIC_train": bic,
            "validation_log_likelihood": val_ll,
        }
        if k in K_MODELS:
            p_train = forward_filter(Z_train, params)
            train_frame = to_regime_frame(p_train, train.index)
            train_frame.to_csv(OUT_DIR / f"train_regimes_hmm_{k}.csv")
            row["avg_duration_train"] = regime_durations(train_frame["regime"])
            if k == 3:
                transmat_3 = params["transmat"]
        rows.append(row)
        print(f"k={k} | LL train={ll:.1f} | BIC={bic:.1f} | LL validation/obs={val_ll:.4f}")

    comp_df = pd.DataFrame(rows)
    comp_df["selected_on_validation"] = comp_df["n_states"] == chosen.get("k")
    comp_df.to_csv(OUT_DIR / "hmm_comparison.csv", index=False)
    best_bic = int(comp_df.loc[comp_df["BIC_train"].idxmin(), "n_states"])
    in_range = comp_df[comp_df["n_states"].isin(K_MODELS)]
    best_val = int(in_range.loc[in_range["validation_log_likelihood"].idxmax(), "n_states"])
    print(f"\nBIC minimal pour k={best_bic} (plage 2-6) ; "
          f"meilleure vraisemblance de validation parmi 2-4 : k={best_val}")

    print(f"\n=== Filtrage walk-forward sur VALIDATION + TEST (refit_every={refit_every}j, n_init={n_init}) ===")
    for k in K_MODELS:
        print(f"\nCalcul walk-forward pour HMM k={k}...")
        p_wf = walk_forward_filter(
            full,
            n_states=k,
            initial_train=n_train,
            refit_every=refit_every,
            n_init=n_init,
            returns=full["Mkt-RF"],
            window=window,
        )
        val_frame = to_regime_frame(p_wf[n_train : n_train + n_val], val.index)
        test_frame = to_regime_frame(p_wf[n_train + n_val :], test.index)

        val_frame.to_csv(OUT_DIR / f"validation_regimes_hmm_{k}.csv")
        test_frame.to_csv(OUT_DIR / f"test_regimes_hmm_{k}.csv")

        print(f"  k={k} VALIDATION durées moy. : {regime_durations(val_frame['regime'])}")
        print(f"  k={k} TEST       durées moy. : {regime_durations(test_frame['regime'])}")

        if k in (best_val, 3):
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

    print("\nMatrice de transition (train, k=3) :")
    print(np.round(transmat_3, 4))
    print(f"\nSorties HMM sauvegardées dans : {OUT_DIR}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HMM walk-forward sur données réelles.")
    parser.add_argument("--refit-every", type=int, default=None,
                        help="Pas de ré-estimation (défaut : valeur choisie sur la validation, sinon 126).")
    parser.add_argument("--n-init", type=int, default=3, help="Nombre d'initialisations EM par bloc (défaut: 3).")
    args = parser.parse_args()
    main(refit_every=args.refit_every, n_init=args.n_init)
