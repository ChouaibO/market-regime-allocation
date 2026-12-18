"""GMM (2 à 4 composantes) sur données réelles, avec ré-estimation walk-forward.

  - Variables lissées sur 21 jours (voir src/data/features.py) : sans
    dynamique, un GMM sur le rendement du jour classait surtout les jours
    selon leur rendement (épisodes de 2-3 jours, turnover extrême).
  - Diagnostic du nombre de composantes sur k = 2..6 : BIC sur TRAIN et
    log-vraisemblance moyenne sur VALIDATION (modèle estimé sur TRAIN).
  - TRAIN : probabilités du modèle estimé sur TRAIN.
  - VALIDATION et TEST : walk-forward, comme le HMM (normalisation et
    ré-estimation tous les `refit_every` jours sur le passé uniquement).
  - Composantes triées à chaque estimation par volatilité réalisée du
    lendemain (`realized_vol_order`) : 0 = calme, k-1 = crise.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.features import GMM_FEATURES as FEATURES
from src.models.Common import ROOT, load_model_selection, realized_vol_order, regime_durations, to_regime_frame

DATA_DIR = ROOT / "data" / "processed" / "gmm"
MODEL_DIR = ROOT / "models" / "gmm"

K_MODELS = (2, 3, 4)
K_DIAGNOSTIC = (2, 3, 4, 5, 6)

# Rendement quotidien servant à mesurer la volatilité réalisée des composantes
RETURN_COLUMN = "Mkt-RF"


def reorder_gmm(gmm: GaussianMixture, order: np.ndarray) -> GaussianMixture:
    """Permute les composantes d'un GMM ajusté."""
    gmm.weights_ = gmm.weights_[order]
    gmm.means_ = gmm.means_[order]
    gmm.covariances_ = gmm.covariances_[order]
    gmm.precisions_ = gmm.precisions_[order]
    gmm.precisions_cholesky_ = gmm.precisions_cholesky_[order]
    return gmm


def fit_sorted_gmm(
    X: pd.DataFrame, returns: np.ndarray, k: int, n_init: int = 10, seed: int = 42
) -> tuple[StandardScaler, GaussianMixture]:
    """Normalise et ajuste un GMM sur X (passé uniquement), puis trie ses
    composantes par volatilité réalisée du lendemain sur cette même fenêtre."""
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    gmm = GaussianMixture(
        n_components=k,
        covariance_type="full",
        n_init=n_init,
        max_iter=500,
        random_state=seed,
        reg_covar=1e-6,
    ).fit(Z)
    order = realized_vol_order(gmm.predict_proba(Z), returns)
    return scaler, reorder_gmm(gmm, order)


def walk_forward_gmm(
    X: pd.DataFrame,
    returns: np.ndarray,
    k: int,
    initial_train: int,
    refit_every: int = 126,
    n_init: int = 5,
    window: int | None = None,
) -> np.ndarray:
    """Probabilités (n, k) ; pour chaque bloc [t0, t1), modèle estimé sur
    X[:t0] (fenêtre expansive) ou X[t0-window:t0] (fenêtre glissante).
    NaN avant `initial_train`."""
    n = len(X)
    proba = np.full((n, k), np.nan)
    for t0 in range(initial_train, n, refit_every):
        t1 = min(t0 + refit_every, n)
        start = 0 if window is None else max(0, t0 - window)
        scaler, gmm = fit_sorted_gmm(X.iloc[start:t0], returns[start:t0], k, n_init=n_init)
        proba[t0:t1] = gmm.predict_proba(scaler.transform(X.iloc[t0:t1]))
    return proba


def check_crises(frames: dict[str, pd.DataFrame], k: int) -> None:
    """Part des jours en régime le plus volatil pendant les crises de 2008 et 2020."""
    top = k - 1
    periods = [
        ("2008 (sept.-déc.)", "train", "2008-09-01", "2008-12-31"),
        ("2020 (crash fév.-avr.)", "test", "2020-02-20", "2020-04-30"),
        ("2022 (marché baissier)", "test", "2022-01-01", "2022-12-31"),
    ]
    print(f"Vérification des crises - régime le plus volatil = {top}")
    for name, split, start, end in periods:
        labels = frames[split].loc[start:end, "regime"]
        if labels.empty:
            continue
        shares = labels.value_counts(normalize=True).reindex(range(k), fill_value=0.0).mul(100).round(1)
        print(f"  {name} : {len(labels)} jours | % en régime {top} = {shares[top]} | répartition (%) = {shares.to_dict()}")


def main(refit_every: int | None = None, n_init_wf: int = 5) -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    chosen = load_model_selection("GMM")
    refit_every = refit_every or chosen.get("refit_every", 126)
    window = chosen.get("window")
    print(f"Fenêtre : {'expansive' if window is None else f'glissante {window} j'}, "
          f"ré-estimation tous les {refit_every} jours ; k retenu sur la validation : {chosen.get('k', '-')}")

    data = {
        split: pd.read_csv(DATA_DIR / f"{split}_features.csv", index_col=0, parse_dates=True).sort_index()
        for split in ("train", "validation", "test")
    }
    train, val, test = data["train"], data["validation"], data["test"]
    full = pd.concat([train, val, test]).sort_index()
    n_train, n_val = len(train), len(val)
    ret_full = full[RETURN_COLUMN].to_numpy()
    ret_train = train[RETURN_COLUMN].to_numpy()

    rows = []
    for k in K_DIAGNOSTIC:
        scaler, gmm = fit_sorted_gmm(train[FEATURES], ret_train, k)
        Z_train = scaler.transform(train[FEATURES])
        Z_val = scaler.transform(val[FEATURES])
        row = {
            "n_components": k,
            "BIC_train": gmm.bic(Z_train),
            "AIC_train": gmm.aic(Z_train),
            "validation_log_likelihood": gmm.score(Z_val),
            "converged": gmm.converged_,
        }
        print(f"k={k} | BIC train={row['BIC_train']:.1f} | LL validation/obs={row['validation_log_likelihood']:.4f}")

        if k in K_MODELS:
            joblib.dump(gmm, MODEL_DIR / f"gmm_{k}_components.joblib")
            frames = {"train": to_regime_frame(gmm.predict_proba(Z_train), train.index)}

            proba_wf = walk_forward_gmm(
                full[FEATURES], ret_full, k, initial_train=n_train,
                refit_every=refit_every, n_init=n_init_wf, window=window,
            )
            frames["validation"] = to_regime_frame(proba_wf[n_train : n_train + n_val], val.index)
            frames["test"] = to_regime_frame(proba_wf[n_train + n_val :], test.index)

            for split, frame in frames.items():
                frame.to_csv(MODEL_DIR / f"{split}_regimes_gmm_{k}.csv")
                print(f"  {split:10s} durées moy. : {regime_durations(frame['regime'])}")
            row["avg_duration_validation"] = regime_durations(frames["validation"]["regime"])
            check_crises(frames, k)
        rows.append(row)

    results_df = pd.DataFrame(rows)
    results_df["selected_on_validation"] = results_df["n_components"] == chosen.get("k")
    results_df.to_csv(MODEL_DIR / "gmm_comparison.csv", index=False)

    best_bic = int(results_df.loc[results_df["BIC_train"].idxmin(), "n_components"])
    in_range = results_df[results_df["n_components"].isin(K_MODELS)]
    best_val = int(in_range.loc[in_range["validation_log_likelihood"].idxmax(), "n_components"])

    print("\n========== COMPARAISON FINALE ==========")
    print(results_df.drop(columns=["avg_duration_validation"], errors="ignore").to_string(index=False))
    print(f"\nBIC minimal pour k={best_bic} (plage 2-6) ; "
          f"meilleure vraisemblance de validation parmi 2-4 : k={best_val}")
    print("\nModèles et résultats sauvegardés dans :", MODEL_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GMM walk-forward sur données réelles.")
    parser.add_argument("--refit-every", type=int, default=None,
                        help="Par défaut : valeur choisie sur la validation (models/model_selection.json), sinon 126.")
    parser.add_argument("--n-init", type=int, default=5, help="Initialisations par ré-estimation walk-forward.")
    args = parser.parse_args()
    main(refit_every=args.refit_every, n_init_wf=args.n_init)
