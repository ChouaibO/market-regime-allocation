"""HMM gaussien avec FILTRAGE (pas de lissage) et estimation walk-forward.

Idée clé : le régime à la date t n'utilise que les données jusqu'à t.
  - `hmmlearn.predict()` / `predict_proba()` font du LISSAGE (ils regardent
    toute la série, futur compris) : à ne PAS utiliser pour la stratégie.
  - `forward_filter()` ci-dessous implémente l'algorithme forward : filtrage.

Convention : la probabilité calculée à la date t (clôture) sert à décider
l'allocation de la période t+1.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.preprocessing import StandardScaler

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.models.Common import (
    chronological_split,
    evaluate_detection,
    load_synthetic,
    realized_vol_order,
    regime_durations,
    to_regime_frame,
    ROOT,
)


# ------------------------------------------------------------------
# Estimation
# ------------------------------------------------------------------
def fit_hmm(X, n_states, n_init=10, seed=42, returns=None):
    """Ajuste un HMM gaussien (covariance complète) avec plusieurs
    initialisations (EM tombe facilement dans des optima locaux).

    Retourne (params, log_vraisemblance, modèle hmmlearn).
    Les états sont triés par volatilité croissante pour que 0 = calme :
      - si `returns` (rendements quotidiens alignés sur X) est fourni, par
        volatilité réalisée du lendemain, pondérée par les probabilités
        filtrées sur la fenêtre d'estimation (`realized_vol_order`) ;
      - sinon par la trace de la covariance des variables normalisées.
    """
    best_model, best_ll = None, -np.inf
    for i in range(n_init):
        model = GaussianHMM(
            n_components=n_states,
            covariance_type="full",
            n_iter=300,
            tol=1e-4,
            min_covar=1e-6,
            random_state=seed + i,
        )
        try:
            model.fit(X)
            ll = model.score(X)
        except Exception:
            continue
        if np.isfinite(ll) and ll > best_ll:
            best_model, best_ll = model, ll

    if best_model is None:
        raise RuntimeError("Aucune initialisation n'a convergé.")

    if returns is not None:
        unsorted = {
            "startprob": best_model.startprob_,
            "transmat": best_model.transmat_,
            "means": best_model.means_,
            "covars": best_model.covars_,
        }
        order = realized_vol_order(forward_filter(X, unsorted), returns)
    else:
        order = np.argsort([np.trace(c) for c in best_model.covars_])
    params = {
        "startprob": best_model.startprob_[order],
        "transmat": best_model.transmat_[np.ix_(order, order)],
        "means": best_model.means_[order],
        "covars": best_model.covars_[order],
        "order": order,
    }
    return params, best_ll, best_model


def hmm_bic(log_likelihood, n_obs, n_states, n_features):
    """BIC = k*ln(n) - 2*ln(L). Plus bas = meilleur.
    Le nombre de paramètres inclut la matrice de transition."""
    k, d = n_states, n_features
    n_params = (k - 1) + k * (k - 1) + k * d + k * d * (d + 1) // 2
    return n_params * np.log(n_obs) - 2 * log_likelihood


# ------------------------------------------------------------------
# Filtrage (algorithme forward, en log pour la stabilité numérique)
# ------------------------------------------------------------------
def forward_filter(X, params):
    """P(régime_t | x_1, ..., x_t) pour chaque t. N'utilise QUE le passé."""
    k = len(params["means"])
    log_b = np.column_stack(
        [
            multivariate_normal.logpdf(
                X, mean=params["means"][j], cov=params["covars"][j],
                allow_singular=True,
            )
            for j in range(k)
        ]
    )
    log_a = np.log(params["transmat"] + 1e-300)

    n = len(X)
    alpha = np.empty((n, k))
    cur = np.log(params["startprob"] + 1e-300) + log_b[0]
    alpha[0] = cur - logsumexp(cur)
    for t in range(1, n):
        predicted = logsumexp(alpha[t - 1][:, None] + log_a, axis=0)  # prédiction
        cur = predicted + log_b[t]                                    # correction
        alpha[t] = cur - logsumexp(cur)
    return np.exp(alpha)


# ------------------------------------------------------------------
# Walk-forward : ré-estimation périodique avec le passé uniquement
# ------------------------------------------------------------------
def walk_forward_filter(X, n_states, initial_train, refit_every=63, n_init=5,
                        returns=None, window=None):
    """Pour chaque bloc [t0, t1) :
       1. normalisation + HMM estimés sur le passé strict : X[:t0] (fenêtre
          expansive, `window=None`) ou X[t0-window:t0] (fenêtre glissante) ;
       2. filtrage depuis le début de cette fenêtre jusqu'à t1, on garde les
          probabilités de [t0, t1).
    refit_every=63 jours ~ un trimestre.
    `returns` (optionnel) : rendements quotidiens alignés sur X, pour trier
    les états par volatilité réalisée à chaque ré-estimation.
    Retourne un tableau (n, k) ; NaN avant `initial_train`.
    """
    X = pd.DataFrame(X)
    n = len(X)
    if returns is not None:
        returns = np.asarray(returns, dtype=float)
    proba = np.full((n, n_states), np.nan)
    for t0 in range(initial_train, n, refit_every):
        t1 = min(t0 + refit_every, n)
        start = 0 if window is None else max(0, t0 - window)
        scaler = StandardScaler().fit(X.iloc[start:t0])
        Z = scaler.transform(X.iloc[start:t1])
        fit_len = t0 - start
        params, _, _ = fit_hmm(
            Z[:fit_len], n_states, n_init=n_init,
            returns=None if returns is None else returns[start:t0],
        )
        proba[t0:t1] = forward_filter(Z, params)[fit_len:]
    return proba


# ------------------------------------------------------------------
# Démonstration sur données synthétiques
# ------------------------------------------------------------------
def main():
    features = ["Market_Return", "Volatility_Factor"]
    df = load_synthetic()
    train, test = chronological_split(df)
    n_train = len(train)
    y_test = test["True_Regime"].values

    # --- 1. Choix du nombre d'états par BIC (train seulement) -------
    scaler = StandardScaler().fit(train[features])
    Z_train = scaler.transform(train[features])
    Z_all = scaler.transform(df[features])

    print("=== BIC (train) ===")
    models = {}
    ret_train = train["Market_Return"].to_numpy()
    for k in (2, 3, 4):
        params, ll, model = fit_hmm(Z_train, k, returns=ret_train)
        models[k] = (params, model)
        bic = hmm_bic(ll, len(Z_train), k, len(features))
        print(f"k={k}  log-vraisemblance={ll:.1f}  BIC={bic:.1f}")

    # --- 2. Comparaison filtrage / walk-forward / lissage (k=3) -----
    k = 3
    params, model = models[k]

    # a) filtrage avec modèle figé (estimé une fois sur le train)
    p_static = forward_filter(Z_all, params)[n_train:]

    # b) filtrage walk-forward (ré-estimation trimestrielle)
    p_wf = walk_forward_filter(
        df[features], k, initial_train=n_train, returns=df["Market_Return"]
    )[n_train:]

    # c) lissage : TRICHE, uniquement pour montrer l'écart
    p_smooth = model.predict_proba(Z_all)[:, params["order"]][n_train:]

    print("\n=== Détection sur le TEST (k=3) ===")
    for name, p in [
        ("Filtrage, modèle figé      ", p_static),
        ("Filtrage, walk-forward     ", p_wf),
        ("Lissage (triche, référence)", p_smooth),
    ]:
        pred = p.argmax(axis=1)
        print(name, evaluate_detection(y_test, pred),
              "durées moy.:", regime_durations(pred))

    # --- 3. Sauvegarde au format commun -----------------------------
    out_dir = ROOT / "models" / "hmm"
    out_dir.mkdir(parents=True, exist_ok=True)
    to_regime_frame(p_wf, test.index).to_csv(out_dir / "hmm_3_walkforward_synthetic.csv")
    print("\nSortie enregistrée dans", out_dir)

    print("\nMatrice de transition estimée (états triés par volatilité) :")
    print(np.round(params["transmat"], 3))


if __name__ == "__main__":
    main()