"""Règles d'allocation conditionnelle aux régimes (strictement causales)."""

import numpy as np
import pandas as pd


DEFAULT_REGIME_WEIGHTS: dict[int, list[float]] = {
    2: [1.0, 0.2],
    3: [1.0, 0.5, 0.0],
    4: [1.0, 0.7, 0.3, 0.0],
}


def extract_proba_matrix(regime_df: pd.DataFrame) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Extrait la matrice (n, k) des probabilités depuis le format commun.

    Si les colonnes `proba_0..proba_{k-1}` sont absentes, construit un encodage
    one-hot à partir de la colonne `regime`.
    """
    df = regime_df.sort_index()
    proba_cols = sorted(
        [c for c in df.columns if c.startswith("proba_")],
        key=lambda c: int(c.split("_")[1]),
    )
    if proba_cols:
        proba = df[proba_cols].to_numpy(dtype=float, copy=True)
        row_sums = proba.sum(axis=1, keepdims=True)
        valid = row_sums.ravel() > 0
        proba[valid] = proba[valid] / row_sums[valid]
        return proba, df.index

    if "regime" not in df.columns:
        raise ValueError("regime_df doit contenir 'regime' ou des colonnes 'proba_*'.")

    regimes = df["regime"].astype(int).to_numpy()
    k = int(regimes.max()) + 1
    proba = np.eye(k, dtype=float)[regimes]
    return proba, df.index


def weights_from_fixed_allocation(
    regime_df: pd.DataFrame,
    regime_weights: list[float] | dict[int, float] | None = None,
    use_proba: bool = True,
    smooth_alpha: float | None = None,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
) -> pd.Series:
    """Calcule la pondération cible en actions à la clôture de chaque date t.

    Convention : la pondération calculée à t est appliquée au rendement de t+1
    (le décalage d'un jour est appliqué dans `run_backtest`).
    """
    proba, index = extract_proba_matrix(regime_df)
    k = proba.shape[1]

    if regime_weights is None:
        if k in DEFAULT_REGIME_WEIGHTS:
            w_vec = np.asarray(DEFAULT_REGIME_WEIGHTS[k], dtype=float)
        else:
            w_vec = np.linspace(max_weight, min_weight, k)
    elif isinstance(regime_weights, dict):
        w_vec = np.asarray([regime_weights[j] for j in range(k)], dtype=float)
    else:
        w_vec = np.asarray(regime_weights, dtype=float)
        if len(w_vec) != k:
            raise ValueError(
                f"Longueur de regime_weights ({len(w_vec)}) != nombre de régimes ({k})."
            )

    if use_proba:
        raw_weights = proba @ w_vec
    else:
        hard_regimes = proba.argmax(axis=1)
        raw_weights = w_vec[hard_regimes]

    series = pd.Series(raw_weights, index=index, name="target_weight")
    if smooth_alpha is not None:
        if not 0 < smooth_alpha <= 1:
            raise ValueError("smooth_alpha doit être dans (0, 1].")
        series = series.ewm(alpha=smooth_alpha, adjust=False).mean()

    return series.clip(lower=min_weight, upper=max_weight)


def _solve_regime_weights_from_history(
    excess_returns: pd.Series,
    regime_at_prev_close: pd.Series,
    k: int,
    method: str,
    risk_aversion: float,
    vol_target: float,
    min_weight: float,
    max_weight: float,
    min_obs: int,
    fallback_weights: np.ndarray,
) -> np.ndarray:
    """Estime les poids actions par régime à partir d'un historique strictement passé.

    Conditionne le rendement excédentaire `Mkt-RF` à la date t sur le régime
    connu à la clôture de t-1 (`regime_at_prev_close`), ce qui correspond
    exactement au rendement capturé lors de la détention du régime j.

    - "mean_variance" : w_j = mu_j / (gamma * sigma_j^2).
    - "vol_target" : ciblage de volatilité pur, w_j = vol_target / sigma_j.
      Seule la variance intervient (bien mieux estimée que la moyenne, qui
      peut être positive en « crise » à cause des rebonds) et le résultat ne
      dépend pas de l'ordre des régimes. Un régime trop peu observé reçoit le
      poids calculé avec la volatilité de tout l'historique.
    """
    aligned = pd.DataFrame(
        {"excess": excess_returns, "regime": regime_at_prev_close}
    ).dropna()

    w_out = fallback_weights.copy()
    if method == "vol_target" and len(aligned) > 1:
        all_var = float(aligned["excess"].var(ddof=1))
        if all_var > 1e-12:
            base = vol_target / np.sqrt(all_var * 252.0)
            w_out = np.full(k, float(np.clip(base, min_weight, max_weight)))

    for j in range(k):
        grp = aligned.loc[aligned["regime"] == j, "excess"]
        if len(grp) < min_obs:
            continue
        mu_daily = float(grp.mean())
        var_daily = float(grp.var(ddof=1))
        if var_daily <= 1e-12:
            continue

        if method == "mean_variance":
            # w* = mu / (gamma * sigma^2) (invariant à l'annualisation)
            w_j = mu_daily / (risk_aversion * var_daily)
        elif method == "vol_target":
            w_j = vol_target / np.sqrt(var_daily * 252.0)
        else:
            raise ValueError(f"Méthode inconnue : {method}")

        w_out[j] = float(np.clip(w_j, min_weight, max_weight))

    return w_out


def causal_empirical_weights(
    train_returns: pd.DataFrame,
    train_regimes: pd.DataFrame,
    eval_returns: pd.DataFrame,
    eval_regimes: pd.DataFrame,
    method: str = "mean_variance",
    risk_aversion: float = 3.0,
    vol_target: float = 0.10,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    min_obs: int = 30,
    expanding: bool = True,
    refit_every: int = 21,
    use_proba: bool = True,
) -> pd.Series:
    """Estime l'allocation par régime sans fuite de données.

    - Si `expanding=False` : calibre les poids de chaque régime uniquement sur
      `(train_returns, train_regimes)`, puis les applique aux probabilités filtrées
      de `eval_regimes`.
    - Si `expanding=True` : ré-estime les poids par régime tous les `refit_every`
      jours de bourse en n'utilisant que les données jusqu'à la date t-1 (train +
      historique passé de l'évaluation).
    """
    proba_eval, eval_index = extract_proba_matrix(eval_regimes)
    k = proba_eval.shape[1]

    if k in DEFAULT_REGIME_WEIGHTS:
        fallback = np.asarray(DEFAULT_REGIME_WEIGHTS[k], dtype=float)
    else:
        fallback = np.linspace(max_weight, min_weight, k)

    train_reg_series = train_regimes["regime"].sort_index()
    eval_reg_series = eval_regimes["regime"].sort_index()

    if not expanding:
        w_vec = _solve_regime_weights_from_history(
            excess_returns=train_returns["Mkt-RF"],
            regime_at_prev_close=train_reg_series.shift(1),
            k=k,
            method=method,
            risk_aversion=risk_aversion,
            vol_target=vol_target,
            min_weight=min_weight,
            max_weight=max_weight,
            min_obs=min_obs,
            fallback_weights=fallback,
        )
        raw = proba_eval @ w_vec if use_proba else w_vec[proba_eval.argmax(axis=1)]
        return pd.Series(raw, index=eval_index, name="target_weight").clip(
            min_weight, max_weight
        )

    # Mode expanding strictement causal : à la date t, on n'utilise que <= t
    # pour estimer les paramètres de décision à la clôture de t (pour t+1).
    full_excess = pd.concat(
        [train_returns["Mkt-RF"], eval_returns["Mkt-RF"]]
    ).sort_index()
    full_excess = full_excess[~full_excess.index.duplicated(keep="last")]

    full_reg = pd.concat([train_reg_series, eval_reg_series]).sort_index()
    full_reg = full_reg[~full_reg.index.duplicated(keep="last")]
    full_reg_lag = full_reg.shift(1)

    n_eval = len(eval_index)
    out_weights = np.empty(n_eval, dtype=float)
    current_w_vec = fallback.copy()

    for i, dt in enumerate(eval_index):
        if i % refit_every == 0:
            hist_excess = full_excess.loc[:dt]
            hist_reg_lag = full_reg_lag.loc[:dt]
            current_w_vec = _solve_regime_weights_from_history(
                excess_returns=hist_excess,
                regime_at_prev_close=hist_reg_lag,
                k=k,
                method=method,
                risk_aversion=risk_aversion,
                vol_target=vol_target,
                min_weight=min_weight,
                max_weight=max_weight,
                min_obs=min_obs,
                fallback_weights=fallback,
            )
        if use_proba:
            out_weights[i] = float(proba_eval[i] @ current_w_vec)
        else:
            out_weights[i] = float(current_w_vec[proba_eval[i].argmax()])

    return pd.Series(out_weights, index=eval_index, name="target_weight").clip(
        min_weight, max_weight
    )


def static_60_40_weights(
    index: pd.DatetimeIndex, equity_weight: float = 0.60
) -> pd.Series:
    """Pondération cible constante (benchmark 60/40 statique)."""
    return pd.Series(equity_weight, index=index, name="target_weight")


def buy_and_hold_weights(index: pd.DatetimeIndex) -> pd.Series:
    """Pondération cible 100% actions."""
    return pd.Series(1.0, index=index, name="target_weight")
