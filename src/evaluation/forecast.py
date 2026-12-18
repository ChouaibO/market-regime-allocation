"""Prévision de la variance du lendemain et test de Diebold–Mariano.

Chaque modèle de régimes fournit une prévision de la variance du rendement
du lendemain : la moyenne, pondérée par les probabilités des régimes à la
clôture de t, du carré du rendement excédentaire observé le lendemain des
jours passés dans chaque régime (estimée sur le passé uniquement). La
référence est la moyenne des carrés des 21 derniers rendements.

Cible : r_{t+1}^2, carré du rendement excédentaire du lendemain.
Pertes : MSE, MAE (cours, p. 208) et QLIKE = log(f) + y / f, robuste au
bruit de r^2 comme mesure de la variance (Patton, 2011).
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.backtest.strategies import extract_proba_matrix


def regime_variance_forecast(
    hist_regimes: pd.DataFrame,
    eval_regimes: pd.DataFrame,
    excess: pd.Series,
    refit_every: int = 21,
    min_obs: int = 30,
) -> pd.Series:
    """Prévision faite à la clôture de t de r_{t+1}^2, pour chaque t de `eval_regimes`.

    Le moment d'ordre 2 de chaque régime j est la moyenne de r_s^2 sur les
    dates s <= t où le régime connu en s-1 était j ; il est ré-estimé tous
    les `refit_every` jours. Un régime vu moins de `min_obs` fois reçoit le
    moment de tout l'historique. Aucune donnée postérieure à t n'est utilisée.
    """
    full_reg = pd.concat([hist_regimes, eval_regimes]).sort_index()
    full_reg = full_reg[~full_reg.index.duplicated(keep="last")]
    proba_eval, eval_index = extract_proba_matrix(eval_regimes)
    k = proba_eval.shape[1]

    sq = (excess.astype(float) ** 2).reindex(full_reg.index)
    reg_lag = full_reg["regime"].shift(1)

    out = np.empty(len(eval_index))
    moments = np.full(k, np.nan)
    for i, dt in enumerate(eval_index):
        if i % refit_every == 0:
            hist = pd.DataFrame({"sq": sq.loc[:dt], "reg": reg_lag.loc[:dt]}).dropna()
            overall = float(hist["sq"].mean())
            grouped = hist.groupby("reg")["sq"].agg(["mean", "size"])
            moments = np.full(k, overall)
            for j in range(k):
                if j in grouped.index and grouped.loc[j, "size"] >= min_obs:
                    moments[j] = grouped.loc[j, "mean"]
        out[i] = float(proba_eval[i] @ moments)
    return pd.Series(out, index=eval_index, name="forecast")


def rolling_variance_forecast(excess: pd.Series, window: int = 21) -> pd.Series:
    """Référence : moyenne des carrés des `window` derniers rendements (jusqu'à t)."""
    return (excess.astype(float) ** 2).rolling(window).mean().rename("forecast")


def realized_target(excess: pd.Series) -> pd.Series:
    """Cible alignée sur la date de prévision : r_{t+1}^2 placé en t."""
    return (excess.astype(float) ** 2).shift(-1).rename("target")


def forecast_losses(target: pd.Series, forecast: pd.Series) -> pd.DataFrame:
    """Pertes quotidiennes MSE, MAE et QLIKE (dates communes, sans NaN)."""
    y, f = target.align(forecast, join="inner")
    ok = y.notna() & f.notna() & (f > 0)
    y, f = y[ok], f[ok]
    return pd.DataFrame(
        {"MSE": (y - f) ** 2, "MAE": (y - f).abs(), "QLIKE": np.log(f) + y / f},
        index=y.index,
    )


def diebold_mariano(
    loss_1: pd.Series, loss_2: pd.Series, h: int = 1, hac_lags: int | None = None
) -> dict[str, float]:
    """Test de Diebold–Mariano (cours, p. 214-215) sur d_t = L1_t - L2_t.

    DM < 0 : le modèle 1 a la plus petite perte ; DM > 0 : le modèle 2.
    - `dm`, `p_value` : formule du cours, Var(d̄) = (γ0 + 2 Σ_{k<h} γk) / T.
    - `dm_hac`, `p_value_hac` : variance de Newey–West avec `hac_lags`
      retards (par défaut floor(4 (T/100)^(2/9))), car les écarts de perte
      sur la variance sont autocorrélés (grappes de volatilité).
    """
    d = (loss_1 - loss_2).dropna().to_numpy(dtype=float)
    t = len(d)
    if t < 10:
        raise ValueError("Trop peu d'observations pour le test de Diebold–Mariano.")
    d_bar = d.mean()
    dc = d - d_bar

    def autocov(lag: int) -> float:
        return float(np.dot(dc[lag:], dc[: t - lag]) / t)

    var_course = (autocov(0) + 2.0 * sum(autocov(lag) for lag in range(1, h))) / t
    if hac_lags is None:
        hac_lags = int(np.floor(4.0 * (t / 100.0) ** (2.0 / 9.0)))
    var_hac = autocov(0) + 2.0 * sum(
        (1.0 - lag / (hac_lags + 1.0)) * autocov(lag) for lag in range(1, hac_lags + 1)
    )
    var_hac /= t

    dm = d_bar / np.sqrt(var_course) if var_course > 0 else np.nan
    dm_hac = d_bar / np.sqrt(var_hac) if var_hac > 0 else np.nan
    return {
        "mean_loss_diff": float(d_bar),
        "dm": float(dm),
        "p_value": float(2.0 * norm.sf(abs(dm))),
        "dm_hac": float(dm_hac),
        "p_value_hac": float(2.0 * norm.sf(abs(dm_hac))),
        "hac_lags": hac_lags,
        "n_obs": t,
    }
