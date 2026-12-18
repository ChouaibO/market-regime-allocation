"""Métriques de performance, risque et drawdown pour le backtest."""

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def compute_drawdown(returns: pd.Series) -> pd.Series:
    """Calcule la série de drawdown relatif à partir des rendements quotidiens.

    Le capital initial (base 1.0) compte comme premier plus haut : une perte
    dès le premier jour est bien un drawdown.
    """
    wealth = (1.0 + returns.astype(float)).cumprod()
    running_max = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / running_max - 1.0
    drawdown.name = "drawdown"
    return drawdown


def max_drawdown_duration(drawdown: pd.Series) -> int:
    """Durée maximale (en jours de bourse) passée sous le plus haut précédent."""
    underwater = drawdown < 0
    if not underwater.any():
        return 0
    groups = (~underwater).cumsum()
    durations = underwater.groupby(groups).sum()
    return int(durations.max())


def compute_performance_metrics(
    returns: pd.Series,
    rf: pd.Series | None = None,
    weights: pd.Series | None = None,
    turnover: pd.Series | None = None,
    costs: pd.Series | None = None,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Calcule les indicateurs de performance et de risque d'une stratégie."""
    r = returns.dropna().astype(float)
    n_days = len(r)
    if n_days == 0:
        raise ValueError("La série de rendements est vide.")

    wealth = (1.0 + r).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    years = n_days / trading_days
    cagr = float(wealth.iloc[-1] ** (1.0 / years) - 1.0) if wealth.iloc[-1] > 0 else -1.0

    ann_return = float(r.mean() * trading_days)
    ann_vol = float(r.std(ddof=1) * np.sqrt(trading_days)) if n_days > 1 else 0.0

    if rf is not None:
        rf_aligned = rf.reindex(r.index).fillna(0.0).astype(float)
        excess = r - rf_aligned
    else:
        excess = r

    excess_std = float(excess.std(ddof=1)) if n_days > 1 else 0.0
    sharpe = (
        float((excess.mean() / excess_std) * np.sqrt(trading_days))
        if excess_std > 0
        else np.nan
    )

    downside = np.minimum(excess.values, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2)) * np.sqrt(trading_days))
    sortino = (
        float((excess.mean() * trading_days) / downside_dev)
        if downside_dev > 0
        else np.nan
    )

    dd = compute_drawdown(r)
    max_dd = float(dd.min())
    max_dd_days = max_drawdown_duration(dd)
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan

    var_95 = float(np.quantile(r.values, 0.05))
    tail = r.values[r.values <= var_95]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else var_95

    metrics = {
        "n_days": float(n_days),
        "total_return": total_return,
        "cagr": cagr,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "max_dd_duration_days": float(max_dd_days),
        "calmar": calmar,
        "var_95": var_95,
        "cvar_95": cvar_95,
    }

    if weights is not None:
        w = weights.reindex(r.index).dropna()
        metrics["avg_equity_weight"] = float(w.mean()) if len(w) > 0 else np.nan

    if turnover is not None:
        t = turnover.reindex(r.index).fillna(0.0)
        metrics["ann_turnover"] = float(t.mean() * trading_days)
        metrics["rebalance_count"] = float((t > 1e-12).sum())

    if costs is not None:
        c = costs.reindex(r.index).fillna(0.0)
        metrics["total_cost"] = float(c.sum())

    return metrics


def summarize_comparison(
    results: list,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Construit un tableau comparatif à partir d'une liste de BacktestResult."""
    rows = []
    for res in results:
        row = {"strategy": res.name}
        row.update(res.metrics)
        rows.append(row)
    df = pd.DataFrame(rows).set_index("strategy")
    return df


def regime_breakdown(
    returns: pd.Series,
    rf: pd.Series,
    active_regimes: pd.Series,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> pd.DataFrame:
    """Statistiques réalisées par régime actif (régime décalé d'un jour, i.e. causal)."""
    aligned = pd.DataFrame(
        {
            "return": returns,
            "rf": rf.reindex(returns.index).fillna(0.0),
            "regime": active_regimes.reindex(returns.index),
        }
    ).dropna()

    rows = []
    for reg, grp in aligned.groupby("regime"):
        m = compute_performance_metrics(
            grp["return"], rf=grp["rf"], trading_days=trading_days
        )
        m["regime"] = int(reg)
        m["share_pct"] = len(grp) / len(aligned) * 100.0
        rows.append(m)

    if not rows:
        return pd.DataFrame()

    cols = [
        "regime",
        "n_days",
        "share_pct",
        "ann_return",
        "ann_vol",
        "sharpe",
        "max_drawdown",
    ]
    return pd.DataFrame(rows)[cols].set_index("regime").sort_index()


# ------------------------------------------------------------------
# Incertitude statistique : bootstrap par blocs
# ------------------------------------------------------------------
def block_bootstrap_indices(
    n: int, n_boot: int = 2000, block: int = 21, seed: int = 12345
) -> np.ndarray:
    """Indices (n_boot, n) d'un bootstrap circulaire par blocs.

    Les rendements quotidiens ne sont pas indépendants (la volatilité forme des
    grappes) : on tire des blocs de `block` jours consécutifs plutôt que des
    jours isolés. Les mêmes indices servent à toutes les stratégies, pour que
    les comparaisons soient appariées (mêmes jours tirés).
    """
    if n <= 0 or block <= 0 or n_boot <= 0:
        raise ValueError("n, block et n_boot doivent être strictement positifs.")
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]) % n
    return idx.reshape(n_boot, -1)[:, :n]


def _sharpe_rows(excess: np.ndarray, trading_days: int) -> np.ndarray:
    sd = excess.std(axis=-1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return excess.mean(axis=-1) / sd * np.sqrt(trading_days)


def sharpe_difference_ci(
    excess_a: pd.Series,
    excess_b: pd.Series,
    indices: np.ndarray,
    alpha: float = 0.05,
    trading_days: int = TRADING_DAYS_PER_YEAR,
) -> dict[str, float]:
    """Écart de Sharpe (a - b) et son intervalle de confiance bootstrap.

    `indices` vient de `block_bootstrap_indices(len(excess_a))`. Les deux
    séries doivent couvrir les mêmes dates. Retourne l'écart observé, les
    bornes de l'intervalle à 1 - alpha et la part des tirages où a <= b.
    """
    a, b = excess_a.align(excess_b, join="inner")
    if len(a) != indices.shape[1]:
        raise ValueError("Les indices bootstrap ne correspondent pas à la longueur des séries.")
    a_v = a.to_numpy(dtype=float)
    b_v = b.to_numpy(dtype=float)
    point = float(_sharpe_rows(a_v, trading_days) - _sharpe_rows(b_v, trading_days))
    diffs = _sharpe_rows(a_v[indices], trading_days) - _sharpe_rows(b_v[indices], trading_days)
    low, high = np.nanquantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
    return {
        "sharpe_diff": point,
        "sharpe_diff_ci_low": float(low),
        "sharpe_diff_ci_high": float(high),
        "share_boot_not_better": float(np.mean(diffs <= 0.0)),
    }
