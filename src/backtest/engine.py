"""Moteur de backtest quotidien sans fuite de données."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.metrics import (
    TRADING_DAYS_PER_YEAR,
    compute_drawdown,
    compute_performance_metrics,
)


@dataclass
class BacktestResult:
    """Résultat complet d'un backtest journalier."""

    name: str
    equity_curve: pd.Series
    returns: pd.Series
    excess_returns: pd.Series
    rf: pd.Series
    target_weights: pd.Series
    executed_weights: pd.Series
    drifted_weights: pd.Series
    turnover: pd.Series
    costs: pd.Series
    drawdown: pd.Series
    metrics: dict[str, float]


def run_backtest(
    returns_df: pd.DataFrame,
    target_weights_at_close: pd.Series,
    name: str = "Strategy",
    cost_bps: float = 5.0,
    rebalance_threshold: float = 0.0,
    rebalance_freq: str = "daily",
    initial_capital: float = 1.0,
    min_weight: float = 0.0,
    max_weight: float = 1.0,
    trading_days: int = TRADING_DAYS_PER_YEAR,
    execution_lag: int = 1,
) -> BacktestResult:
    """Exécute un backtest journalier strictement causal entre actions et actif sans risque.

    Paramètres
    ----------
    returns_df : DataFrame indexé par date contenant `Mkt-RF` et `RF` (en décimal).
        Le rendement total des actions est `Mkt-RF + RF` et celui du sans-risque est `RF`.
    target_weights_at_close : Series indexée par date donnant le poids cible en actions
        décidé à la clôture de la date t (appliqué à la séance t+1 via `shift(1)`).
        Une valeur manquante signifie « pas de nouvelle décision » : la position
        dérivée est conservée, sans transaction.
    cost_bps : coût proportionnel de transaction par unité de turnover, en points de base
        (ex. 5.0 bps = 0.05 % = 0.0005 par dollar échangé).
    rebalance_threshold : seuil minimal |w_cible - w_dérivé| pour déclencher un
        rebalancement (0.0 = rebalancement à chaque date autorisée).
    rebalance_freq : "daily" ou "monthly" (rebalancement uniquement le 1er jour de
        bourse du mois en mode "monthly", utile pour un 60/40 statique mensuel).
    execution_lag : nombre de séances entre la décision et le rendement capturé.
        1 (défaut) : décision à la clôture de t, exécutée à ce même cours de
        clôture, rendement de t+1. C'est légèrement optimiste, car le cours qui
        sert à calculer le régime sert aussi à l'exécution. 2 : exécution à la
        clôture suivante (test de robustesse).
    """
    if "Mkt-RF" not in returns_df.columns or "RF" not in returns_df.columns:
        raise ValueError("returns_df doit contenir les colonnes 'Mkt-RF' et 'RF'.")
    if rebalance_freq not in ("daily", "monthly"):
        raise ValueError("rebalance_freq doit être 'daily' ou 'monthly'.")
    if cost_bps < 0:
        raise ValueError("cost_bps doit être positif ou nul.")
    if not isinstance(execution_lag, (int, np.integer)) or execution_lag < 1:
        raise ValueError("execution_lag doit être un entier >= 1.")

    df = returns_df[["Mkt-RF", "RF"]].sort_index().copy()
    w_decision = (
        target_weights_at_close.sort_index()
        .reindex(df.index)
        .clip(lower=min_weight, upper=max_weight)
    )

    # Anti-fuite : la décision à la clôture de t-lag s'applique au rendement de t.
    # Le backtest couvre la période entre la première et la dernière décision
    # disponibles. Une date sans décision à l'intérieur de cette période n'est
    # pas retirée (son rendement compte) : la position dérivée est conservée.
    w_shifted = w_decision.shift(execution_lag)
    first_valid = w_shifted.first_valid_index()
    last_valid = w_shifted.last_valid_index()
    if first_valid is None:
        raise ValueError("Aucune date commune après décalage causal shift(1).")
    w_shifted = w_shifted.loc[first_valid:last_valid]
    df = df.loc[first_valid:last_valid]

    r_rf = df["RF"].to_numpy(dtype=float)
    r_eq = (df["Mkt-RF"] + df["RF"]).to_numpy(dtype=float)
    w_target = w_shifted.to_numpy(dtype=float)
    dates = df.index
    n = len(dates)

    cost_rate = cost_bps / 10_000.0
    is_month_start = np.zeros(n, dtype=bool)
    if rebalance_freq == "monthly" and n > 0:
        months = dates.to_period("M")
        is_month_start[0] = True
        is_month_start[1:] = months[1:] != months[:-1]

    w_exec = np.empty(n, dtype=float)
    w_drift_arr = np.empty(n, dtype=float)
    turnover_arr = np.zeros(n, dtype=float)
    costs_arr = np.zeros(n, dtype=float)
    ret_arr = np.empty(n, dtype=float)
    wealth_arr = np.empty(n, dtype=float)

    wealth = float(initial_capital)
    # Initialisation au poids cible du premier jour sans coût d'entrée artificiel.
    w_prev_drift = float(w_target[0])

    for t in range(n):
        w_drift_arr[t] = w_prev_drift
        allow_rebal = (rebalance_freq == "daily") or is_month_start[t]

        has_decision = not np.isnan(w_target[t])

        if (
            has_decision
            and allow_rebal
            and abs(w_target[t] - w_prev_drift) > rebalance_threshold
        ):
            w_t = float(w_target[t])
        else:
            w_t = w_prev_drift

        trade = abs(w_t - w_prev_drift)
        cost_t = trade * cost_rate
        gross_ret = w_t * r_eq[t] + (1.0 - w_t) * r_rf[t]
        net_ret = (1.0 - cost_t) * (1.0 + gross_ret) - 1.0

        wealth *= 1.0 + net_ret

        w_exec[t] = w_t
        turnover_arr[t] = trade
        costs_arr[t] = cost_t
        ret_arr[t] = net_ret
        wealth_arr[t] = wealth

        denom = 1.0 + gross_ret
        if denom > 0:
            w_prev_drift = float(np.clip(w_t * (1.0 + r_eq[t]) / denom, min_weight, max_weight))
        else:
            w_prev_drift = w_t

    returns_s = pd.Series(ret_arr, index=dates, name="return")
    rf_s = pd.Series(r_rf, index=dates, name="RF")
    excess_s = pd.Series(ret_arr - r_rf, index=dates, name="excess_return")
    equity_s = pd.Series(wealth_arr, index=dates, name="equity_curve")
    target_s = pd.Series(w_target, index=dates, name="target_weight")
    exec_s = pd.Series(w_exec, index=dates, name="executed_weight")
    drift_s = pd.Series(w_drift_arr, index=dates, name="drifted_weight")
    turnover_s = pd.Series(turnover_arr, index=dates, name="turnover")
    costs_s = pd.Series(costs_arr, index=dates, name="cost")
    dd_s = compute_drawdown(returns_s)

    metrics = compute_performance_metrics(
        returns=returns_s,
        rf=rf_s,
        weights=exec_s,
        turnover=turnover_s,
        costs=costs_s,
        trading_days=trading_days,
    )

    return BacktestResult(
        name=name,
        equity_curve=equity_s,
        returns=returns_s,
        excess_returns=excess_s,
        rf=rf_s,
        target_weights=target_s,
        executed_weights=exec_s,
        drifted_weights=drift_s,
        turnover=turnover_s,
        costs=costs_s,
        drawdown=dd_s,
        metrics=metrics,
    )
