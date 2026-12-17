"""Tests unitaires pour le module de backtest (causalité, arithmétique, métriques)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import compute_drawdown, compute_performance_metrics
from src.backtest.strategies import (
    causal_empirical_weights,
    static_60_40_weights,
    weights_from_fixed_allocation,
)


def _sample_returns(n: int = 20, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame(
        {
            "Mkt-RF": rng.normal(0.0005, 0.01, size=n),
            "RF": np.full(n, 0.0001),
        },
        index=dates,
    )


def test_shift_causality_no_future_leakage():
    """Modifier les poids ou rendements futurs (>= T) ne doit pas changer le backtest < T."""
    returns = _sample_returns(30, seed=1)
    weights = pd.Series(np.linspace(0.0, 1.0, len(returns)), index=returns.index)

    res_orig = run_backtest(returns, weights, cost_bps=5.0)

    # Perturbation future à partir de t = 15
    returns_mod = returns.copy()
    weights_mod = weights.copy()
    returns_mod.iloc[15:, 0] = -0.20
    weights_mod.iloc[15:] = 0.0

    res_mod = run_backtest(returns_mod, weights_mod, cost_bps=5.0)

    # Comme la décision à t=14 sert pour t=15, les résultats jusqu'à index 14 inclus
    # (soit les 14 premiers jours effectifs : dates[1..14]) doivent être identiques.
    cutoff = returns.index[14]
    pd.testing.assert_series_equal(
        res_orig.returns.loc[:cutoff],
        res_mod.returns.loc[:cutoff],
    )
    pd.testing.assert_series_equal(
        res_orig.executed_weights.loc[:cutoff],
        res_mod.executed_weights.loc[:cutoff],
    )


def test_exact_return_and_drift_arithmetic():
    """Vérifie le rendement exact, la dérive des poids et les coûts de transaction."""
    dates = pd.bdate_range("2020-01-01", periods=4)
    returns = pd.DataFrame(
        {
            "Mkt-RF": [0.00, 0.10, -0.05, 0.02],
            "RF": [0.00, 0.00, 0.00, 0.00],
        },
        index=dates,
    )
    # Décisions à la clôture : t=0 -> 0.5, t=1 -> 1.0, t=2 -> 0.0
    weights = pd.Series([0.5, 1.0, 0.0, 0.0], index=dates)

    # Sans frais
    res_gross = run_backtest(returns, weights, cost_bps=0.0)
    assert list(res_gross.returns.index) == list(dates[1:])
    assert np.isclose(res_gross.returns.iloc[0], 0.5 * 0.10)
    assert np.isclose(res_gross.returns.iloc[1], 1.0 * -0.05)
    assert np.isclose(res_gross.returns.iloc[2], 0.0)

    # Vérification de la dérive du poids après le 1er jour (+10% sur actions, 0% sur cash)
    expected_drift_day2 = (0.5 * 1.10) / (1.0 + 0.05)
    assert np.isclose(res_gross.drifted_weights.iloc[1], expected_drift_day2)

    # Avec frais = 100 bps (1 %)
    res_net = run_backtest(returns, weights, cost_bps=100.0)
    expected_cost_day2 = abs(1.0 - expected_drift_day2) * 0.01
    assert np.isclose(res_net.costs.iloc[1], expected_cost_day2)
    expected_ret_day2 = (1.0 - expected_cost_day2) * (1.0 - 0.05) - 1.0
    assert np.isclose(res_net.returns.iloc[1], expected_ret_day2)


def test_monthly_60_40_rebalance_frequency():
    """En mode mensuel, les rebalancements n'ont lieu qu'au changement de mois."""
    returns = _sample_returns(45, seed=2)
    w_60_40 = static_60_40_weights(returns.index, 0.60)
    res = run_backtest(returns, w_60_40, cost_bps=5.0, rebalance_freq="monthly")

    # Jours de changement de mois dans la série exécutée (hors tout premier jour)
    months = res.returns.index.to_period("M")
    month_changes = pd.Series(months[1:] != months[:-1], index=res.returns.index[1:])
    non_rebal_turnover = res.turnover.iloc[1:][~month_changes]
    assert np.allclose(non_rebal_turnover.values, 0.0)


def test_fixed_allocation_probabilistic_and_hard():
    """Vérifie le calcul des poids fixes avec probabilités ou régime majoritaire."""
    dates = pd.bdate_range("2020-01-01", periods=2)
    reg_df = pd.DataFrame(
        {
            "regime": [0, 2],
            "proba_0": [0.8, 0.1],
            "proba_1": [0.2, 0.3],
            "proba_2": [0.0, 0.6],
        },
        index=dates,
    )
    w_soft = weights_from_fixed_allocation(reg_df, [1.0, 0.5, 0.0], use_proba=True)
    w_hard = weights_from_fixed_allocation(reg_df, [1.0, 0.5, 0.0], use_proba=False)

    assert np.isclose(w_soft.iloc[0], 0.8 * 1.0 + 0.2 * 0.5)
    assert np.isclose(w_soft.iloc[1], 0.1 * 1.0 + 0.3 * 0.5 + 0.6 * 0.0)
    assert np.allclose(w_hard.values, [1.0, 0.0])


def test_causal_empirical_weights_no_future_leakage():
    """L'estimation causale expanding ne doit pas dépendre des observations futures."""
    train_ret = _sample_returns(80, seed=3)
    dates_eval = pd.bdate_range(train_ret.index[-1] + pd.offsets.BDay(1), periods=40)
    rng = np.random.default_rng(4)
    eval_ret = pd.DataFrame(
        {"Mkt-RF": rng.normal(0.0004, 0.01, size=40), "RF": np.full(40, 0.0001)},
        index=dates_eval,
    )
    train_reg = pd.DataFrame(
        {"regime": np.resize([0, 1], len(train_ret))}, index=train_ret.index
    )
    eval_reg = pd.DataFrame(
        {"regime": np.resize([0, 1], len(eval_ret))}, index=eval_ret.index
    )

    w_orig = causal_empirical_weights(
        train_ret, train_reg, eval_ret, eval_reg, expanding=True, refit_every=10
    )

    eval_ret_mod = eval_ret.copy()
    eval_ret_mod.iloc[25:, 0] = -0.50
    w_mod = causal_empirical_weights(
        train_ret, train_reg, eval_ret_mod, eval_reg, expanding=True, refit_every=10
    )

    pd.testing.assert_series_equal(w_orig.iloc[:25], w_mod.iloc[:25])


def test_metrics_drawdown_and_sharpe():
    """Vérifie le calcul du drawdown maximal et du Sharpe."""
    dates = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.10, -0.20, 0.05, 0.05], index=dates)
    rf = pd.Series(0.0, index=dates)
    dd = compute_drawdown(r)
    # Pic à 1.10, creux à 1.10 * 0.80 = 0.88 -> drawdown = 0.88/1.10 - 1 = -0.20
    assert np.isclose(dd.min(), -0.20)
    m = compute_performance_metrics(r, rf=rf)
    assert np.isclose(m["max_drawdown"], -0.20)
    assert np.isclose(m["total_return"], 1.10 * 0.80 * 1.05 * 1.05 - 1.0)


def test_drawdown_counts_loss_on_first_day():
    """Le capital initial est le premier plus haut : une perte le 1er jour est un drawdown."""
    dates = pd.bdate_range("2020-01-01", periods=3)
    r = pd.Series([-0.10, 0.0, 0.05], index=dates)
    dd = compute_drawdown(r)
    assert np.allclose(dd.values, [-0.10, -0.10, 0.9 * 1.05 - 1.0])
    m = compute_performance_metrics(r)
    assert np.isclose(m["max_drawdown"], -0.10)
    assert m["max_dd_duration_days"] == 3.0


def test_missing_decision_keeps_position_and_return():
    """Une décision manquante au milieu ne doit pas retirer le rendement du jour :
    la position dérivée est conservée, sans transaction."""
    dates = pd.bdate_range("2020-01-01", periods=6)
    returns = pd.DataFrame({"Mkt-RF": [0.01] * 6, "RF": [0.0] * 6}, index=dates)
    weights = pd.Series([0.5, 0.5, np.nan, 0.5, 0.5, 0.5], index=dates)

    res = run_backtest(returns, weights, cost_bps=5.0)

    # Toutes les dates après la première décision sont conservées
    assert list(res.returns.index) == list(dates[1:])
    # Le jour sans décision (dates[3]) : pas de transaction, poids dérivé conservé
    assert res.turnover.loc[dates[3]] == 0.0
    assert np.isclose(res.executed_weights.loc[dates[3]], res.drifted_weights.loc[dates[3]])
    assert np.isclose(res.returns.loc[dates[3]], res.executed_weights.loc[dates[3]] * 0.01)


def test_backtest_period_bounded_by_decisions():
    """Sans décision avant/après, les dates de bord sont exclues (pas de position)."""
    dates = pd.bdate_range("2020-01-01", periods=6)
    returns = pd.DataFrame({"Mkt-RF": [0.01] * 6, "RF": [0.0] * 6}, index=dates)
    weights = pd.Series([np.nan, 0.6, 0.6, 0.6, np.nan, np.nan], index=dates)

    res = run_backtest(returns, weights, cost_bps=0.0)
    assert list(res.returns.index) == list(dates[2:5])
