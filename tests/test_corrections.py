"""Tests des corrections issues de la revue : ciblage de volatilité, délai
d'exécution, bootstrap, tri des régimes et variables sans fuite."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.backtest.engine import run_backtest
from src.backtest.metrics import block_bootstrap_indices, sharpe_difference_ci
from src.backtest.strategies import causal_empirical_weights
from src.data.features import build_features
from src.models.Common import realized_vol_order


def _regime_world(n: int = 600, seed: int = 0):
    """Deux régimes persistants : calme (vol 0,5 %/j) et agité (vol 2 %/j)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2010-01-01", periods=n)
    regime = (np.arange(n) // 50) % 2
    vol = np.where(regime == 0, 0.005, 0.02)
    returns = pd.DataFrame(
        {"Mkt-RF": rng.normal(0.0, 1.0, n) * np.roll(vol, 1), "RF": np.full(n, 0.0001)},
        index=dates,
    )
    proba = np.eye(2)[regime]
    regimes = pd.DataFrame(
        {"regime": regime, "proba_0": proba[:, 0], "proba_1": proba[:, 1]}, index=dates
    )
    return returns, regimes


def _vol_target(returns, regimes, split=400, target=0.10):
    return causal_empirical_weights(
        train_returns=returns.iloc[:split],
        train_regimes=regimes.iloc[:split],
        eval_returns=returns.iloc[split:],
        eval_regimes=regimes.iloc[split:],
        method="vol_target",
        vol_target=target,
        expanding=True,
        refit_every=21,
    )


def test_vol_target_does_not_depend_on_regime_order():
    returns, regimes = _regime_world()
    swapped = regimes.copy()
    swapped["regime"] = 1 - regimes["regime"]
    swapped[["proba_0", "proba_1"]] = regimes[["proba_1", "proba_0"]].to_numpy()

    w = _vol_target(returns, regimes)
    w_swapped = _vol_target(returns, swapped)
    pd.testing.assert_series_equal(w, w_swapped)


def test_vol_target_scales_with_regime_volatility():
    returns, regimes = _regime_world()
    w = _vol_target(returns, regimes, target=0.10)
    reg = regimes["regime"].iloc[400:]
    calm, agitated = w[reg == 0], w[reg == 1]
    # 10 % / (0,5 % * sqrt(252)) > 1 : plafonné ; 10 % / (2 % * sqrt(252)) ~ 0,32
    assert np.allclose(calm, 1.0)
    assert agitated.between(0.25, 0.40).all()


def test_execution_lag_two_equals_decisions_delayed_one_day():
    returns, _ = _regime_world(80, seed=3)
    weights = pd.Series(np.random.default_rng(4).uniform(0, 1, len(returns)), index=returns.index)

    lag2 = run_backtest(returns, weights, execution_lag=2, cost_bps=5.0)
    lag1 = run_backtest(returns, weights.shift(1), execution_lag=1, cost_bps=5.0)
    pd.testing.assert_series_equal(lag2.returns, lag1.returns)


def test_bootstrap_indices_and_identical_strategies():
    idx = block_bootstrap_indices(100, n_boot=50, block=10, seed=1)
    assert idx.shape == (50, 100)
    assert idx.min() >= 0 and idx.max() < 100
    # Blocs de jours consécutifs (circulaires)
    assert (np.diff(idx[:, :10], axis=1) % 100 == 1).all()

    returns, _ = _regime_world(100)
    excess = returns["Mkt-RF"]
    out = sharpe_difference_ci(excess, excess, idx)
    assert out["sharpe_diff"] == 0.0
    assert out["sharpe_diff_ci_low"] == 0.0 and out["sharpe_diff_ci_high"] == 0.0


def test_realized_vol_order_puts_calm_state_first():
    returns, regimes = _regime_world()
    proba = regimes[["proba_1", "proba_0"]].to_numpy()  # état 0 = agité
    order = realized_vol_order(proba, returns["Mkt-RF"].to_numpy())
    assert list(order) == [1, 0]


def test_features_use_past_only():
    dates = pd.bdate_range("2020-01-01", periods=80)
    rng = np.random.default_rng(5)
    full = pd.DataFrame(
        rng.normal(size=(80, 4)), index=dates, columns=["Mkt-RF", "SMB", "HML", "Yield_Slope"]
    )
    base = build_features(full)
    changed = full.copy()
    changed.iloc[50:] += 10.0
    after = build_features(changed)
    pd.testing.assert_frame_equal(base.iloc[:50], after.iloc[:50])
