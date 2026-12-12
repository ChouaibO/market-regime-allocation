"""Module de backtest et d'évaluation de l'allocation conditionnelle aux régimes."""

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.metrics import (
    compute_drawdown,
    compute_performance_metrics,
    regime_breakdown,
    summarize_comparison,
)
from src.backtest.strategies import (
    DEFAULT_REGIME_WEIGHTS,
    buy_and_hold_weights,
    causal_empirical_weights,
    static_60_40_weights,
    weights_from_fixed_allocation,
)

__all__ = [
    "BacktestResult",
    "DEFAULT_REGIME_WEIGHTS",
    "buy_and_hold_weights",
    "causal_empirical_weights",
    "compute_drawdown",
    "compute_performance_metrics",
    "regime_breakdown",
    "run_backtest",
    "static_60_40_weights",
    "summarize_comparison",
    "weights_from_fixed_allocation",
]
