"""Tests unitaires de la simulation de données synthétiques."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.synthetic.simulate import simulate


def test_simulate_shapes_and_reproducibility():
    series, regimes = simulate(n=200, seed=7)
    series2, regimes2 = simulate(n=200, seed=7)
    assert series.shape == (200, 2)
    assert regimes.shape == (200,)
    assert np.array_equal(regimes, regimes2)
    assert np.allclose(series.values, series2.values)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"transition_matrix": 0.5},             # scalaire : ValueError, pas IndexError
        {"transition_matrix": [0.5, 0.5]},      # vecteur
        {"initial_state": True},                # booléen refusé
        {"initial_state": 5},                   # régime inexistant
    ],
)
def test_simulate_rejects_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        simulate(n=10, **kwargs)
