"""Tests des outils d'évaluation : Diebold–Mariano, prévision de variance,
métriques de crise, anomalies gaussiennes, métriques internes, KMO/Bartlett,
fenêtres glissantes et choix de k."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.cluster_metrics import internal_metrics
from src.evaluation.crisis import classification_scores, crisis_labels
from src.evaluation.evaluate_models import kmo_bartlett
from src.evaluation.forecast import diebold_mariano, regime_variance_forecast
from src.models.anomaly import GaussianAnomalyDetector
from src.models.Clustering import walk_forward_kmeans
from src.models.model_selection import choose_k


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(0)
    base = pd.Series(rng.exponential(1.0, 500))
    better, worse = base, base + 0.5 + rng.normal(0, 0.1, 500)
    res = diebold_mariano(better, worse)
    assert res["dm"] < 0 and res["p_value"] < 0.01 and res["p_value_hac"] < 0.01
    res_rev = diebold_mariano(worse, better)
    assert res_rev["dm"] > 0


def test_regime_variance_forecast_is_causal():
    dates = pd.bdate_range("2015-01-01", periods=300)
    rng = np.random.default_rng(1)
    excess = pd.Series(rng.normal(0, 0.01, 300), index=dates)
    regime = (np.arange(300) // 30) % 2
    frame = pd.DataFrame({"regime": regime, "proba_0": 1 - regime, "proba_1": regime}, index=dates)
    hist, ev = frame.iloc[:200], frame.iloc[200:]

    base = regime_variance_forecast(hist, ev, excess, refit_every=5)
    changed = excess.copy()
    changed.iloc[250:] *= 10
    after = regime_variance_forecast(hist, ev, changed, refit_every=5)
    pd.testing.assert_series_equal(base.iloc[:50], after.iloc[:50])
    assert not np.allclose(base.iloc[55:], after.iloc[55:])


def test_crisis_metrics_perfect_detector():
    idx = pd.bdate_range("2020-01-01", "2020-12-31")
    y = crisis_labels(idx, "test")
    assert y.loc["2020-03-02"] == 1 and y.loc["2020-07-01"] == 0
    out = classification_scores(y, y.astype(float), y)
    assert out["precision"] == out["recall"] == out["f1"] == out["auc"] == 1.0


def test_gaussian_anomaly_detector_flags_outlier():
    rng = np.random.default_rng(2)
    X = pd.DataFrame(rng.normal(size=(500, 3)), columns=list("abc"))
    det = GaussianAnomalyDetector().fit(X)
    test = pd.DataFrame([[0.0, 0.0, 0.0], [6.0, -6.0, 6.0]], columns=list("abc"))
    logp = det.log_density(test)
    assert logp.iloc[1] < logp.iloc[0] - 20


def test_internal_metrics_separated_clusters():
    rng = np.random.default_rng(3)
    Z = np.vstack([rng.normal(0, 0.1, (50, 2)), rng.normal(5, 0.1, (50, 2))])
    labels = np.repeat([0, 1], 50)
    out = internal_metrics(Z, labels)
    assert out["silhouette"] > 0.9 and out["silhouette_course"] > 0.9
    assert out["davies_bouldin"] < 0.1 and out["calinski_harabasz"] > 1000
    assert np.isnan(internal_metrics(Z, np.zeros(100, dtype=int))["silhouette"])


def test_kmo_bartlett_correlated_vs_independent():
    rng = np.random.default_rng(4)
    factor = rng.normal(size=(1000, 1))
    correlated = pd.DataFrame(factor + 0.3 * rng.normal(size=(1000, 5)))
    independent = pd.DataFrame(rng.normal(size=(1000, 5)))
    c, i = kmo_bartlett(correlated), kmo_bartlett(independent)
    assert c["KMO"] > 0.8 and c["bartlett_p_value"] < 1e-10
    assert i["bartlett_p_value"] > 0.001


def test_walk_forward_kmeans_sliding_window_uses_past_only():
    rng = np.random.default_rng(5)
    feats = pd.DataFrame(rng.normal(size=(400, 2)))
    returns = rng.normal(0, 0.01, 400)
    labels = walk_forward_kmeans(feats, returns, 2, initial_train=200, refit_every=50, window=100)
    assert (labels[:200] == -1).all() and set(labels[200:]) <= {0, 1}
    changed = feats.copy()
    changed.iloc[300:] += 100.0
    labels_changed = walk_forward_kmeans(changed, returns, 2, initial_train=200, refit_every=50, window=100)
    assert (labels[:300] == labels_changed[:300]).all()


def test_choose_k_mean_rank_and_tie_break():
    table = pd.DataFrame({
        "k": [2, 3, 4],
        "silhouette": [0.5, 0.4, 0.3],
        "davies_bouldin": [1.0, 1.5, 2.0],
        "QLIKE": [-8.0, -8.1, -8.2],
        "validation_log_likelihood": [-5.3, -5.1, -5.0],
    })
    k, ranks = choose_k(table)
    assert k == 2 and ranks.loc[2] == ranks.loc[4] == 2.0


def test_hac_regime_test_detects_volatility_difference_only():
    from src.evaluation.evaluate_models import hac_regime_test

    rng = np.random.default_rng(6)
    regime = pd.Series(np.repeat([0, 1, 0, 1], 250))
    r = pd.Series(rng.normal(0, 1, 1000) * np.where(regime == 1, 3.0, 1.0))
    assert hac_regime_test(r.abs(), regime) < 1e-6   # volatilités différentes
    assert hac_regime_test(r, regime) > 0.01         # moyennes égales
