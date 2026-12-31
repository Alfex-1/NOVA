import numpy as np
import pytest

from nova.supervised.evaluation import (
    bootstrap_scores,
    corrected_standard_error,
    holm,
)
from nova.supervised.metrics import METRICS


def test_displayed_values_keep_their_natural_sign():
    """Régression : l'ancienne version affichait un R² de 0,96 comme -0,96."""
    y = np.arange(20.0)
    pred = y + 0.5
    assert METRICS["r2"].compute(y, pred) > 0.9
    assert METRICS["rmse"].compute(y, pred) == pytest.approx(0.5)
    assert METRICS["rmse"].oriented(0.5) == -0.5


def test_probability_metrics_binary_and_multiclass():
    y = np.array([0, 1, 1, 0])
    perfect = np.array([[1, 0], [0, 1], [0, 1], [1, 0]], float)
    assert METRICS["roc_auc"].compute(y, None, perfect) == 1
    assert METRICS["brier"].compute(y, None, perfect) == 0
    y3, p3 = np.array([0, 1, 2]), np.eye(3)
    for name in ("roc_auc", "average_precision"):
        assert METRICS[name].compute(y3, None, p3) == 1


def test_corrected_error_is_larger_than_the_naive_one():
    values = np.array([0.7, 0.75, 0.72, 0.8, 0.71])
    naive = values.std(ddof=1) / np.sqrt(5)
    assert corrected_standard_error(values, 0.25) == pytest.approx(naive * np.sqrt(1 + 5 * 0.25))


def test_holm_matches_a_known_example():
    np.testing.assert_allclose(holm(np.array([0.01, 0.04, 0.03, 0.005])), [0.03, 0.06, 0.06, 0.02])


def test_bootstrap_interval_covers_the_truth():
    """Sur 100 échantillons, l'intervalle à 95 % doit contenir la vraie MAE au moins 88 fois."""
    rng = np.random.default_rng(0)
    truth, hits = np.sqrt(2 / np.pi), 0
    for i in range(100):
        y = rng.normal(size=150)
        row = bootstrap_scores(y, np.zeros(150), None, [METRICS["mae"]], n_resamples=300, seed=i)
        hits += row["ci_low"][0] <= truth <= row["ci_high"][0]
    assert hits >= 88


def test_group_bootstrap_is_wider_when_rows_are_copies():
    rng = np.random.default_rng(0)
    y = np.repeat(rng.normal(size=30), 20)
    groups = np.repeat(np.arange(30), 20).astype(str)
    by_row, by_group = (
        bootstrap_scores(y, 0 * y, None, [METRICS["mae"]], groups=g) for g in (None, groups)
    )
    width = lambda t: t["ci_high"][0] - t["ci_low"][0]  # noqa: E731
    assert width(by_group) > 2 * width(by_row)
