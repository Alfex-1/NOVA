import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from nova.config import ColumnRoles
from nova.unsupervised import (
    AnomalyConfig,
    ClusteringConfig,
    UnsupervisedConfig,
    run_anomalies,
    run_clustering,
    run_pca,
    run_tsne,
)

NAMES = list("abcd")
ROLES = ColumnRoles(numeric=NAMES)
FAST = {"k_max": 4, "n_stability": 3, "n_permutations": 39}


@pytest.fixture(scope="module")
def blobs():
    points, truth = make_blobs(400, 4, centers=3, cluster_std=1.2, random_state=1)
    return pd.DataFrame(points, columns=NAMES, index=range(1000, 1400)), truth


@pytest.fixture(scope="module")
def noise():
    values = np.random.default_rng(0).normal(size=(400, 4))
    return pd.DataFrame(values, columns=NAMES)


@pytest.mark.parametrize("algorithm", ["kmeans", "gmm", "agglomerative", "hdbscan"])
def test_recovers_real_groups(blobs, algorithm):
    data, truth = blobs
    result = run_clustering(data, ClusteringConfig(roles=ROLES, algorithms=[algorithm], **FAST))
    assert result.k == 3
    assert adjusted_rand_score(truth, result.labels) > 0.9
    assert result.p_value < 0.05
    assert result.labels.index.equals(data.index)


def test_does_not_invent_groups_in_noise(noise):
    result = run_clustering(noise, ClusteringConfig(roles=ROLES, algorithms=["kmeans"], **FAST))
    assert result.p_value > 0.05
    assert "Rien ne prouve" in result.warnings[0]


def test_large_file_is_sampled_then_extended(blobs):
    data, truth = blobs
    config = ClusteringConfig(roles=ROLES, algorithms=["agglomerative"], max_rows=150, **FAST)
    result = run_clustering(data, config)
    assert adjusted_rand_score(truth, result.labels) > 0.9
    pd.testing.assert_series_equal(result.bundle.predict(data), result.labels)


def test_unsupervised_config_refuses_target():
    with pytest.raises(ValidationError, match="cible"):
        ClusteringConfig(roles=ColumnRoles(target="a", numeric=["b"]))
    with pytest.raises(ValidationError, match="cible"):
        UnsupervisedConfig(roles=ROLES, preprocess={"nominal_encoding": "target"})


def test_pca_keeps_real_axes_only(noise):
    config = UnsupervisedConfig(roles=ROLES)
    assert run_pca(noise, config).n_significant <= 1
    structured = noise.assign(b=noise["a"] + 0.1 * noise["b"], d=noise["c"] + 0.1 * noise["d"])
    result = run_pca(structured, config)
    assert result.n_significant == 2
    assert result.variance["part"].sum() == pytest.approx(1)
    observed = np.corrcoef(structured["a"], result.scores["CP1"])[0, 1]
    assert result.correlations.loc["a", "CP1"] == pytest.approx(observed)


def test_tsne_shape(noise):
    assert run_tsne(noise, UnsupervisedConfig(roles=ROLES), max_rows=100).shape == (100, 2)


def test_planted_anomaly_comes_first_with_its_reason(noise):
    data = noise.copy()
    data.loc[17, "c"] = 40
    result = run_anomalies(data, AnomalyConfig(roles=ROLES, contamination=0.02))
    assert len(result.flagged) == 8
    assert result.flagged.index[0] == 17
    assert result.flagged["raison"].iloc[0].startswith("c = 40")
