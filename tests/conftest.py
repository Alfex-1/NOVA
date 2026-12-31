"""Données simulées : la vérité est connue, les résultats sont donc vérifiables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nova.config import ColumnRoles
from nova.supervised import ModelingConfig, SupervisedConfig


@pytest.fixture(scope="session")
def df() -> pd.DataFrame:
    """Signal linéaire en `age` et `ville`, `bruit` sans effet, cibles des deux natures."""
    rng = np.random.default_rng(0)
    n = 300
    age = rng.normal(40, 10, n)
    revenu = rng.lognormal(10, 0.5, n)
    ville = rng.choice(["Paris", "Lyon", "Lille"], n, p=[0.5, 0.3, 0.2])
    signal = 0.15 * (age - 40) + 1.5 * (ville == "Paris") - 0.75
    out = pd.DataFrame(
        {
            "age": age,
            "revenu": revenu,
            "bruit": rng.normal(size=n),
            "ville": ville,
            "client": rng.integers(0, 60, n),
            "date": pd.date_range("2024-01-01", periods=n, freq="D"),
            "prix": 1000 * signal + rng.normal(0, 500, n),
            "achat": np.where(signal + rng.logistic(size=n) > 0, "oui", "non"),
            "segment": np.select([signal > 1, signal > -0.5], ["A", "B"], "C"),
        }
    )
    out.loc[rng.choice(n, 30, replace=False), "age"] = np.nan
    return out


@pytest.fixture(scope="session")
def make_config():
    """Fabrique de configurations rapides."""

    def make(target: str = "prix", *, preprocess=None, split=None, group=None, time=None, **kw):
        task = "regression" if target == "prix" else "classification"
        modeling = {
            "task": task,
            "metric": "rmse" if task == "regression" else "log_loss",
            "models": ["linear"],
            "n_trials": 2,
            "inner_folds": 2,
            "outer_folds": 3,
        } | kw
        return SupervisedConfig(
            roles=ColumnRoles(
                target=target,
                numeric=["age", "revenu", "bruit"],
                nominal=["ville"],
                group=group,
                time=time,
            ),
            modeling=ModelingConfig(**modeling),
            preprocess=preprocess or {},
            split=split or {},
            n_jobs=1,
        )

    return make
