"""Préparation commune aux analyses non supervisées."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from nova.errors import NovaError
from nova.preprocessing import build_preprocessor, harmonize
from nova.unsupervised.config import UnsupervisedConfig


def prepare(df: pd.DataFrame, config: UnsupervisedConfig) -> tuple[pd.DataFrame, Pipeline]:
    """Variables harmonisées et prétraitement ajusté, toujours avec mise à l'échelle : ces
    méthodes reposent sur des distances."""
    X = harmonize(df, config.roles)
    if len(X) < 30:
        raise NovaError(f"{len(X)} lignes : trop peu pour une analyse non supervisée (30 minimum)")
    prep = build_preprocessor(
        config.roles, config.preprocess, "regression", needs_scaling=True, seed=config.seed
    )
    prep.fit(X)
    return X, prep


def sample_rows(n: int, size: int, seed: int) -> np.ndarray:
    """Au plus `size` numéros de ligne tirés sans remise, triés."""
    if n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size, replace=False))
