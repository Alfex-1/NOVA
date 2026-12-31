"""Catalogue des modèles supervisés et de leurs espaces de recherche.

Chaque modèle définit `space` (ce qu'Optuna explore) et `build` (l'estimateur pour des
paramètres donnés). L'optimisation et l'entraînement final passent par le même `build` : le
modèle évalué est, par construction, celui qui a été optimisé.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import xgboost as xgb
from sklearn.base import BaseEstimator
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, StandardScaler

from nova.config import Task

Params = dict[str, Any]


@dataclass(frozen=True)
class ModelContext:
    """Ce que les modèles ont besoin de savoir des données."""

    task: Task
    n_rows: int
    class_counts: tuple[int, ...] = ()
    balanced: bool = False
    target_transform: str = "none"
    seed: int = 42
    n_jobs: int = -1

    @property
    def classification(self) -> bool:
        return self.task == "classification"

    @property
    def n_classes(self) -> int:
        return len(self.class_counts)

    @property
    def class_weight(self) -> str | None:
        return "balanced" if self.balanced else None


@dataclass(frozen=True)
class ModelSpec:
    """Un modèle du catalogue."""

    name: str
    label: str
    complexity: int  # Rang de simplicité, utilisé par la règle « one_se ».
    needs_scaling: bool
    space: Callable[[optuna.Trial, ModelContext], Any]
    build: Callable[[Params, ModelContext], BaseEstimator]
    defaults: Params
    handles_class_weight: bool = True
    slow_above: int | None = None  # Nombre de lignes au-delà duquel le modèle devient très lent.


# --- Linéaire -----------------------------------------------------------------------------


def _linear_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    if ctx.classification:
        penalty = trial.suggest_categorical("penalty", ["l2", "elasticnet"])
        trial.suggest_float("alpha", 1e-3, 1e3, log=True)
    else:
        penalty = trial.suggest_categorical("penalty", ["none", "l2", "elasticnet"])
        if penalty == "l2":
            trial.suggest_float("ridge_alpha", 1e-3, 1e4, log=True)
        elif penalty == "elasticnet":
            trial.suggest_float("alpha", 1e-4, 1.0, log=True)
    if penalty == "elasticnet":
        trial.suggest_float("l1_ratio", 0.05, 1.0)


def _linear_build(p: Params, ctx: ModelContext) -> BaseEstimator:
    if ctx.classification:
        return LogisticRegression(
            alpha=p.get("alpha", 1.0),
            l1_ratio=p.get("l1_ratio", 0.0),
            class_weight=ctx.class_weight,
            max_iter=2000,
            random_state=ctx.seed,
        )
    if p["penalty"] == "none":
        return LinearRegression()
    if p["penalty"] == "l2":
        return Ridge(alpha=p["ridge_alpha"], random_state=ctx.seed)
    return ElasticNet(
        alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=10_000, random_state=ctx.seed
    )


# --- K plus proches voisins ---------------------------------------------------------------


def _knn_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    trial.suggest_int("n_neighbors", 1, max(2, min(100, ctx.n_rows // 4)), log=True)
    trial.suggest_categorical("weights", ["uniform", "distance"])
    trial.suggest_categorical("p", [1, 2])


def _knn_build(p: Params, ctx: ModelContext) -> BaseEstimator:
    cls = KNeighborsClassifier if ctx.classification else KNeighborsRegressor
    return cls(**p, n_jobs=ctx.n_jobs)


# --- Forêt aléatoire ----------------------------------------------------------------------


def _forest_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    # Le nombre d'arbres ne s'optimise pas : plus il y en a, mieux c'est, à coût croissant.
    trial.suggest_float("max_features", 0.1, 1.0)
    trial.suggest_int("min_samples_leaf", 1, max(2, min(50, ctx.n_rows // 20)), log=True)
    trial.suggest_int("max_depth", 3, 30)


def _forest_build(p: Params, ctx: ModelContext) -> BaseEstimator:
    # Au-delà de 100 000 lignes, chaque arbre voit un échantillon : le coût cesse de croître.
    options: Params = {
        "n_estimators": 200,
        "max_samples": 100_000 if ctx.n_rows > 125_000 else None,
        "n_jobs": ctx.n_jobs,
        "random_state": ctx.seed,
    }
    if ctx.classification:
        return RandomForestClassifier(**p, **options, class_weight=ctx.class_weight)
    return RandomForestRegressor(**p, **options)


# --- Gradient boosting --------------------------------------------------------------------


def _boosting_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    trial.suggest_int("n_estimators", 50, 800, log=True)
    trial.suggest_float("learning_rate", 0.01, 0.3, log=True)
    trial.suggest_float("subsample", 0.5, 1.0)
    trial.suggest_float("colsample_bytree", 0.4, 1.0)
    trial.suggest_float("reg_lambda", 1e-3, 30.0, log=True)


def _lightgbm_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    _boosting_space(trial, ctx)
    trial.suggest_int("num_leaves", 4, 128, log=True)
    trial.suggest_int("min_child_samples", 2, max(3, min(100, ctx.n_rows // 10)), log=True)


def _lightgbm_build(p: Params, ctx: ModelContext) -> BaseEstimator:
    # Sans `subsample_freq`, LightGBM ignore silencieusement `subsample`.
    options: Params = {
        "subsample_freq": 1,
        "n_jobs": ctx.n_jobs,
        "random_state": ctx.seed,
        "verbose": -1,
    }
    if ctx.classification:
        return lgb.LGBMClassifier(**p, **options, class_weight=ctx.class_weight)
    return lgb.LGBMRegressor(**p, **options)


def _xgboost_space(trial: optuna.Trial, ctx: ModelContext) -> None:
    _boosting_space(trial, ctx)
    trial.suggest_int("max_depth", 2, 10)
    trial.suggest_float("min_child_weight", 0.1, 20.0, log=True)


def _xgboost_build(p: Params, ctx: ModelContext) -> BaseEstimator:
    options: Params = {"tree_method": "hist", "n_jobs": ctx.n_jobs, "random_state": ctx.seed}
    if not ctx.classification:
        return xgb.XGBRegressor(**p, **options)
    if ctx.balanced and ctx.n_classes == 2:
        options["scale_pos_weight"] = ctx.class_counts[0] / max(ctx.class_counts[1], 1)
    return xgb.XGBClassifier(**p, **options)


_BOOSTING_DEFAULTS: Params = {
    "n_estimators": 200,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}

_SPECS = [
    ModelSpec(
        "linear", "Régression linéaire / logistique", 0, True, _linear_space, _linear_build,
        {"penalty": "l2", "alpha": 1.0, "ridge_alpha": 1.0},
    ),
    ModelSpec(
        "knn", "K plus proches voisins", 1, True, _knn_space, _knn_build,
        {"n_neighbors": 10, "weights": "uniform", "p": 2},
        handles_class_weight=False, slow_above=50_000,
    ),
    ModelSpec(
        "random_forest", "Forêt aléatoire", 2, False, _forest_space, _forest_build,
        {"max_features": 0.5, "min_samples_leaf": 2, "max_depth": 20},
    ),
    ModelSpec(
        "lightgbm", "LightGBM", 3, False, _lightgbm_space, _lightgbm_build,
        {**_BOOSTING_DEFAULTS, "num_leaves": 31, "min_child_samples": 20},
    ),
    ModelSpec(
        "xgboost", "XGBoost", 3, False, _xgboost_space, _xgboost_build,
        {**_BOOSTING_DEFAULTS, "max_depth": 5, "min_child_weight": 1.0},
    ),
]  # fmt: skip

MODELS: dict[str, ModelSpec] = {s.name: s for s in _SPECS}


def build_estimator(spec: ModelSpec, params: Params, ctx: ModelContext) -> BaseEstimator:
    """Estimateur final, transformation de la cible comprise."""
    model = spec.build(params, ctx)
    if ctx.classification:
        return model
    transformer = _target_transformer(ctx.target_transform, standardize=spec.name == "linear")
    if transformer is None:
        return model
    return TransformedTargetRegressor(regressor=model, transformer=transformer, check_inverse=False)


def _target_transformer(name: str, standardize: bool) -> BaseEstimator | None:
    """Pour les modèles pénalisés, la cible est réduite : `alpha` garde alors le même sens
    quelle que soit son unité (euros ou milliers d'euros)."""
    if name == "yeo-johnson":
        return PowerTransformer(method="yeo-johnson")
    if name == "log1p":
        log = FunctionTransformer(np.log1p, np.expm1)
        return Pipeline([("log", log), ("scale", StandardScaler())]) if standardize else log
    return StandardScaler() if standardize else None
