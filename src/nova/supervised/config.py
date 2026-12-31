"""Configuration d'une expérience d'apprentissage supervisé."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from nova.config import ColumnRoles, Config, PreprocessConfig, Task
from nova.supervised.metrics import METRICS
from nova.supervised.models import MODELS


class SplitConfig(Config):
    """Mise de côté du jeu de test. « auto » déduit la stratégie des rôles et de la tâche."""

    strategy: Literal["auto", "random", "stratified", "group", "time"] = "auto"
    test_size: float = Field(0.2, ge=0.05, le=0.5)


class ModelingConfig(Config):
    """Modèles, optimisation et évaluation."""

    task: Task
    models: list[str] = Field(default_factory=lambda: ["linear"], min_length=1)
    metric: str
    extra_metrics: list[str] = Field(default_factory=list)
    positive_class: str | None = Field(None, description="Classe d'intérêt en binaire.")
    class_weight: Literal["none", "balanced"] = "none"
    target_transform: Literal["none", "log1p", "yeo-johnson"] = "none"
    n_trials: int = Field(25, ge=1, le=500)
    inner_folds: int = Field(5, ge=2, le=20)
    outer_folds: int = Field(5, ge=2, le=20)
    outer_repeats: int = Field(1, ge=1, le=10)
    nested: bool = Field(True, description="Validation croisée imbriquée (sinon score optimiste).")
    selection_rule: Literal["best", "one_se"] = "best"
    tuning_max_rows: int | None = Field(
        50_000, ge=100, description="Lignes utilisées par essai d'optimisation (None : toutes)."
    )

    @model_validator(mode="after")
    def _check(self) -> ModelingConfig:
        for name in [self.metric, *self.extra_metrics]:
            if name not in METRICS or METRICS[name].task != self.task:
                raise ValueError(f"Métrique « {name} » inconnue pour la tâche {self.task}")
        if len(set(self.models)) != len(self.models):
            raise ValueError("Un même modèle est demandé plusieurs fois")
        for name in self.models:
            if name not in MODELS:
                raise ValueError(f"Modèle « {name} » inconnu. Choix : {', '.join(MODELS)}")
        if self.task == "classification" and self.target_transform != "none":
            raise ValueError("Transformer la cible n'a de sens qu'en régression")
        return self


class SupervisedConfig(Config):
    """Configuration complète d'une expérience."""

    roles: ColumnRoles
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    modeling: ModelingConfig
    drop_duplicates: bool = True
    refit_on_all: bool = Field(
        True, description="Réentraîner le modèle exporté sur entraînement + test."
    )
    seed: int = 42
    n_jobs: int = Field(-1, description="Cœurs utilisés par les modèles (-1 : tous).")

    @model_validator(mode="after")
    def _check(self) -> SupervisedConfig:
        if self.roles.target is None:
            raise ValueError("Une variable cible est obligatoire en apprentissage supervisé")
        unknown = set(self.preprocess.transforms) - set(self.roles.numeric)
        if unknown:
            raise ValueError(
                f"Transformations demandées sur des colonnes non numériques : {sorted(unknown)}"
            )
        if self.split.strategy == "group" and self.roles.group is None:
            raise ValueError("La stratégie « group » exige une colonne de groupe")
        if self.split.strategy == "time" and self.roles.time is None:
            raise ValueError("La stratégie « time » exige une colonne de temps")
        if self.split.strategy == "stratified" and self.modeling.task == "regression":
            raise ValueError("La stratification ne s'applique qu'à la classification")
        return self

    @property
    def split_strategy(self) -> Literal["random", "stratified", "group", "time"]:
        """Stratégie effective. Le temps prime sur le groupe, le groupe sur la stratification."""
        if self.split.strategy != "auto":
            return self.split.strategy
        if self.roles.time is not None:
            return "time"
        if self.roles.group is not None:
            return "group"
        return "stratified" if self.modeling.task == "classification" else "random"
