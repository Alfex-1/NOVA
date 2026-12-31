"""Configuration des analyses non supervisées."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import Field, model_validator

from nova.config import ColumnRoles, Config, PreprocessConfig

Algorithm = Literal["kmeans", "gmm", "agglomerative", "hdbscan"]


class UnsupervisedConfig(Config):
    """Base commune : des rôles sans cible et un prétraitement qui n'en exige pas."""

    roles: ColumnRoles
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    seed: int = 42

    @model_validator(mode="after")
    def _check_unsupervised(self) -> Self:
        if self.roles.target is not None:
            raise ValueError("Une analyse non supervisée n'a pas de variable cible")
        if self.preprocess.nominal_encoding == "target":
            raise ValueError("L'encodage par cible est impossible sans cible")
        if self.preprocess.redundancy_threshold is not None:
            raise ValueError("Le filtre de redondance choisit d'après la cible : indisponible ici")
        return self


class ClusteringConfig(UnsupervisedConfig):
    """Recherche de groupes."""

    algorithms: list[Algorithm] = Field(["kmeans", "gmm"], min_length=1)
    k_min: int = Field(2, ge=2)
    k_max: int = Field(8, ge=2, le=30)
    n_stability: int = Field(10, ge=2, le=100, description="Paires de sous-échantillons.")
    n_permutations: int = Field(39, ge=19, le=999)
    max_rows: int = Field(10_000, ge=100, description="Lignes utilisées pour chercher les groupes.")

    @model_validator(mode="after")
    def _check_k(self) -> Self:
        if self.k_max < self.k_min:
            raise ValueError("Le nombre maximal de groupes est inférieur au minimum")
        return self


class AnomalyConfig(UnsupervisedConfig):
    """Détection d'anomalies."""

    contamination: float = Field(
        0.01, gt=0, le=0.5, description="Part de lignes à signaler. Un choix, pas une estimation."
    )
    max_rows: int = Field(50_000, ge=100, description="Lignes utilisées pour l'apprentissage.")
