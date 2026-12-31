"""Configuration commune aux deux domaines, supervisé et non supervisé.

Une configuration décrit entièrement une analyse : enregistrée en JSON, elle permet de la
rejouer à l'identique avec la commande ``nova``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Task = Literal["regression", "classification"]
Transform = Literal["log", "log1p", "sqrt", "box-cox", "yeo-johnson"]


class Config(BaseModel):
    """Base des configurations : refuse les champs inconnus et sait se lire et s'écrire."""

    model_config = ConfigDict(extra="forbid")

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.model_dump_json(indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class ColumnRoles(Config):
    """Rôle de chaque colonne. Une colonne absente de tous les rôles est ignorée."""

    target: str | None = Field(None, description="Obligatoire en supervisé, absente sinon.")
    numeric: list[str] = Field(default_factory=list)
    nominal: list[str] = Field(default_factory=list)
    ordinal: dict[str, list[str]] = Field(
        default_factory=dict, description="Colonne -> modalités, de la plus basse à la plus haute."
    )
    date: list[str] = Field(default_factory=list)
    group: str | None = Field(None, description="Identifie les lignes liées (client, patient…).")
    time: str | None = Field(None, description="Ordonne les lignes. N'est pas une variable.")

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.nominal, *self.ordinal, *self.date]

    @model_validator(mode="after")
    def _check(self) -> ColumnRoles:
        features = self.features
        duplicated = sorted({c for c in features if features.count(c) > 1})
        if duplicated:
            raise ValueError(f"Colonnes affectées à plusieurs rôles : {', '.join(duplicated)}")
        if self.target is not None and self.target in features:
            raise ValueError(
                f"La cible « {self.target} » ne peut pas être une variable explicative"
            )
        for role, column in (("groupe", self.group), ("temps", self.time)):
            if column is not None and (column in features or column == self.target):
                raise ValueError(f"La colonne de {role} « {column} » a déjà un autre rôle")
        if not features:
            raise ValueError("Aucune variable explicative sélectionnée")
        return self


class PreprocessConfig(Config):
    """Prétraitement. Tout est appris sur les seules lignes d'entraînement de chaque pli."""

    numeric_imputation: Literal["median", "mean", "knn", "iterative"] = "median"
    missing_indicator: bool = True
    winsorize: Literal["none", "iqr", "quantile"] = "none"
    transforms: dict[str, Transform] = Field(default_factory=dict)
    scaling: Literal["auto", "none", "standard", "minmax", "robust", "quantile"] = "auto"
    nominal_encoding: Literal["onehot", "target"] = "onehot"
    min_category_frequency: float = Field(0.01, ge=0, lt=0.5)
    redundancy_threshold: float | None = Field(None, gt=0, le=1)
    pca_variance: float | None = Field(None, gt=0, lt=1)
