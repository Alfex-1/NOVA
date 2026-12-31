"""Modèle exporté : le pipeline et tout ce qu'il faut pour s'en servir."""

from __future__ import annotations

import platform
from dataclasses import dataclass, field
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from nova.config import ColumnRoles
from nova.preprocessing import harmonize
from nova.supervised.evaluation import predict


def _versions() -> dict[str, str]:
    packages = ("scikit-learn", "lightgbm", "xgboost", "pandas", "numpy")
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


@dataclass
class ModelBundle:
    """Modèle entraîné, prêt à prédire sur des données brutes au format d'origine."""

    pipeline: Any
    roles: ColumnRoles
    classes: list[str]
    label: str
    trained_on: str
    versions: dict[str, str] = field(default_factory=_versions)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        """Prédictions, dans les libellés ou l'unité d'origine de la cible."""
        pred, _ = predict(self.pipeline, harmonize(df, self.roles))
        values = np.asarray(self.classes, dtype=object)[pred] if self.classes else pred
        return pd.Series(values, index=df.index, name=f"{self.roles.target}_predit")

    def predict_proba(self, df: pd.DataFrame) -> pd.DataFrame:
        """Probabilité de chaque classe (classification seulement)."""
        _, proba = predict(self.pipeline, harmonize(df, self.roles))
        if proba is None:
            raise TypeError("Un modèle de régression ne fournit pas de probabilités")
        return pd.DataFrame(proba, index=df.index, columns=self.classes)

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path, compress=3)

    def to_bytes(self) -> bytes:
        buffer = BytesIO()
        joblib.dump(self, buffer, compress=3)
        return buffer.getvalue()

    @staticmethod
    def load(path: str | Path) -> ModelBundle:
        """Charge un modèle. N'ouvrez jamais un fichier d'origine inconnue : joblib exécute
        le code qu'il contient."""
        bundle = joblib.load(path)
        if not isinstance(bundle, ModelBundle):
            raise TypeError(f"{path} n'est pas un modèle NOVA")
        return bundle
