"""Transformateurs compatibles scikit-learn.

Chacun apprend ses paramètres dans `fit` et ne fait qu'appliquer dans `transform`. C'est ce
contrat qui rend la fuite de données impossible une fois l'étape placée dans un `Pipeline`.
"""

from __future__ import annotations

from typing import Any, Self

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import PowerTransformer
from sklearn.utils.multiclass import type_of_target
from sklearn.utils.validation import check_is_fitted

from nova.association import association_matrix, mutual_information
from nova.errors import NovaError


class _FrameTransformer(TransformerMixin, BaseEstimator):
    """Base des transformateurs qui conservent les noms de colonnes."""

    def _record(self, X: pd.DataFrame) -> None:
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "feature_names_in_")
        return self.feature_names_in_


class Winsorizer(_FrameTransformer):
    """Ramène les valeurs extrêmes à des bornes apprises à l'entraînement.

    Args:
        method: « iqr » (quartiles ± 3 écarts interquartiles, ne touche que les vrais extrêmes)
            ou « quantile » (1er et 99e centiles, modifie toujours environ 2 % des valeurs).
    """

    def __init__(self, method: str = "iqr") -> None:
        self.method = method

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._record(X)
        if self.method == "iqr":
            q1, q3 = X.quantile(0.25), X.quantile(0.75)
            spread = q3 - q1
            # Écart nul (variable presque constante) : borner écraserait toute l'information.
            spread = spread.where(spread > 0, np.inf)
            lower, upper = q1 - 3 * spread, q3 + 3 * spread
        elif self.method == "quantile":
            lower, upper = X.quantile(0.01), X.quantile(0.99)
        else:
            raise ValueError(f"Méthode inconnue : {self.method}")
        self.lower_, self.upper_ = lower, upper
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "lower_")
        return X.astype(float).clip(self.lower_, self.upper_, axis=1)


class ColumnTransforms(_FrameTransformer):
    """Applique une transformation choisie à chaque colonne numérique.

    Une valeur hors du domaine de la fonction (log d'un négatif, par exemple) est une erreur à
    l'entraînement. En prédiction, elle est ramenée au minimum vu à l'entraînement : un modèle en
    production ne doit pas tomber pour une valeur inédite.
    """

    def __init__(self, transforms: dict[str, str] | None = None) -> None:
        self.transforms = transforms

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._record(X)
        self.active_ = {c: t for c, t in (self.transforms or {}).items() if c in X.columns}
        self.minimum_: dict[str, float] = {}
        self.power_: dict[str, PowerTransformer] = {}
        for column, name in self.active_.items():
            values = X[column].astype(float)
            minimum = float(values.min())
            if name in ("log", "box-cox") and minimum <= 0:
                raise NovaError(f"« {column} » contient des valeurs ≤ 0 : {name} est impossible")
            if name == "sqrt" and minimum < 0:
                raise NovaError(f"« {column} » contient des valeurs < 0 : sqrt est impossible")
            if name == "log1p" and minimum <= -1:
                raise NovaError(f"« {column} » contient des valeurs ≤ -1 : log1p est impossible")
            self.minimum_[column] = minimum
            if name in ("box-cox", "yeo-johnson"):
                self.power_[column] = PowerTransformer(method=name).fit(values.to_frame())
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "active_")
        out = X.astype(float)
        functions = {"log": np.log, "log1p": np.log1p, "sqrt": np.sqrt}
        for column, name in self.active_.items():
            values = out[column]
            if name != "yeo-johnson":
                values = values.clip(lower=self.minimum_[column])
            if column in self.power_:
                out[column] = self.power_[column].transform(values.to_frame())[:, 0]
            else:
                out[column] = functions[name](values)
        return out


class DateFeatures(_FrameTransformer):
    """Décompose une date en année, mois, jour du mois, jour de la semaine et heure."""

    _PARTS = ("year", "month", "day", "day_of_week", "hour")

    def fit(self, X: pd.DataFrame, y: Any = None) -> Self:
        self._record(X)
        self.columns_: list[tuple[str, str]] = []
        for column in X.columns:
            parsed = pd.to_datetime(X[column], errors="coerce")
            if parsed.isna().all():
                raise NovaError(f"« {column} » ne contient aucune date lisible")
            for part in self._PARTS:
                if getattr(parsed.dt, part).nunique() > 1:  # noqa: PD101
                    self.columns_.append((column, part))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "columns_")
        parsed = {c: pd.to_datetime(X[c], errors="coerce") for c in {c for c, _ in self.columns_}}
        data = {
            f"{c}_{part}": getattr(parsed[c].dt, part).astype(float) for c, part in self.columns_
        }
        return pd.DataFrame(data, index=X.index)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "columns_")
        return np.array([f"{c}_{part}" for c, part in self.columns_], dtype=object)


class RedundancyFilter(_FrameTransformer):
    """Écarte les variables redondantes avec une variable plus informative sur la cible.

    Les variables sont parcourues par information mutuelle décroissante ; chacune est gardée si
    son association avec toutes celles déjà gardées reste sous le seuil. Toute variable écartée
    est donc réellement redondante avec une variable conservée, ce que ne garantit pas un
    regroupement par composantes connexes (A~B et B~C n'impliquent pas A~C).
    """

    def __init__(
        self,
        numeric: list[str],
        nominal: list[str],
        threshold: float = 0.9,
        random_state: int = 0,
    ) -> None:
        self.numeric = numeric
        self.nominal = nominal
        self.threshold = threshold
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y: Any) -> Self:
        self._record(X)
        numeric = [c for c in self.numeric if c in X.columns]
        nominal = [c for c in self.nominal if c in X.columns]
        self.dropped_: dict[str, str] = {}
        if len(numeric) > 1 or len(nominal) > 1:
            classification = type_of_target(y) in ("binary", "multiclass") and (
                np.asarray(y).dtype.kind in "iub"
            )
            information = mutual_information(
                X, y, numeric, nominal, classification, seed=self.random_state
            )
            association = association_matrix(X, numeric, nominal)
            kept: list[str] = []
            for column in information.sort_values(ascending=False, kind="stable").index:
                twins = [k for k in kept if association.loc[column, k] >= self.threshold]
                if twins:
                    self.dropped_[column] = max(twins, key=lambda k: association.loc[column, k])
                else:
                    kept.append(column)
        self.kept_ = [c for c in X.columns if c not in self.dropped_]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        check_is_fitted(self, "kept_")
        return X[self.kept_]

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, "kept_")
        return np.asarray(self.kept_, dtype=object)
