"""Interprétation des modèles, exprimée sur les variables d'origine."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.compose import TransformedTargetRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.linear_model._base import LinearModel
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import StandardScaler

from nova.preprocessing import feature_origins
from nova.supervised.experiment import ExperimentResult


def permutation_table(
    result: ExperimentResult, n_repeats: int = 10, max_rows: int = 5000
) -> pd.DataFrame:
    """Dégradation du score de test quand on mélange une variable.

    La permutation porte sur la colonne brute, avant le pipeline : une variable catégorielle a
    une seule importance, pas une par modalité.
    """
    X, y = result.data.X_test, result.data.y_test
    if len(X) > max_rows:
        rows = np.random.default_rng(result.config.seed).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[rows], y[rows]
    importance = permutation_importance(
        result.pipeline,
        X,
        y,
        scoring=result.metric.sklearn_scorer,
        n_repeats=n_repeats,
        random_state=result.config.seed,
    )
    return pd.DataFrame(
        {
            "variable": X.columns,
            "importance": importance.importances_mean,
            "std": importance.importances_std,
        }
    ).sort_values("importance", ascending=False, ignore_index=True)


@dataclass
class ShapResult:
    """Contributions de chaque variable d'origine à chaque prédiction.

    Pour toute ligne, `base + somme des contributions` redonne la sortie du modèle, dans
    l'unité `unit`.
    """

    values: pd.DataFrame
    data: pd.DataFrame
    base: float
    unit: str

    def importance(self) -> pd.Series:
        return self.values.abs().mean().sort_values(ascending=False)


def shap_table(
    result: ExperimentResult, class_index: int | None = None, max_rows: int = 300
) -> ShapResult:
    """Valeurs de SHAP sur un échantillon du test, regroupées par variable d'origine.

    Les contributions s'additionnent : celles des modalités d'une même variable sont sommées.

    Args:
        class_index: classe expliquée (par défaut la dernière : la positive en binaire).
    """
    seed, data = result.config.seed, result.data
    raw = data.X_test
    model = result.pipeline.named_steps["model"]
    scale, shift, target_note = 1.0, 0.0, ""
    if isinstance(model, TransformedTargetRegressor):
        transformer, model = model.transformer_, model.regressor_
        if isinstance(transformer, StandardScaler):
            scale, shift = float(transformer.scale_[0]), float(transformer.mean_[0])
        else:
            target_note = " (échelle transformée)"
    knn = isinstance(model, KNeighborsClassifier | KNeighborsRegressor)
    max_rows = min(max_rows, 50) if knn else max_rows  # Sans raccourci connu pour KNN : coûteux.
    raw = raw.sample(min(len(raw), max_rows), random_state=seed).sort_index()

    prep = result.pipeline.named_steps["prep"]
    X = prep.transform(raw)
    background = prep.transform(data.X_train.sample(min(len(data.X_train), 100), random_state=seed))
    if class_index is None:
        class_index = max(len(data.classes) - 1, 0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if isinstance(model, LinearModel | LogisticRegression):
            explanation = shap.LinearExplainer(model, background)(X)
            unit = "log-cote" if data.classes else ""
        elif knn:
            function = model.predict_proba if data.classes else model.predict
            explanation = shap.PermutationExplainer(function, background.iloc[:30], seed=seed)(
                X, max_evals=2 * X.shape[1] + 1, silent=True
            )
            unit = "probabilité" if data.classes else ""
        else:
            explanation = shap.TreeExplainer(model)(X, check_additivity=False)
            forest = type(model).__name__.startswith("RandomForest")
            unit = ("probabilité" if forest else "log-cote") if data.classes else ""

    values, base = np.asarray(explanation.values), np.asarray(explanation.base_values)
    if values.ndim == 3:
        values = values[:, :, class_index]
        base = base[..., class_index]
    by_feature = pd.DataFrame(values * scale, index=raw.index, columns=X.columns)
    origins = feature_origins(prep)
    grouped = by_feature.T.groupby(lambda name: origins.get(name, name), sort=False).sum().T
    return ShapResult(
        grouped,
        raw,
        float(np.mean(base)) * scale + shift,
        (unit or "unité de la cible") + target_note,
    )


def linear_coefficients(result: ExperimentResult) -> pd.DataFrame | None:
    """Coefficients du modèle linéaire retenu, ou None si le modèle retenu ne l'est pas.

    Les variables numériques sont réduites : un coefficient est l'effet d'un écart-type. Aucune
    p-value n'est fournie, car la pénalisation et la sélection du modèle les invalident.
    """
    model = result.pipeline.named_steps["model"]
    if isinstance(model, TransformedTargetRegressor):
        model = model.regressor_
    if not isinstance(model, LinearModel | LogisticRegression):
        return None
    names = result.pipeline.named_steps["prep"].get_feature_names_out()
    classes = result.data.classes
    coefficients = np.atleast_2d(model.coef_)
    table = pd.DataFrame({"variable": names})
    if len(coefficients) == 1:
        table["coefficient"] = coefficients[0]
        if classes:
            table["rapport de cotes"] = np.exp(coefficients[0])
        order = np.abs(coefficients[0])
    else:
        for name, row in zip(classes, coefficients, strict=True):
            table[f"coefficient ({name})"] = row
        order = np.abs(coefficients).max(axis=0)
    return table.iloc[np.argsort(-order)].reset_index(drop=True)
