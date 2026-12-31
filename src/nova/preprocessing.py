"""Construction du prétraitement sous forme de `Pipeline` scikit-learn."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from nova.config import ColumnRoles, PreprocessConfig, Task
from nova.errors import NovaError
from nova.transformers import ColumnTransforms, DateFeatures, RedundancyFilter, Winsorizer

MISSING = "(manquant)"


class PresentColumns:
    """Sélecteur de colonnes tolérant à celles qu'a retirées le filtre de redondance.

    Une classe plutôt qu'une fonction anonyme, pour que le pipeline reste sérialisable.
    """

    def __init__(self, columns: list[str]) -> None:
        self.columns = columns

    def __call__(self, X: pd.DataFrame) -> list[str]:
        return [c for c in self.columns if c in X.columns]


def harmonize(df: pd.DataFrame, roles: ColumnRoles) -> pd.DataFrame:
    """Ramène les variables explicatives aux types attendus par le pipeline.

    Opération sans apprentissage, donc sans risque de fuite : numériques en flottants (infinis
    traités comme manquants), catégorielles en texte avec une modalité « manquant » explicite.
    """
    missing = [c for c in roles.features if c not in df.columns]
    if missing:
        raise NovaError(f"Colonnes absentes des données : {', '.join(missing)}")
    out = {}
    for column in roles.numeric:
        values = pd.to_numeric(df[column], errors="coerce").astype(float)
        invalid = int((values.isna() & df[column].notna()).sum())
        if invalid:
            raise NovaError(f"« {column} » est déclarée numérique : {invalid} valeurs illisibles")
        out[column] = values.replace([np.inf, -np.inf], np.nan)
    for column in roles.nominal:
        out[column] = as_text(df[column]).fillna(MISSING)
    for column, order in roles.ordinal.items():
        values = as_text(df[column])
        unknown = sorted(set(values.dropna()) - set(order))
        if unknown:
            raise NovaError(f"Modalités de « {column} » absentes de l'ordre défini : {unknown[:5]}")
        out[column] = values
    for column in roles.date:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            out[column] = pd.to_datetime(df[column], errors="coerce")
    return pd.DataFrame(out, index=df.index)[roles.features]


def as_text(values: pd.Series) -> pd.Series:
    """Texte en dtype `object`. Un entier lu comme flottant (1.0) redevient « 1 »."""
    if pd.api.types.is_float_dtype(values) and (values.dropna() % 1 == 0).all():
        values = values.astype("Int64")
    return values.map(str, na_action="ignore").astype(object).where(values.notna(), np.nan)


def build_preprocessor(
    roles: ColumnRoles,
    config: PreprocessConfig,
    task: Task,
    needs_scaling: bool,
    seed: int = 42,
) -> Pipeline:
    """Assemble le prétraitement, non ajusté.

    Args:
        needs_scaling: vrai pour les modèles sensibles à l'échelle (linéaires, KNN). Ne sert que
            si la mise à l'échelle est en mode « auto ».
    """
    branches: list[tuple[str, Pipeline, list[str] | PresentColumns]] = []
    if roles.numeric:
        branches.append(
            ("num", _numeric_branch(config, needs_scaling, seed), PresentColumns(roles.numeric))
        )
    if roles.nominal:
        branches.append(
            ("nom", _nominal_branch(config, task, needs_scaling), PresentColumns(roles.nominal))
        )
    if roles.ordinal:
        ordinal = Pipeline(
            [
                (
                    "encode",
                    OrdinalEncoder(
                        categories=list(roles.ordinal.values()),
                        handle_unknown="use_encoded_value",
                        unknown_value=np.nan,
                    ),
                ),
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                *_scaling_step(config, needs_scaling, seed),
            ]
        )
        branches.append(("ord", ordinal, list(roles.ordinal)))
    if roles.date:
        date = Pipeline(
            [
                ("parts", DateFeatures()),
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                *_scaling_step(config, needs_scaling, seed),
            ]
        )
        branches.append(("date", date, roles.date))

    steps: list[tuple[str, object]] = []
    if config.redundancy_threshold is not None:
        steps.append(
            (
                "redundancy",
                RedundancyFilter(
                    numeric=roles.numeric,
                    nominal=roles.nominal,
                    threshold=config.redundancy_threshold,
                    random_state=seed,
                ),
            )
        )
    columns = ColumnTransformer(branches, remainder="drop", sparse_threshold=0.0)
    steps.append(("columns", columns.set_output(transform="pandas")))
    return Pipeline(steps)


def _numeric_branch(config: PreprocessConfig, needs_scaling: bool, seed: int) -> Pipeline:
    """Extrêmes, puis transformation, puis imputation, puis échelle, puis ACP.

    L'imputation vient après la transformation : KNN et l'imputation itérative travaillent
    alors sur des distributions plus symétriques.
    """
    steps: list[tuple[str, object]] = []
    if config.winsorize != "none":
        steps.append(("winsorize", Winsorizer(config.winsorize)))
    if config.transforms:
        steps.append(("transform", ColumnTransforms(dict(config.transforms))))

    options = {"add_indicator": config.missing_indicator, "keep_empty_features": True}
    if config.numeric_imputation == "knn":
        # Les distances n'ont de sens que sur des variables à la même échelle.
        steps.append(("impute_scale", StandardScaler()))
        steps.append(("impute", KNNImputer(n_neighbors=5, **options)))
    elif config.numeric_imputation == "iterative":
        steps.append(("impute_scale", StandardScaler()))
        # Sans `keep_empty_features` : scikit-learn 1.10 écrit alors dans un tableau en lecture
        # seule quand l'entrée est un DataFrame. Une colonne entièrement vide est donc retirée.
        imputer = IterativeImputer(
            random_state=seed, max_iter=20, add_indicator=config.missing_indicator
        )
        steps.append(("impute", imputer))
    else:
        steps.append(("impute", SimpleImputer(strategy=config.numeric_imputation, **options)))

    if config.pca_variance is not None:
        # Une ACP sur des variables d'échelles différentes ne décrit que la plus dispersée.
        steps.append(("scale", _scaler(config.scaling, seed) or StandardScaler()))
        steps.append(("pca", PCA(n_components=config.pca_variance, random_state=seed)))
    else:
        steps.extend(_scaling_step(config, needs_scaling, seed))
    return Pipeline(steps)


def _nominal_branch(config: PreprocessConfig, task: Task, needs_scaling: bool) -> Pipeline:
    if config.nominal_encoding == "target":
        # TargetEncoder encode l'entraînement par ajustement croisé : pas de fuite de la cible.
        target_type = "continuous" if task == "regression" else "auto"
        steps: list[tuple[str, object]] = [("encode", TargetEncoder(target_type=target_type))]
        if needs_scaling:
            steps.append(("scale", StandardScaler()))
        return Pipeline(steps)
    encoder = OneHotEncoder(
        drop="if_binary",
        handle_unknown="infrequent_if_exist",
        min_frequency=config.min_category_frequency or None,
        sparse_output=False,
    )
    return Pipeline([("encode", encoder)])


def _scaling_step(
    config: PreprocessConfig, needs_scaling: bool, seed: int
) -> list[tuple[str, object]]:
    if config.scaling == "auto":
        return [("scale", StandardScaler())] if needs_scaling else []
    scaler = _scaler(config.scaling, seed)
    return [] if scaler is None else [("scale", scaler)]


def _scaler(name: str, seed: int) -> object | None:
    return {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "quantile": QuantileTransformer(n_quantiles=200, random_state=seed),
    }.get(name)


def feature_origins(preprocessor: Pipeline) -> dict[str, str]:
    """Associe chaque variable produite par un prétraitement ajusté à sa colonne d'origine."""
    columns: ColumnTransformer = preprocessor.named_steps["columns"]
    origins: dict[str, str] = {}
    for name, _, selected in columns.transformers_:
        if name == "remainder" or not len(selected):
            continue
        # Les noms les plus longs d'abord : « age_max » avant « age ».
        candidates = sorted(selected, key=len, reverse=True)
        prefix = f"{name}__"
        for feature in columns.get_feature_names_out():
            if not feature.startswith(prefix):
                continue
            raw = feature.removeprefix(prefix).removeprefix("missingindicator_")
            match = [c for c in candidates if raw == c or raw.startswith(f"{c}_")]
            origins[feature] = match[0] if match else raw
    return origins
