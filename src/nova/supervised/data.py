"""Préparation des lignes, avant tout apprentissage."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from nova.errors import NovaError
from nova.preprocessing import as_text, harmonize
from nova.supervised.config import SupervisedConfig
from nova.supervised.splitting import holdout_indices


@dataclass
class Dataset:
    """Données séparées une fois pour toutes. Seul `experiment` a le droit de toucher au test."""

    X_train: pd.DataFrame
    y_train: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    groups_train: np.ndarray | None = None
    groups_test: np.ndarray | None = None
    classes: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def prepare_dataset(
    df: pd.DataFrame, config: SupervisedConfig, test: pd.DataFrame | None = None
) -> Dataset:
    """Nettoie les lignes, encode la cible et sépare le jeu de test.

    Les doublons sont retirés avant la séparation : une ligne présente des deux côtés
    donnerait au modèle la réponse d'une partie du test.
    """
    notes: list[str] = []
    df = _clean(df, config, notes, "")
    if test is not None:
        test = _clean(test, config, notes, " (test)")
        if config.drop_duplicates:
            df = _drop_overlap(df, test, notes)

    if config.roles.time is not None:
        df = _sort_by_time(df, config.roles.time)
        if test is not None:
            test = _sort_by_time(test, config.roles.time)
            if _as_time(df[config.roles.time]).max() > _as_time(test[config.roles.time]).min():
                notes.append(
                    "Le fichier de test commence avant la fin de l'entraînement : le score ne "
                    "mesure pas une vraie prédiction du futur."
                )

    y, classes = _encode_target(df, config)
    X = harmonize(df, config.roles)
    groups = _groups(df, config)

    if test is None:
        train_rows, test_rows = holdout_indices(
            y,
            config.split_strategy,
            config.split.test_size,
            config.modeling.task == "classification",
            groups,
            config.seed,
        )
        lost = len(y) - len(train_rows) - len(test_rows)
        if lost:
            notes.append(f"{lost} lignes écartées : leur groupe chevauchait la date de coupure.")
        dataset = Dataset(
            X.iloc[train_rows],
            y[train_rows],
            X.iloc[test_rows],
            y[test_rows],
            None if groups is None else groups[train_rows],
            None if groups is None else groups[test_rows],
        )
    else:
        y_test, _ = _encode_target(test, config, classes)
        dataset = Dataset(
            X, y, harmonize(test, config.roles), y_test, groups, _groups(test, config)
        )
        if groups is not None and dataset.groups_test is not None:
            shared = len(np.intersect1d(groups, dataset.groups_test))
            if shared:
                notes.append(f"{shared} groupes sont présents dans les deux fichiers : fuite.")

    dataset.classes, dataset.notes = classes, notes
    if len(dataset.y_train) < 30:
        raise NovaError(
            f"{len(dataset.y_train)} lignes d'entraînement : trop peu pour évaluer un modèle "
            "(30 au minimum)"
        )
    return dataset


def _clean(
    df: pd.DataFrame, config: SupervisedConfig, notes: list[str], where: str
) -> pd.DataFrame:
    target = str(config.roles.target)
    for column in (target, config.roles.group, config.roles.time):
        if column is not None and column not in df.columns:
            raise NovaError(f"La colonne « {column} » est absente des données{where}")
    if config.drop_duplicates and (n := int(df.duplicated().sum())):
        df = df.drop_duplicates()
        notes.append(f"{n} lignes en double supprimées{where}.")
    if n := int(df[target].isna().sum()):
        df = df[df[target].notna()]
        notes.append(f"{n} lignes sans valeur cible supprimées{where}.")
    return df


def _drop_overlap(train: pd.DataFrame, test: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    shared = [c for c in train.columns if c in test.columns]
    test_keys = pd.util.hash_pandas_object(test[shared].astype(str), index=False)
    overlap = pd.util.hash_pandas_object(train[shared].astype(str), index=False).isin(test_keys)
    if n := int(overlap.sum()):
        notes.append(f"{n} lignes du test, présentes aussi dans l'entraînement, y sont retirées.")
        return train[~overlap.to_numpy()]
    return train


def _as_time(values: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(values) or pd.api.types.is_datetime64_any_dtype(values):
        return values
    return pd.to_datetime(values, errors="coerce")


def _sort_by_time(df: pd.DataFrame, column: str) -> pd.DataFrame:
    order = _as_time(df[column])
    if order.isna().any():
        raise NovaError(f"« {column} » contient {int(order.isna().sum())} dates illisibles")
    return df.iloc[np.argsort(order.to_numpy(), kind="stable")]


def _groups(df: pd.DataFrame, config: SupervisedConfig) -> np.ndarray | None:
    if config.roles.group is None:
        return None
    if df[config.roles.group].isna().any():
        raise NovaError(f"« {config.roles.group} » (groupe) contient des valeurs manquantes")
    return df[config.roles.group].astype(str).to_numpy(dtype=object).astype(str)


def _encode_target(
    df: pd.DataFrame, config: SupervisedConfig, classes: list[str] | None = None
) -> tuple[np.ndarray, list[str]]:
    target = str(config.roles.target)
    if config.modeling.task == "regression":
        y = pd.to_numeric(df[target], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(y).all():
            raise NovaError(f"La cible « {target} » contient des valeurs non numériques")
        if np.ptp(y) == 0:
            raise NovaError(f"La cible « {target} » est constante")
        if config.modeling.target_transform == "log1p" and y.min() <= -1:
            raise NovaError("log1p est impossible : la cible contient des valeurs ≤ -1")
        return y, []

    labels = as_text(df[target])
    if classes is None:
        classes = sorted(labels.unique())
        positive = config.modeling.positive_class
        if len(classes) < 2:
            raise NovaError(f"La cible « {target} » n'a qu'une seule classe")
        if len(classes) > 50:
            raise NovaError(
                f"La cible « {target} » a {len(classes)} valeurs : est-ce une régression ?"
            )
        if len(classes) == 2 and positive is not None:
            if positive not in classes:
                raise NovaError(f"Classe positive « {positive} » absente. Classes : {classes}")
            classes = [c for c in classes if c != positive] + [positive]
    codes = labels.map({c: i for i, c in enumerate(classes)})
    if codes.isna().any():
        raise NovaError("Le fichier de test contient des classes absentes de l'entraînement")
    return codes.to_numpy(dtype=int), classes
