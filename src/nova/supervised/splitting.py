"""Découpages : jeu de test et plis de validation croisée."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from nova.errors import NovaError

Fold = tuple[np.ndarray, np.ndarray]


def holdout_indices(
    y: np.ndarray,
    strategy: str,
    test_size: float,
    classification: bool,
    groups: np.ndarray | None = None,
    seed: int = 42,
) -> Fold:
    """Indices d'entraînement et de test. En stratégie « time », `y` doit être déjà trié."""
    rows = np.arange(len(y))
    if strategy == "time":
        cut = len(y) - round(len(y) * test_size)
        train, test = rows[:cut], rows[cut:]
        if groups is not None:
            # Un groupe à cheval sur la coupure se retrouverait des deux côtés.
            train = train[~np.isin(groups[train], groups[test])]
    elif strategy == "group":
        assert groups is not None
        if len(np.unique(groups)) < 4:
            raise NovaError("Il faut au moins 4 groupes distincts pour un découpage par groupe")
        if classification:
            n_splits = max(2, round(1 / test_size))
            _require_groups(groups, n_splits)
            splitter = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
            train, test = next(splitter.split(rows, y, groups))
        else:
            shuffle = GroupShuffleSplit(1, test_size=test_size, random_state=seed)
            train, test = next(shuffle.split(rows, y, groups))
    else:
        train, test = train_test_split(
            rows,
            test_size=test_size,
            random_state=seed,
            stratify=y if strategy == "stratified" else None,
        )
        train, test = np.sort(train), np.sort(test)
    if classification:
        _require_all_classes(y, [(train, test)], "Le jeu de test")
    return train, test


def make_folds(
    y: np.ndarray,
    strategy: str,
    n_folds: int,
    classification: bool,
    groups: np.ndarray | None = None,
    repeats: int = 1,
    seed: int = 42,
) -> list[Fold]:
    """Plis de validation croisée, dans le respect de la stratégie de découpage.

    Les plis temporels ne se répètent pas : il n'existe qu'un seul ordre.
    """
    if strategy == "time":
        folds = [(tr, va) for tr, va in TimeSeriesSplit(n_folds).split(y)]
        if groups is not None:
            folds = [(tr[~np.isin(groups[tr], groups[va])], va) for tr, va in folds]
            if any(len(tr) == 0 for tr, _ in folds):
                raise NovaError("Chaque groupe s'étale sur toute la période : retirez le temps")
    else:
        if strategy == "stratified":
            smallest = np.unique(y, return_counts=True)[1].min()
            if smallest < n_folds:
                raise NovaError(
                    f"La classe la plus rare n'a que {smallest} lignes d'entraînement : "
                    f"impossible d'en mettre dans {n_folds} plis. Réduisez le nombre de plis, "
                    "ou regroupez cette classe avec une autre."
                )
        folds = []
        for repeat in range(repeats):
            state = seed + repeat
            if strategy == "group":
                assert groups is not None
                _require_groups(groups, n_folds)
                cls = StratifiedGroupKFold if classification else GroupKFold
                splits = cls(n_folds, shuffle=True, random_state=state).split(y, y, groups)
            elif strategy == "stratified":
                splits = StratifiedKFold(n_folds, shuffle=True, random_state=state).split(y, y)
            else:
                splits = KFold(n_folds, shuffle=True, random_state=state).split(y)
            folds.extend((tr, va) for tr, va in splits)
    if classification:
        _require_all_classes(y, folds, "Un pli de validation croisée")
    return folds


def _require_groups(groups: np.ndarray, n_folds: int) -> None:
    n_groups = len(np.unique(groups))
    if n_groups < n_folds:
        raise NovaError(f"{n_groups} groupes distincts ne suffisent pas pour {n_folds} plis")


def _require_all_classes(y: np.ndarray, folds: list[Fold], what: str) -> None:
    n_classes = len(np.unique(y))
    for train, test in folds:
        if len(np.unique(y[train])) < n_classes or len(np.unique(y[test])) < n_classes:
            raise NovaError(
                f"{what} ne contient pas toutes les classes : les scores seraient faux. "
                "Regroupez les classes rares ou réduisez le nombre de plis."
            )
