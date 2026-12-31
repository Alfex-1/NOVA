"""Évaluation et comparaison des modèles."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.pipeline import Pipeline

from nova.config import Task
from nova.supervised.metrics import METRICS, Metric
from nova.supervised.models import Params
from nova.supervised.splitting import Fold


@dataclass
class ModelResult:
    """Tout ce que la validation croisée apprend d'un modèle."""

    name: str
    label: str
    valid_scores: pd.DataFrame  # une ligne par pli, une colonne par métrique
    train_scores: pd.DataFrame
    oof_rows: np.ndarray  # lignes prédites hors pli (premier passage de la validation croisée)
    oof_pred: np.ndarray
    oof_proba: np.ndarray | None
    seconds: float
    params: Params = field(default_factory=dict)
    params_by_fold: list[Params] = field(default_factory=list)
    history: pd.DataFrame | None = None


def cross_validate_model(
    name: str,
    label: str,
    make_estimator: Callable[[np.ndarray], tuple[Any, Params]],
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[Fold],
    metrics: list[Metric],
    n_folds: int,
) -> ModelResult:
    """Évalue une procédure sur des plis externes.

    Args:
        make_estimator: reçoit les lignes d'entraînement du pli et renvoie un estimateur non
            ajusté et ses paramètres. En validation imbriquée, c'est là qu'a lieu l'optimisation.
        n_folds: nombre de plis d'un passage. Seul le premier passage fournit les prédictions
            hors pli, pour que chaque ligne n'y figure qu'une fois.
    """
    start = time.perf_counter()
    valid_scores, train_scores, params_by_fold = [], [], []
    rows, preds, probas = [], [], []
    for i, (train, valid) in enumerate(folds):
        estimator, params = make_estimator(train)
        estimator.fit(X.iloc[train], y[train])
        params_by_fold.append(params)
        pred, proba = predict(estimator, X.iloc[valid])
        valid_scores.append(_all_scores(metrics, y[valid], pred, proba))
        train_scores.append(_all_scores(metrics, y[train], *predict(estimator, X.iloc[train])))
        if i < n_folds:
            rows.append(valid)
            preds.append(pred)
            if proba is not None:
                probas.append(proba)
    return ModelResult(
        name=name,
        label=label,
        valid_scores=pd.DataFrame(valid_scores),
        train_scores=pd.DataFrame(train_scores),
        oof_rows=np.concatenate(rows),
        oof_pred=np.concatenate(preds),
        oof_proba=np.concatenate(probas) if probas else None,
        seconds=time.perf_counter() - start,
        params_by_fold=params_by_fold,
    )


def predict(estimator: Any, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray | None]:
    """Prédictions, et probabilités si l'estimateur en fournit."""
    if not hasattr(estimator, "predict_proba"):
        return np.asarray(estimator.predict(X), dtype=float), None
    proba = np.asarray(estimator.predict_proba(X), dtype=float)
    proba = proba / proba.sum(axis=1, keepdims=True)  # XGBoost renvoie des float32
    return proba.argmax(axis=1), proba


def _all_scores(
    metrics: list[Metric], y: np.ndarray, pred: np.ndarray, proba: np.ndarray | None
) -> dict[str, float]:
    return {m.name: m.compute(y, pred, proba) for m in metrics}


def baseline_estimator(task: Task, metric: Metric) -> Pipeline:
    """Prédiction constante : la médiane minimise la MAE, la moyenne minimise la RMSE."""
    if task == "classification":
        return Pipeline([("model", DummyClassifier(strategy="prior"))])
    strategy = "median" if metric.name in ("mae", "medae", "mape") else "mean"
    return Pipeline([("model", DummyRegressor(strategy=strategy))])


def corrected_standard_error(values: np.ndarray, test_train_ratio: float) -> float:
    """Erreur standard corrigée de Nadeau et Bengio (2003).

    Les plis partagent leurs données d'entraînement : leurs scores sont corrélés, et l'erreur
    standard habituelle (écart-type / √k) est bien trop petite.
    """
    k = len(values)
    if k < 2:
        return float("nan")
    return float(np.sqrt((1 / k + test_train_ratio) * np.var(values, ddof=1)))


def compare_models(
    results: dict[str, ModelResult], metric: Metric, folds: list[Fold], best: str
) -> pd.DataFrame:
    """Tableau comparatif, avec test apparié de chaque modèle contre le modèle retenu.

    Les p-values sont ajustées par la méthode de Holm. Elles restent indicatives : le modèle de
    référence a été choisi sur ces mêmes scores.
    """
    ratio = float(np.mean([len(va) / len(tr) for tr, va in folds]))
    k = len(folds)
    quantile = stats.t.ppf(0.975, k - 1)
    reference = results[best].valid_scores[metric.name].to_numpy()
    rows = []
    for name, result in results.items():
        values = result.valid_scores[metric.name].to_numpy()
        error = corrected_standard_error(values, ratio)
        difference = metric.oriented(reference) - metric.oriented(values)
        diff_error = corrected_standard_error(difference, ratio)
        p_value = np.nan
        if name != best and diff_error > 0:
            p_value = float(2 * stats.t.sf(abs(difference.mean()) / diff_error, k - 1))
        rows.append(
            {
                "name": name,
                "label": result.label,
                "mean": values.mean(),
                "std": values.std(ddof=1),
                "ci_low": max(values.mean() - quantile * error, metric.bounds[0]),
                "ci_high": min(values.mean() + quantile * error, metric.bounds[1]),
                "se": error,
                "train_mean": result.train_scores[metric.name].mean(),
                "p_value": p_value,
                "seconds": result.seconds,
            }
        )
    table = pd.DataFrame(rows)
    tested = table["p_value"].notna()
    table.loc[tested, "p_value"] = holm(table.loc[tested, "p_value"].to_numpy())
    order = np.argsort(-metric.oriented(table["mean"].to_numpy()), kind="stable")
    return table.iloc[order].reset_index(drop=True)


def holm(p_values: np.ndarray) -> np.ndarray:
    """Ajustement de Holm : contrôle le risque d'au moins une fausse découverte."""
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.maximum.accumulate(p_values[order] * (m - np.arange(m)))
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def select_model(table: pd.DataFrame, metric: Metric, rule: str, complexity: dict[str, int]) -> str:
    """Choisit le modèle : le meilleur, ou le plus simple à moins d'une erreur standard de lui."""
    score = metric.oriented(table["mean"].to_numpy())
    best = int(np.argmax(score))
    if rule == "best":
        return str(table["name"].iloc[best])
    eligible = table[score >= score[best] - table["se"].iloc[best]]
    ranks = eligible["name"].map(complexity)
    simplest = eligible[ranks == ranks.min()]
    order = metric.oriented(simplest["mean"].to_numpy())
    return str(simplest["name"].iloc[int(np.argmax(order))])


def bootstrap_scores(
    y: np.ndarray,
    pred: np.ndarray,
    proba: np.ndarray | None,
    metrics: list[Metric],
    strategy: str = "random",
    groups: np.ndarray | None = None,
    n_resamples: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Scores sur le test avec intervalles à 95 % par bootstrap (centiles).

    On rééchantillonne l'unité indépendante : la ligne, le groupe entier s'il y a des groupes,
    ou un bloc de lignes consécutives si les données sont ordonnées dans le temps.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    n_resamples = min(n_resamples, max(200, int(2e7 // n)))
    draw = _resampler(n, strategy, groups, rng)
    n_classes = len(np.unique(y)) if proba is not None else 0
    samples: dict[str, list[float]] = {m.name: [] for m in metrics}
    for _ in range(n_resamples):
        rows = draw()
        if n_classes and len(np.unique(y[rows])) < n_classes:
            continue
        drawn_proba = None if proba is None else proba[rows]
        for m in metrics:
            samples[m.name].append(m.compute(y[rows], pred[rows], drawn_proba))
    out = []
    for m in metrics:
        low, high = (
            np.percentile(samples[m.name], [2.5, 97.5]) if samples[m.name] else (np.nan, np.nan)
        )
        out.append(
            {
                "metric": m.name,
                "label": m.label,
                "value": m.compute(y, pred, proba),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(out)


def _resampler(
    n: int, strategy: str, groups: np.ndarray | None, rng: np.random.Generator
) -> Callable[[], np.ndarray]:
    if groups is not None:
        members = list(pd.Series(np.arange(n)).groupby(groups).indices.values())
        return lambda: np.concatenate(
            [members[i] for i in rng.integers(0, len(members), len(members))]
        )
    if strategy == "time":
        length = max(1, round(n ** (1 / 3)))
        n_blocks = int(np.ceil(n / length))
        offsets = np.arange(length)
        return lambda: (rng.integers(0, n - length + 1, n_blocks)[:, None] + offsets).ravel()[:n]
    return lambda: rng.integers(0, n, n)


def metrics_to_compute(metric: str, extra: list[str]) -> list[Metric]:
    return [METRICS[name] for name in dict.fromkeys([metric, *extra])]
