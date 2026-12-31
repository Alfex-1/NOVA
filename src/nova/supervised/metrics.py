"""Métriques, toujours affichées dans leur unité et leur signe naturels.

scikit-learn inverse le signe des erreurs pour pouvoir tout maximiser. Ici, le sens de
l'optimisation est un attribut (`greater_is_better`) et la valeur affichée n'est jamais modifiée.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn import metrics as skm

from nova.config import Task


@dataclass(frozen=True)
class Metric:
    """Une métrique et tout ce qu'il faut pour la calculer et l'interpréter."""

    name: str
    label: str
    task: Task
    greater_is_better: bool
    function: Callable[[np.ndarray, np.ndarray], float]
    needs_proba: bool = False
    note: str = ""

    @property
    def bounds(self) -> tuple[float, float]:
        """Valeurs extrêmes possibles, pour ne pas afficher d'intervalle absurde."""
        if not self.greater_is_better:
            return (0.0, np.inf)
        return (-1.0 if self.name == "mcc" else -np.inf if self.name == "r2" else 0.0, 1.0)

    def compute(self, y_true: Any, y_pred: Any, y_proba: Any = None) -> float:
        """Valeur de la métrique. `y_proba` est la matrice (n, classes) de `predict_proba`."""
        if not self.needs_proba:
            return float(self.function(np.asarray(y_true), np.asarray(y_pred)))
        if y_proba is None:
            raise ValueError(f"{self.name} exige des probabilités")
        return float(self.function(np.asarray(y_true), np.asarray(y_proba)))

    def oriented(self, value: Any) -> Any:
        """Valeur dont le signe est tel que « plus grand » veut toujours dire « meilleur »."""
        return value if self.greater_is_better else -value

    def score(self, estimator: Any, X: Any, y: Any) -> float:
        proba = estimator.predict_proba(X) if self.needs_proba else None
        pred = None if self.needs_proba else estimator.predict(X)
        return self.compute(y, pred, proba)

    def sklearn_scorer(self, estimator: Any, X: Any, y: Any) -> float:
        """Scorer compatible scikit-learn (plus grand = meilleur)."""
        return float(self.oriented(self.score(estimator, X, y)))


def _roc_auc(y: np.ndarray, proba: np.ndarray) -> float:
    if proba.shape[1] == 2:
        return skm.roc_auc_score(y, proba[:, 1])
    return skm.roc_auc_score(
        y, proba, multi_class="ovr", average="macro", labels=np.arange(proba.shape[1])
    )


def _average_precision(y: np.ndarray, proba: np.ndarray) -> float:
    if proba.shape[1] == 2:
        return skm.average_precision_score(y, proba[:, 1])
    one_hot = np.eye(proba.shape[1])[y.astype(int)]
    return skm.average_precision_score(one_hot, proba, average="macro")


def _log_loss(y: np.ndarray, proba: np.ndarray) -> float:
    return skm.log_loss(y, proba, labels=np.arange(proba.shape[1]))


def _brier(y: np.ndarray, proba: np.ndarray) -> float:
    """Score de Brier : en binaire, sur la classe positive ; sinon, somme sur les classes."""
    if proba.shape[1] == 2:
        return float(np.mean((proba[:, 1] - y) ** 2))
    return float(np.mean(np.sum((proba - np.eye(proba.shape[1])[y.astype(int)]) ** 2, axis=1)))


def _f1_macro(y: np.ndarray, pred: np.ndarray) -> float:
    return skm.f1_score(y, pred, average="macro", zero_division=0)


def _f1_weighted(y: np.ndarray, pred: np.ndarray) -> float:
    return skm.f1_score(y, pred, average="weighted", zero_division=0)


def _precision_macro(y: np.ndarray, pred: np.ndarray) -> float:
    return skm.precision_score(y, pred, average="macro", zero_division=0)


def _balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    # Rappel moyen des classes présentes, sans l'avertissement de scikit-learn.
    return float(np.mean([np.mean(pred[y == label] == label) for label in np.unique(y)]))


_ALL = [
    Metric("rmse", "RMSE", "regression", False, skm.root_mean_squared_error),
    Metric("mae", "MAE", "regression", False, skm.mean_absolute_error),
    Metric("r2", "R²", "regression", True, skm.r2_score),
    Metric("medae", "Erreur absolue médiane", "regression", False, skm.median_absolute_error),
    Metric(
        "mape", "MAPE", "regression", False, skm.mean_absolute_percentage_error,
        note="Explose quand la cible approche zéro et favorise les modèles qui sous-estiment.",
    ),
    Metric("roc_auc", "ROC AUC", "classification", True, _roc_auc, needs_proba=True),
    Metric(
        "average_precision", "Précision moyenne (PR AUC)", "classification", True,
        _average_precision, needs_proba=True,
        note="À préférer à la ROC AUC quand la classe positive est rare.",
    ),
    Metric(
        "log_loss", "Log loss", "classification", False, _log_loss, needs_proba=True,
        note="Juge la qualité des probabilités, pas seulement le classement.",
    ),
    Metric("brier", "Score de Brier", "classification", False, _brier, needs_proba=True),
    Metric("balanced_accuracy", "Exactitude équilibrée", "classification", True, _balanced_accuracy),
    Metric("f1_macro", "F1 macro", "classification", True, _f1_macro),
    Metric("f1_weighted", "F1 pondéré", "classification", True, _f1_weighted),
    Metric("precision_macro", "Précision macro", "classification", True, _precision_macro),
    Metric("mcc", "Corrélation de Matthews", "classification", True, skm.matthews_corrcoef),
    Metric(
        "accuracy", "Exactitude", "classification", True, skm.accuracy_score,
        note="Trompeuse dès que les classes sont déséquilibrées.",
    ),
]  # fmt: skip

METRICS: dict[str, Metric] = {m.name: m for m in _ALL}


def metrics_for(task: Task) -> list[Metric]:
    """Métriques disponibles pour une tâche, la première étant le choix par défaut."""
    return [m for m in _ALL if m.task == task]
