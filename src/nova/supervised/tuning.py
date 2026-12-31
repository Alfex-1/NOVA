"""Optimisation des hyperparamètres avec Optuna."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import optuna
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import Pipeline

from nova.supervised.metrics import Metric
from nova.supervised.models import ModelContext, ModelSpec, Params, build_estimator
from nova.supervised.splitting import Fold

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class TuningResult:
    """Meilleurs paramètres et historique de la recherche."""

    params: Params
    score: float  # Dans le sens naturel de la métrique. Optimiste : c'est un maximum.
    history: pd.DataFrame


def tune(
    spec: ModelSpec,
    ctx: ModelContext,
    preprocessor: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    folds: list[Fold],
    metric: Metric,
    n_trials: int,
    max_rows: int | None = None,
    on_trial: Callable[[], None] | None = None,
) -> TuningResult:
    """Cherche les hyperparamètres qui maximisent le score moyen sur les plis.

    Le prétraitement ne dépend pas des hyperparamètres : il est ajusté une fois par pli, sur la
    seule partie entraînement, puis réutilisé par tous les essais. Le résultat est identique à
    un `Pipeline` complet réajusté à chaque essai, pour une fraction du coût.

    La recherche est séquentielle : avec plusieurs essais en parallèle, l'échantillonneur TPE
    n'est plus reproductible, même avec une graine fixe. Ce sont les modèles qui parallélisent.
    """
    rng = np.random.default_rng(ctx.seed)
    data = []
    for train, valid in folds:
        train, valid = _subsample(train, max_rows, rng), _subsample(valid, max_rows, rng)
        fitted = clone(preprocessor)
        X_train = fitted.fit_transform(X.iloc[train], y[train])
        data.append((X_train, y[train], fitted.transform(X.iloc[valid]), y[valid]))

    def objective(trial: optuna.Trial) -> float:
        spec.space(trial, ctx)
        scores: list[float] = []
        for step, (X_train, y_train, X_valid, y_valid) in enumerate(data):
            model = build_estimator(spec, trial.params, ctx)
            with warnings.catch_warnings():
                # Fréquent sur les essais presque sans pénalité : le score les départage.
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X_train, y_train)
            scores.append(metric.sklearn_scorer(model, X_valid, y_valid))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned
        return float(np.mean(scores))

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=ctx.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
    )
    # Premier essai avec des réglages usuels : l'optimisation ne peut pas faire moins bien.
    study.enqueue_trial(spec.defaults, skip_if_exists=True)
    with warnings.catch_warnings():
        # Un défaut inutilisé (l1_ratio sans pénalité L1, par exemple) est sans conséquence.
        warnings.simplefilter("ignore", UserWarning)
        study.optimize(
            objective,
            n_trials=n_trials,
            callbacks=[lambda *_: on_trial()] if on_trial else None,
        )
    history = pd.DataFrame(
        {
            "essai": t.number + 1,
            "score": None if t.value is None else metric.oriented(t.value),
            "interrompu": t.state == optuna.trial.TrialState.PRUNED,
            **t.params,
        }
        for t in study.trials
    )
    return TuningResult(study.best_params, float(metric.oriented(study.best_value)), history)


def _subsample(rows: np.ndarray, max_rows: int | None, rng: np.random.Generator) -> np.ndarray:
    if max_rows is None or len(rows) <= max_rows:
        return rows
    return np.sort(rng.choice(rows, max_rows, replace=False))
