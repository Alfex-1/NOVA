"""Déroulé complet d'une expérience supervisée."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from nova.errors import NovaError
from nova.preprocessing import build_preprocessor
from nova.supervised.bundle import ModelBundle
from nova.supervised.config import SupervisedConfig
from nova.supervised.data import Dataset, prepare_dataset
from nova.supervised.evaluation import (
    ModelResult,
    baseline_estimator,
    bootstrap_scores,
    compare_models,
    cross_validate_model,
    metrics_to_compute,
    predict,
    select_model,
)
from nova.supervised.metrics import METRICS, Metric
from nova.supervised.models import MODELS, ModelContext, Params, build_estimator
from nova.supervised.splitting import Fold, make_folds
from nova.supervised.tuning import tune

BASELINE = "baseline"
Progress = Callable[[float, str], None]


@dataclass
class ExperimentResult:
    """Résultat d'une expérience."""

    config: SupervisedConfig
    data: Dataset
    folds: list[Fold]
    results: dict[str, ModelResult]
    comparison: pd.DataFrame
    selected: str
    test_scores: pd.DataFrame
    test_pred: np.ndarray
    test_proba: np.ndarray | None
    pipeline: Pipeline  # Ajusté sur l'entraînement seul : c'est lui que le test a noté.
    warnings: list[str] = field(default_factory=list)

    @property
    def metric(self) -> Metric:
        return METRICS[self.config.modeling.metric]

    @property
    def best(self) -> ModelResult:
        return self.results[self.selected]

    @cached_property
    def bundle(self) -> ModelBundle:
        """Modèle à exporter, réentraîné sur toutes les données si la configuration le demande."""
        if not self.config.refit_on_all:
            pipeline, trained_on = self.pipeline, "entraînement"
        else:
            X = pd.concat([self.data.X_train, self.data.X_test])
            y = np.concatenate([self.data.y_train, self.data.y_test])
            pipeline = make_pipeline(self.selected, self.best.params, self.config, y)
            pipeline.fit(X, y)
            trained_on = "entraînement + test"
        return ModelBundle(
            pipeline, self.config.roles, self.data.classes, self.best.label, trained_on
        )


def model_context(config: SupervisedConfig, y: np.ndarray) -> ModelContext:
    m = config.modeling
    return ModelContext(
        task=m.task,
        n_rows=len(y),
        class_counts=tuple(np.bincount(y).tolist()) if m.task == "classification" else (),
        balanced=m.class_weight == "balanced",
        target_transform=m.target_transform,
        seed=config.seed,
        n_jobs=config.n_jobs,
    )


def make_pipeline(name: str, params: Params, config: SupervisedConfig, y: np.ndarray) -> Pipeline:
    """Pipeline complet (prétraitement et modèle), non ajusté."""
    if name == BASELINE:
        return baseline_estimator(config.modeling.task, METRICS[config.modeling.metric])
    spec = MODELS[name]
    prep = build_preprocessor(
        config.roles, config.preprocess, config.modeling.task, spec.needs_scaling, config.seed
    )
    return Pipeline(
        [("prep", prep), ("model", build_estimator(spec, params, model_context(config, y)))]
    )


def run_experiment(
    df: pd.DataFrame,
    config: SupervisedConfig,
    test: pd.DataFrame | None = None,
    progress: Progress | None = None,
) -> ExperimentResult:
    """Exécute une expérience de bout en bout.

    1. Le jeu de test est mis de côté.
    2. Chaque modèle est optimisé et évalué par validation croisée sur l'entraînement.
    3. Un modèle est retenu sur ces seuls scores.
    4. Ce modèle, et lui seul, est noté une fois sur le jeu de test.

    Args:
        df: données brutes, ou données d'entraînement si `test` est fourni.
        config: description complète de l'expérience.
        test: jeu de test externe, facultatif.
        progress: appelée avec un avancement entre 0 et 1 et un message.
    """
    m = config.modeling
    data = prepare_dataset(df, config, test)
    X, y, groups = data.X_train, data.y_train, data.groups_train
    classification = m.task == "classification"
    metric = METRICS[m.metric]
    metrics = metrics_to_compute(m.metric, m.extra_metrics)
    strategy = config.split_strategy

    def folds_for(rows: np.ndarray, n_folds: int, repeats: int, seed: int) -> list[Fold]:
        return make_folds(
            y[rows],
            strategy,
            n_folds,
            classification,
            None if groups is None else groups[rows],
            repeats,
            seed,
        )

    everything = np.arange(len(y))
    repeats = 1 if strategy == "time" else m.outer_repeats
    # Graine différente de celle des plis internes : sinon, sans validation imbriquée, le modèle
    # serait noté exactement sur les plis qui ont servi à l'optimiser.
    outer = folds_for(everything, m.outer_folds, repeats, config.seed + 1000)
    n_studies = (1 + len(outer) if m.nested else 1) * len(m.models)
    counter = _Counter(progress, n_studies * m.n_trials)

    results: dict[str, ModelResult] = {}
    for name in [BASELINE, *m.models]:
        if name == BASELINE:
            make: Any = lambda rows: (make_pipeline(BASELINE, {}, config, y[rows]), {})  # noqa: E731
            results[name] = cross_validate_model(
                name, "Référence (prédiction constante)", make, X, y, outer, metrics, m.outer_folds
            )
            continue

        spec = MODELS[name]

        def search(rows: np.ndarray, spec: Any = spec) -> Any:
            counter.message = f"Optimisation : {spec.label}"
            return tune(
                spec,
                model_context(config, y[rows]),
                build_preprocessor(
                    config.roles, config.preprocess, m.task, spec.needs_scaling, config.seed
                ),
                X.iloc[rows],
                y[rows],
                folds_for(rows, m.inner_folds, 1, config.seed),
                metric,
                m.n_trials,
                m.tuning_max_rows,
                counter.tick,
            )

        final = search(everything)

        def make(
            rows: np.ndarray, name: str = name, final: Any = final, search: Any = search
        ) -> Any:
            params = search(rows).params if m.nested else final.params
            return make_pipeline(name, params, config, y[rows]), params

        result = cross_validate_model(name, spec.label, make, X, y, outer, metrics, m.outer_folds)
        result.params, result.history = final.params, final.history
        results[name] = result

    counter.message = "Évaluation sur le jeu de test"
    counter.show(0.98)
    candidates = {k: v for k, v in results.items() if k != BASELINE}
    ranking = compare_models(candidates, metric, outer, next(iter(candidates)))
    selected = select_model(
        ranking, metric, m.selection_rule, {k: MODELS[k].complexity for k in candidates}
    )
    comparison = compare_models(results, metric, outer, selected)

    pipeline = make_pipeline(selected, results[selected].params, config, y).fit(X, y)
    pred, proba = predict(pipeline, data.X_test)
    test_scores = bootstrap_scores(
        data.y_test, pred, proba, metrics, strategy, data.groups_test, seed=config.seed
    )
    experiment = ExperimentResult(
        config, data, outer, results, comparison, selected, test_scores, pred, proba, pipeline
    )
    experiment.warnings = _warnings(experiment)
    counter.show(1.0)
    return experiment


class _Counter:
    def __init__(self, callback: Progress | None, total: int) -> None:
        self.callback, self.total, self.done, self.message = callback, total, 0, ""

    def tick(self) -> None:
        self.done += 1
        self.show(0.97 * self.done / self.total)

    def show(self, fraction: float) -> None:
        if self.callback is not None:
            self.callback(min(fraction, 1.0), self.message)


def _warnings(r: ExperimentResult) -> list[str]:
    """Ce qu'un relecteur exigeant ferait remarquer."""
    out = list(r.data.notes)
    m, metric = r.config.modeling, r.metric
    table = r.comparison.set_index("name")
    if not m.nested:
        out.append(
            "Scores de validation croisée optimistes : les hyperparamètres ont été choisis sur "
            "ces mêmes lignes. Activez la validation imbriquée, ou fiez-vous au seul test."
        )
    gain = metric.oriented(table.loc[r.selected, "mean"]) - metric.oriented(
        table.loc[BASELINE, "mean"]
    )
    p_value = table.loc[BASELINE, "p_value"]
    if gain <= 0:
        out.append("Aucun modèle ne bat une prédiction constante. Il n'y a rien à exploiter ici.")
    elif p_value > 0.05:
        out.append(
            "L'avantage du modèle retenu sur une prédiction constante n'est pas significatif "
            f"(p = {p_value:.2f})."
        )
    if m.class_weight == "balanced":
        ignored = [
            MODELS[k].label
            for k in m.models
            if not MODELS[k].handles_class_weight or (k == "xgboost" and len(r.data.classes) > 2)
        ]
        if ignored:
            out.append(f"Pondération des classes ignorée par : {', '.join(ignored)}.")
        out.append("La pondération des classes déforme les probabilités prédites.")
    test = r.test_scores.set_index("metric").loc[metric.name]
    low, high = table.loc[r.selected, ["ci_low", "ci_high"]]
    if not low <= test["value"] <= high:
        out.append(
            f"Le score de test ({test['value']:.3g}) sort de l'intervalle de validation croisée "
            f"[{low:.3g} ; {high:.3g}] : comparez les distributions dans l'onglet Dérive."
        )
    return out


def transformed_frames(
    df: pd.DataFrame, config: SupervisedConfig, test: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Données prétraitées (entraînement, test), pour s'en servir hors de NOVA.

    Le prétraitement est appris sur l'entraînement seul. Pour une validation croisée ultérieure,
    préférez le pipeline : refaire des plis sur des données déjà transformées est une fuite.
    """
    data = prepare_dataset(df, config, test)
    scaling = any(MODELS[name].needs_scaling for name in config.modeling.models)
    prep = build_preprocessor(
        config.roles, config.preprocess, config.modeling.task, scaling, config.seed
    )
    X_train = prep.fit_transform(data.X_train, data.y_train)
    X_test = prep.transform(data.X_test)
    if X_train.shape[1] == 0:
        raise NovaError("Le prétraitement n'a conservé aucune variable")
    target = str(config.roles.target)
    labels = np.asarray(data.classes, dtype=object)
    for frame, y in ((X_train, data.y_train), (X_test, data.y_test)):
        frame[target] = labels[y] if data.classes else y
    return X_train, X_test
