"""Examen des données avant toute modélisation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pandas.api import types as pdt
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from nova.config import ColumnRoles, Task

Kind = Literal["numeric", "nominal", "date", "ignored"]


@dataclass(frozen=True)
class Suggestion:
    """Rôle proposé pour une colonne, et pourquoi."""

    kind: Kind
    reason: str


@dataclass(frozen=True)
class Alert:
    """Problème détecté dans les données."""

    level: Literal["critique", "attention", "info"]
    message: str


def suggest_kind(values: pd.Series) -> Suggestion:
    """Propose un rôle pour une colonne. L'utilisateur garde le dernier mot."""
    present = values.dropna()
    n_unique = present.nunique()
    if n_unique <= 1:
        return Suggestion("ignored", "constante ou vide")
    if pdt.is_datetime64_any_dtype(values):
        return Suggestion("date", "type date")
    if pdt.is_bool_dtype(present):
        return Suggestion("nominal", "booléen")
    if pdt.is_numeric_dtype(values):
        if n_unique == len(present) and len(present) > 20 and pdt.is_integer_dtype(present):
            steps = np.diff(np.sort(present.to_numpy()))
            if (steps == 1).all() or _looks_like_id(str(values.name)):
                return Suggestion("ignored", "identifiant probable")
        if n_unique == 2:
            return Suggestion("nominal", "deux valeurs")
        return Suggestion("numeric", "nombre")
    if _is_date(present):
        return Suggestion("date", "texte lisible comme une date")
    if n_unique > 20 and n_unique > 0.5 * len(present):
        return Suggestion("ignored", "texte presque unique par ligne")
    return Suggestion("nominal", f"{n_unique} modalités")


def _looks_like_id(name: str) -> bool:
    parts = name.lower().replace("-", "_").split("_")
    return bool({"id", "identifiant", "index", "uuid", "code", "num"} & set(parts))


def _is_date(values: pd.Series) -> bool:
    sample = values.astype(str).head(200)
    if not sample.str.contains(r"\d{1,4}[-/]\d{1,2}", regex=True).mean() > 0.95:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return bool(pd.to_datetime(sample, errors="coerce").notna().mean() > 0.95)


def suggest_task(target: pd.Series) -> Task:
    """Classification si la cible est textuelle ou n'a que quelques valeurs entières."""
    present = target.dropna()
    if not pdt.is_numeric_dtype(target) or pdt.is_bool_dtype(target):
        return "classification"
    integers = bool((present % 1 == 0).all())
    return "classification" if integers and present.nunique() <= 10 else "regression"


def suggest_roles(df: pd.DataFrame, target: str | None = None) -> ColumnRoles:
    """Répartition par défaut des colonnes entre les rôles."""
    kinds = {c: suggest_kind(df[c]).kind for c in df.columns if c != target}
    return ColumnRoles(
        target=target,
        numeric=[c for c, k in kinds.items() if k == "numeric"],
        nominal=[c for c, k in kinds.items() if k == "nominal"],
        date=[c for c, k in kinds.items() if k == "date"],
    )


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Une ligne par colonne : type, valeurs manquantes, modalités, distribution."""
    rows = []
    for column in df.columns:
        values = df[column]
        suggestion = suggest_kind(values)
        row = {
            "Variable": column,
            "Rôle proposé": suggestion.kind,
            "Raison": suggestion.reason,
            "Manquants (%)": 100 * values.isna().mean(),
            "Valeurs distinctes": values.nunique(),
        }
        if pdt.is_numeric_dtype(values) and not pdt.is_bool_dtype(values):
            numbers = values.dropna().astype(float)
            row |= {
                "Moyenne": numbers.mean(),
                "Écart-type": numbers.std(),
                "Min": numbers.min(),
                "Médiane": numbers.median(),
                "Max": numbers.max(),
                "Asymétrie": numbers.skew(),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def missing_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Corrélation entre indicateurs de valeurs manquantes.

    Une forte corrélation signale des valeurs absentes ensemble, donc rarement au hasard.
    """
    mask = df.isna()
    mask = mask.loc[:, mask.any() & ~mask.all()]
    return mask.astype(float).corr()


def find_alerts(df: pd.DataFrame, roles: ColumnRoles, task: Task | None = None) -> list[Alert]:
    """Problèmes à régler, ou à connaître, avant de modéliser."""
    alerts: list[Alert] = []
    n = len(df)
    features = [c for c in roles.features if c in df.columns]
    if n < 200:
        alerts.append(
            Alert("attention", f"{n} lignes seulement : attendez-vous à de larges intervalles.")
        )
    if n < 10 * len(features):
        alerts.append(
            Alert("attention", f"{len(features)} variables pour {n} lignes : surajustement facile.")
        )
    if duplicates := int(df.duplicated().sum()):
        alerts.append(Alert("attention", f"{duplicates} lignes en double."))
    for column in features:
        share = df[column].isna().mean()
        if share > 0.5:
            alerts.append(
                Alert("attention", f"« {column} » est vide à {share:.0%} : utile, vraiment ?")
            )
    for column in roles.nominal:
        if (levels := df[column].nunique()) > 50:
            alerts.append(
                Alert("info", f"« {column} » a {levels} modalités : préférez l'encodage par cible.")
            )
    if roles.target is not None and task is not None:
        alerts.extend(_target_alerts(df, roles, task))
    rank = {"critique": 0, "attention": 1, "info": 2}
    return sorted(alerts, key=lambda a: rank[a.level])


def _target_alerts(df: pd.DataFrame, roles: ColumnRoles, task: Task) -> list[Alert]:
    alerts = []
    target = df[roles.target]
    if missing := int(target.isna().sum()):
        alerts.append(Alert("info", f"{missing} lignes sans cible seront retirées."))
    if task == "classification":
        share = target.value_counts(normalize=True)
        if 1 < len(share) <= 50 and share.iloc[-1] < 0.1:
            alerts.append(
                Alert(
                    "attention",
                    f"Classe « {share.index[-1]} » rare ({share.iloc[-1]:.1%}) : l'exactitude "
                    "serait trompeuse, utilisez la précision moyenne ou le log loss.",
                )
            )
    for column, score in single_variable_scores(df, roles, task).items():
        if score > 0.98:
            alerts.append(
                Alert(
                    "critique",
                    f"« {column} » prédit la cible presque parfaitement à elle seule "
                    f"(score {score:.2f}). Est-elle connue au moment de prédire ? Sinon, "
                    "c'est une fuite : retirez-la.",
                )
            )
    return alerts


def single_variable_scores(
    df: pd.DataFrame, roles: ColumnRoles, task: Task, max_rows: int = 3000
) -> dict[str, float]:
    """Score en validation croisée (R² ou exactitude équilibrée) d'un arbre par variable."""
    df = df[df[roles.target].notna()]
    df = df.sample(min(len(df), max_rows), random_state=0)
    y = df[roles.target]
    if task == "classification":
        y = y.astype(str)
        counts = y.value_counts()
        df = df[y.isin(counts[counts >= 5].index)]
        y = y[df.index] if y.index.is_unique else y[y.isin(counts[counts >= 5].index)]
        if y.nunique() < 2:
            return {}
        model = DecisionTreeClassifier(min_samples_leaf=3, class_weight="balanced", random_state=0)
        cv, scoring = StratifiedKFold(5, shuffle=True, random_state=0), "balanced_accuracy"
    else:
        y = pd.to_numeric(y, errors="coerce").fillna(0.0)
        model = DecisionTreeRegressor(min_samples_leaf=5, random_state=0)
        cv, scoring = KFold(5, shuffle=True, random_state=0), "r2"
    if len(y) < 30:
        return {}
    scores = {}
    for column in [*roles.numeric, *roles.nominal, *roles.ordinal]:
        values = df[column]
        if column not in roles.numeric:
            values = values.astype(str).astype("category").cat.codes
        x = pd.to_numeric(values, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)
        scores[column] = float(
            cross_val_score(model, x.to_frame(), y, cv=cv, scoring=scoring).mean()
        )
    return scores
