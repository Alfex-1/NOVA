"""Diagnostics : biais-variance, courbe d'apprentissage, calibration, seuil, dérive."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from nova.config import ColumnRoles
from nova.preprocessing import build_preprocessor
from nova.supervised.evaluation import predict
from nova.supervised.experiment import ExperimentResult, make_pipeline


@dataclass
class BiasVariance:
    """Décomposition de l'erreur d'un modèle réentraîné sur des échantillons différents.

    En régression, `loss = bias + variance` (biais au carré, bruit irréductible compris, car il
    est impossible de les séparer sans connaître la vraie fonction). En classification, d'après
    Domingos (2000) : le biais est l'erreur du vote majoritaire, et `variance` est la part nette,
    c'est-à-dire ce que l'instabilité ajoute à l'erreur (elle peut être négative).
    """

    loss: float
    bias: float
    variance: float
    reference_loss: float  # erreur d'une prédiction constante, pour situer les autres
    n_rounds: int

    @property
    def verdict(self) -> str:
        if self.loss >= self.reference_loss:
            return "Le modèle ne fait pas mieux qu'une constante : il n'apprend rien d'utile."
        share = self.variance / self.loss if self.loss > 0 else 0.0
        if share > 0.25 and self.variance > 0.05 * self.reference_loss:
            return (
                "L'instabilité domine : le modèle change trop d'un échantillon à l'autre. "
                "Régularisez, simplifiez, ou ajoutez des données."
            )
        if self.bias > 0.5 * self.reference_loss:
            return (
                "Le biais (ou le bruit) domine : le modèle rate une partie du signal, ou ce "
                "signal n'est pas dans vos variables. Plus de lignes n'y changera pas grand-chose."
            )
        return "Équilibre sain : l'erreur est nettement sous celle d'une constante et le modèle est stable."


def bias_variance(
    result: ExperimentResult, name: str | None = None, n_rounds: int = 25, max_rows: int = 5000
) -> BiasVariance:
    """Réentraîne le modèle sur `n_rounds` échantillons bootstrap et décompose l'erreur.

    L'erreur est mesurée sur un pli de validation de l'entraînement. Le jeu de test n'est pas
    utilisé : ce diagnostic sert à modifier le modèle.
    """
    name = name or result.selected
    config, X, y = result.config, result.data.X_train, result.data.y_train
    rng = np.random.default_rng(config.seed)
    train, valid = result.folds[-1]
    if len(train) > max_rows:
        train = rng.choice(train, max_rows, replace=False)
    if len(valid) > max_rows:
        valid = rng.choice(valid, max_rows, replace=False)
    params = result.results[name].params
    n_classes = len(np.unique(y[train]))
    classification = config.modeling.task == "classification"

    predictions: list[np.ndarray] = []
    while len(predictions) < n_rounds:
        rows = rng.choice(train, len(train), replace=True)
        if classification and len(np.unique(y[rows])) < n_classes:
            continue
        model = make_pipeline(name, params, config, y[rows]).fit(X.iloc[rows], y[rows])
        predictions.append(predict(model, X.iloc[valid])[0])
    pred, truth = np.array(predictions), y[valid]

    if classification:
        votes = np.apply_along_axis(np.bincount, 0, pred.astype(int), minlength=n_classes)
        loss = float(np.mean(pred != truth))
        bias = float(np.mean(votes.argmax(axis=0) != truth))
        majority = np.bincount(y[train].astype(int)).argmax()
        reference = float(np.mean(truth != majority))
        return BiasVariance(loss, bias, loss - bias, reference, n_rounds)
    return BiasVariance(
        loss=float(np.mean((pred - truth) ** 2)),
        bias=float(np.mean((pred.mean(axis=0) - truth) ** 2)),
        variance=float(np.mean(pred.var(axis=0))),
        reference_loss=float(np.mean((truth - y[train].mean()) ** 2)),
        n_rounds=n_rounds,
    )


def learning_curve(
    result: ExperimentResult,
    name: str | None = None,
    fractions: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0),
    max_rows: int = 50_000,
) -> pd.DataFrame:
    """Score d'entraînement et de validation selon la quantité de données."""
    name = name or result.selected
    config, metric = result.config, result.metric
    X, y = result.data.X_train, result.data.y_train
    rng = np.random.default_rng(config.seed)
    folds = result.folds[: config.modeling.outer_folds]
    rows = []
    for fraction in fractions:
        train_scores, valid_scores, sizes = [], [], []
        for train, valid in folds:
            # Ordre temporel : on garde les lignes les plus récentes, pas un tirage au hasard.
            pool = train if config.split_strategy == "time" else rng.permutation(train)
            subset = pool[-max(20, int(min(len(pool), max_rows) * fraction)) :]
            if metric.task == "classification" and len(np.unique(y[subset])) < len(np.unique(y)):
                continue
            model = make_pipeline(name, result.results[name].params, config, y[subset])
            model.fit(X.iloc[subset], y[subset])
            sizes.append(len(subset))
            train_scores.append(metric.score(model, X.iloc[subset], y[subset]))
            valid_scores.append(metric.score(model, X.iloc[valid], y[valid]))
        if sizes:
            rows.append(
                {
                    "n": round(float(np.mean(sizes))),
                    "train": np.mean(train_scores),
                    "valid": np.mean(valid_scores),
                    "valid_std": np.std(valid_scores, ddof=1) if len(sizes) > 1 else np.nan,
                }
            )
    return pd.DataFrame(rows).drop_duplicates("n")


def calibration_table(y: np.ndarray, proba: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Probabilité annoncée contre fréquence observée, par groupes d'effectifs égaux.

    Args:
        y: 1 pour la classe positive, 0 sinon.
        proba: probabilité de la classe positive.
    """
    groups = pd.qcut(proba, bins, duplicates="drop")
    grouped = pd.DataFrame({"y": y, "proba": proba}).groupby(groups, observed=True)
    table = grouped.agg(predicted=("proba", "mean"), observed=("y", "mean"), n=("y", "size"))
    # Intervalle de Wilson, fiable même avec peu de lignes par groupe.
    z, n, p = 1.96, table["n"], table["observed"]
    center = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    table["ci_low"], table["ci_high"] = center - half, center + half
    return table.reset_index(drop=True)


def threshold_table(y: np.ndarray, proba: np.ndarray) -> pd.DataFrame:
    """Précision, rappel et F1 de la classe positive pour chaque seuil de décision.

    À calculer sur les prédictions hors pli : choisir un seuil sur le test le contaminerait.
    """
    thresholds = np.round(np.linspace(0.02, 0.98, 49), 2)
    rows = []
    for threshold in thresholds:
        predicted = proba >= threshold
        tp = float(np.sum(predicted & (y == 1)))
        precision = tp / predicted.sum() if predicted.any() else np.nan
        recall = tp / max(np.sum(y == 1), 1)
        f1 = 2 * tp / (predicted.sum() + np.sum(y == 1))
        rows.append(
            {
                "threshold": threshold,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "flagged": float(predicted.mean()),
            }
        )
    return pd.DataFrame(rows)


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    """Ajustement de Benjamini-Hochberg : contrôle la part de fausses découvertes."""
    m = len(p_values)
    order = np.argsort(p_values)[::-1]
    adjusted = np.minimum.accumulate(p_values[order] * m / np.arange(m, 0, -1))
    out = np.empty(m)
    out[order] = np.minimum(adjusted, 1.0)
    return out


def drift_table(reference: pd.DataFrame, current: pd.DataFrame, roles: ColumnRoles) -> pd.DataFrame:
    """Compare la distribution de chaque variable entre deux jeux de données.

    Kolmogorov-Smirnov ou khi-deux, avec p-values corrigées (Benjamini-Hochberg) : sans
    correction, 20 variables identiques donnent en moyenne une fausse alerte à 5 %. Le PSI mesure
    l'ampleur de l'écart, que la p-value ne donne pas : sur un gros fichier, tout est significatif.
    """
    rows = []
    for column in roles.features:
        a, b = reference[column].dropna(), current[column].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        if column in roles.numeric or column in roles.date:
            a, b = (
                a.astype("int64" if column in roles.date else float),
                b.astype("int64" if column in roles.date else float),
            )
            p_value = float(stats.ks_2samp(a, b).pvalue)
            edges = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
            inner = edges[1:-1] if len(edges) > 2 else edges[:1]
            share_a = np.bincount(np.searchsorted(inner, a, "right"), minlength=len(inner) + 1)
            share_b = np.bincount(np.searchsorted(inner, b, "right"), minlength=len(inner) + 1)
            test = "Kolmogorov-Smirnov"
        else:
            counts = pd.concat([a.value_counts(), b.value_counts()], axis=1).fillna(0)
            share_a, share_b = counts.to_numpy().T
            test = "Khi-deux"
            p_value = (
                float(stats.chi2_contingency(counts.to_numpy()).pvalue) if len(counts) > 1 else 1.0
            )
        rows.append(
            {"variable": column, "test": test, "p_value": p_value, "psi": _psi(share_a, share_b)}
        )
    table = pd.DataFrame(rows, columns=["variable", "test", "p_value", "psi"])
    if not table.empty:
        table["p_adjusted"] = benjamini_hochberg(table["p_value"].to_numpy())
        table["drift"] = (table["p_adjusted"] < 0.05) & (table["psi"] > 0.1)
    return table.sort_values("psi", ascending=False, ignore_index=True)


def _psi(a: np.ndarray, b: np.ndarray) -> float:
    pa = (a + 0.5) / (a.sum() + 0.5 * len(a))
    pb = (b + 0.5) / (b.sum() + 0.5 * len(b))
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def adversarial_auc(result: ExperimentResult, max_rows: int = 5000) -> float:
    """AUC d'un classifieur chargé de distinguer l'entraînement du test.

    Autour de 0,5, les deux jeux sont indiscernables. Contrairement aux tests variable par
    variable, cette mesure voit aussi les écarts dans les interactions.
    """
    config = result.config
    a, b = result.data.X_train, result.data.X_test
    a = a.sample(min(len(a), max_rows), random_state=config.seed)
    b = b.sample(min(len(b), max_rows), random_state=config.seed)
    X, origin = pd.concat([a, b]), np.r_[np.zeros(len(a), int), np.ones(len(b), int)]
    settings = config.preprocess.model_copy(
        update={"redundancy_threshold": None, "nominal_encoding": "onehot", "pca_variance": None}
    )
    encoded = build_preprocessor(
        config.roles, settings, "classification", False, config.seed
    ).fit_transform(X)
    model = RandomForestClassifier(
        200, min_samples_leaf=5, class_weight="balanced", random_state=config.seed, n_jobs=-1
    )
    folds = StratifiedKFold(5, shuffle=True, random_state=config.seed)
    proba = cross_val_predict(model, encoded, origin, cv=folds, method="predict_proba")[:, 1]
    return float(roc_auc_score(origin, proba))
