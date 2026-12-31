"""Clustering : choix de l'algorithme et du nombre de groupes, et validation du résultat."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from nova.config import ColumnRoles
from nova.errors import NovaError
from nova.preprocessing import harmonize
from nova.unsupervised.common import prepare, sample_rows
from nova.unsupervised.config import ClusteringConfig

LABELS = {
    "kmeans": "K-means",
    "gmm": "Mélange gaussien",
    "agglomerative": "Hiérarchique (Ward)",
    "hdbscan": "HDBSCAN",
}
NOISE = -1
_SILHOUETTE_ROWS = 3000
_STABILITY_ROWS = 2000


@dataclass
class ClusterBundle:
    """Clustering exporté : attribue un groupe à de nouvelles lignes brutes."""

    prep: Pipeline
    assigner: Any
    roles: ColumnRoles

    def predict(self, df: pd.DataFrame) -> pd.Series:
        labels = self.assigner.predict(self.prep.transform(harmonize(df, self.roles)).to_numpy())
        return pd.Series(labels, index=df.index, name="groupe")


@dataclass
class ClusteringResult:
    """Résultat d'une recherche de groupes."""

    config: ClusteringConfig
    candidates: pd.DataFrame
    algorithm: str
    k: int
    labels: pd.Series  # un groupe par ligne du fichier ; -1 : bruit (HDBSCAN)
    silhouettes: pd.DataFrame  # silhouette par ligne, sur un échantillon
    null_silhouettes: np.ndarray
    p_value: float
    profile: pd.DataFrame
    bundle: ClusterBundle
    warnings: list[str] = field(default_factory=list)

    @property
    def chosen(self) -> pd.Series:
        table = self.candidates
        return table[(table["algorithm"] == self.algorithm) & (table["k"] == self.k)].iloc[0]


def run_clustering(
    df: pd.DataFrame,
    config: ClusteringConfig,
    progress: Callable[[float, str], None] | None = None,
) -> ClusteringResult:
    """Compare les algorithmes et les nombres de groupes, puis met le meilleur à l'épreuve.

    Le choix se fait sur la silhouette. Elle est toujours calculable, y compris sur du bruit :
    deux garde-fous l'accompagnent donc, la stabilité (les groupes survivent-ils à un
    rééchantillonnage ?) et un test par permutation (fait-on mieux que sur des données dont on a
    détruit les relations entre variables ?).
    """
    show = progress or (lambda fraction, message: None)
    X, prep = prepare(df, config)
    rows = sample_rows(len(X), config.max_rows, config.seed)
    X_fit = X.iloc[rows]
    Z = prep.transform(X_fit).to_numpy()
    if len(np.unique(Z, axis=0)) <= config.k_max:
        raise NovaError("Moins de lignes distinctes que de groupes demandés")

    grid = [
        (algorithm, k) for algorithm in config.algorithms for k in _grid(algorithm, config, len(Z))
    ]
    records, fitted = [], {}
    for i, (algorithm, setting) in enumerate(grid):
        show(0.7 * i / len(grid), f"{LABELS[algorithm]}, réglage {setting}")
        model, labels = _fit(algorithm, setting, Z, config.seed)
        k = len(set(labels) - {NOISE})
        if k < 2:
            continue
        records.append(
            {
                "algorithm": algorithm,
                "label": LABELS[algorithm],
                "setting": setting,
                "k": k,
                **_indices(Z, labels, config.seed),
                "stability": _stability(algorithm, setting, Z, config),
                "smallest": int(min(np.sum(labels == c) for c in set(labels) - {NOISE})),
                "noise": float(np.mean(labels == NOISE)),
                "bic": model.bic(Z) if algorithm == "gmm" else np.nan,
            }
        )
        fitted[(algorithm, setting)] = (model, labels)
    if not records:
        raise NovaError("Aucun algorithme n'a trouvé au moins deux groupes dans ces données")

    candidates = pd.DataFrame(records).sort_values("silhouette", ascending=False)
    # HDBSCAN peut trouver le même nombre de groupes avec plusieurs réglages : on garde le meilleur.
    candidates = candidates.drop_duplicates(["algorithm", "k"]).reset_index(drop=True)
    best = candidates.iloc[0]
    model, labels = fitted[(best["algorithm"], best["setting"])]

    show(0.7, "Test par permutation")
    null = _null_silhouettes(X_fit, prep, best["algorithm"], best["setting"], config, show)
    p_value = float((1 + np.sum(null >= best["silhouette"])) / (1 + len(null)))

    labels, assigner = _finalize(best["algorithm"], model, labels, Z)
    bundle = ClusterBundle(prep, assigner, config.roles)
    everything = np.empty(len(X), dtype=int)
    everything[rows] = labels
    others = np.setdiff1d(np.arange(len(X)), rows)
    for chunk in np.array_split(others, max(1, len(others) // 100_000)):
        if len(chunk):
            everything[chunk] = assigner.predict(prep.transform(X.iloc[chunk]).to_numpy())
    all_labels = pd.Series(everything, index=df.index, name="groupe")

    keep = sample_rows(len(Z), _SILHOUETTE_ROWS, config.seed)
    keep = keep[labels[keep] != NOISE]
    silhouettes = pd.DataFrame(
        {"groupe": labels[keep], "silhouette": silhouette_samples(Z[keep], labels[keep])}
    )
    result = ClusteringResult(
        config=config,
        candidates=candidates,
        algorithm=str(best["algorithm"]),
        k=int(best["k"]),
        labels=all_labels,
        silhouettes=silhouettes,
        null_silhouettes=null,
        p_value=p_value,
        profile=profile_clusters(X, everything, config.roles),
        bundle=bundle,
    )
    result.warnings = _warnings(result, len(X))
    show(1.0, "Terminé")
    return result


def _grid(algorithm: str, config: ClusteringConfig, n: int) -> list[int]:
    if algorithm == "hdbscan":
        # HDBSCAN déduit le nombre de groupes ; on fait varier la taille minimale d'un groupe.
        return sorted({max(5, round(n * share)) for share in (0.01, 0.02, 0.05, 0.1)})
    return list(range(config.k_min, min(config.k_max, n // 5) + 1))


def _fit(algorithm: str, setting: int, Z: np.ndarray, seed: int) -> tuple[Any, np.ndarray]:
    if algorithm == "kmeans":
        model = KMeans(setting, n_init=10, random_state=seed)
    elif algorithm == "gmm":
        # Au-delà de 20 dimensions, une covariance pleine a trop de paramètres à estimer.
        covariance = "full" if Z.shape[1] <= 20 else "diag"
        model = GaussianMixture(
            setting, covariance_type=covariance, n_init=2, reg_covar=1e-4, random_state=seed
        )
    elif algorithm == "agglomerative":
        model = AgglomerativeClustering(setting, linkage="ward")
    else:
        model = HDBSCAN(min_cluster_size=min(setting, len(Z) // 2), copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        labels = model.fit_predict(Z)
    return model, np.asarray(labels)


def _indices(Z: np.ndarray, labels: np.ndarray, seed: int) -> dict[str, float]:
    score = _silhouette(Z, labels, seed)
    keep = labels != NOISE
    Z, labels = Z[keep], labels[keep]
    return {
        "silhouette": score,
        "calinski_harabasz": float(calinski_harabasz_score(Z, labels)),
        "davies_bouldin": float(davies_bouldin_score(Z, labels)),
    }


def _silhouette(Z: np.ndarray, labels: np.ndarray, seed: int) -> float:
    """Silhouette moyenne, où une ligne classée comme bruit compte pour zéro.

    Sans cela, HDBSCAN gagnerait à tous les coups en écartant les lignes difficiles.
    """
    rows = sample_rows(len(Z), _SILHOUETTE_ROWS, seed)
    labels = labels[rows]
    keep = labels != NOISE
    if not 1 < len(np.unique(labels[keep])) < keep.sum():
        return -1.0
    return float(silhouette_score(Z[rows][keep], labels[keep]) * keep.mean())


def _stability(algorithm: str, setting: int, Z: np.ndarray, config: ClusteringConfig) -> float:
    """Accord moyen (indice de Rand ajusté) entre deux sous-échantillons, sur leurs lignes communes.

    1 : les mêmes groupes à chaque fois. 0 : pas mieux que le hasard.
    """
    rng = np.random.default_rng(config.seed)
    Z = Z[sample_rows(len(Z), _STABILITY_ROWS, config.seed)]
    size = int(0.8 * len(Z))
    if algorithm == "hdbscan":
        setting = max(5, round(setting * size / max(len(Z), 1)))
    scores = []
    for _ in range(config.n_stability):
        a = np.sort(rng.choice(len(Z), size, replace=False))
        b = np.sort(rng.choice(len(Z), size, replace=False))
        seeds = rng.integers(0, 2**31 - 1, 2)
        labels_a = _fit(algorithm, setting, Z[a], int(seeds[0]))[1]
        labels_b = _fit(algorithm, setting, Z[b], int(seeds[1]))[1]
        _, in_a, in_b = np.intersect1d(a, b, return_indices=True)
        scores.append(adjusted_rand_score(labels_a[in_a], labels_b[in_b]))
    return float(np.mean(scores))


def _null_silhouettes(
    X: pd.DataFrame,
    prep: Pipeline,
    algorithm: str,
    setting: int,
    config: ClusteringConfig,
    show: Callable[[float, str], None],
) -> np.ndarray:
    """Silhouettes obtenues après permutation indépendante de chaque colonne."""
    rng = np.random.default_rng(config.seed)
    out = []
    for i in range(config.n_permutations):
        show(0.7 + 0.25 * i / config.n_permutations, "Test par permutation")
        shuffled = pd.DataFrame(
            {c: X[c].array[rng.permutation(len(X))] for c in X.columns}, index=X.index
        )
        Z = prep.transform(shuffled).to_numpy()
        labels = _fit(algorithm, setting, Z, config.seed)[1]
        out.append(_silhouette(Z, labels, config.seed))
    return np.array(out)


def _finalize(
    algorithm: str, model: Any, labels: np.ndarray, Z: np.ndarray
) -> tuple[np.ndarray, Any]:
    """Numérote les groupes du plus grand au plus petit, et fournit de quoi classer d'autres lignes.

    Le classement se fait au plus proche voisin, la seule règle valable pour les quatre
    algorithmes : hiérarchique et HDBSCAN n'en ont pas.
    """
    sizes = pd.Series(labels[labels != NOISE]).value_counts()
    mapping = {old: new for new, old in enumerate(sizes.index, start=1)} | {NOISE: NOISE}
    labels = np.array([mapping[label] for label in labels])
    return labels, KNeighborsClassifier(1).fit(Z, labels)


def profile_clusters(X: pd.DataFrame, labels: np.ndarray, roles: ColumnRoles) -> pd.DataFrame:
    """Ce qui distingue chaque groupe de l'ensemble.

    Pour une variable numérique, l'écart est en écarts-types ; pour une modalité, en points de
    pourcentage divisés par 100. Aucun test ici : les groupes ont été construits pour différer
    sur ces variables, une p-value serait toujours minuscule et ne prouverait rien.
    """
    rows = []
    for cluster in sorted(set(labels) - {NOISE}):
        inside = labels == cluster
        for column in roles.numeric:
            values = X[column]
            spread = values.std()
            mean = values[inside].mean()
            rows.append(
                {
                    "groupe": cluster,
                    "variable": column,
                    "modalité": "",
                    "groupe_valeur": mean,
                    "ensemble_valeur": values.mean(),
                    "écart": (mean - values.mean()) / spread if spread > 0 else 0.0,
                }
            )
        for column in [*roles.nominal, *roles.ordinal]:
            overall = X[column].value_counts(normalize=True).head(10)
            within = X.loc[inside, column].value_counts(normalize=True)
            for level, share in overall.items():
                rows.append(
                    {
                        "groupe": cluster,
                        "variable": column,
                        "modalité": level,
                        "groupe_valeur": within.get(level, 0.0),
                        "ensemble_valeur": share,
                        "écart": within.get(level, 0.0) - share,
                    }
                )
    return pd.DataFrame(
        rows,
        columns=["groupe", "variable", "modalité", "groupe_valeur", "ensemble_valeur", "écart"],
    )


def _warnings(r: ClusteringResult, n: int) -> list[str]:
    out = []
    best = r.chosen
    if r.p_value > 0.05:
        out.append(
            f"Rien ne prouve que ces groupes existent : une silhouette de {best['silhouette']:.2f} "
            f"s'obtient aussi sur des données mélangées (p = {r.p_value:.2f})."
        )
    if best["silhouette"] < 0.25:
        out.append(
            f"Silhouette de {best['silhouette']:.2f} : les groupes se chevauchent largement. "
            "C'est un découpage commode, pas une structure naturelle."
        )
    if best["stability"] < 0.7:
        out.append(
            f"Stabilité de {best['stability']:.2f} : d'autres lignes donneraient d'autres groupes."
        )
    if best["smallest"] < 0.02 * min(n, r.config.max_rows):
        out.append(f"Un groupe ne contient que {best['smallest']} lignes : plutôt des anomalies ?")
    if best["noise"] > 0.3:
        out.append(f"{best['noise']:.0%} des lignes ne sont rattachées à aucun groupe.")
    if n > r.config.max_rows:
        out.append(
            f"Groupes cherchés sur {r.config.max_rows} lignes tirées au hasard, puis étendus aux "
            f"{n} lignes par plus proche voisin."
        )
    return out
