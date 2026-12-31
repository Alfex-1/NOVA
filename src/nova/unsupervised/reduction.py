"""Réduction de dimension : ACP pour comprendre, t-SNE pour regarder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from nova.errors import NovaError
from nova.unsupervised.common import prepare, sample_rows
from nova.unsupervised.config import UnsupervisedConfig


@dataclass
class PCAResult:
    """Résultat d'une ACP normée des variables numériques."""

    variance: pd.DataFrame  # composante, valeur propre, seuil aléatoire, part, part cumulée
    correlations: pd.DataFrame  # corrélation variable x composante
    scores: pd.DataFrame
    n_significant: int


def run_pca(df: pd.DataFrame, config: UnsupervisedConfig, n_simulations: int = 50) -> PCAResult:
    """ACP des variables numériques, avec choix du nombre d'axes par analyse parallèle.

    Une composante est retenue si sa valeur propre dépasse le 95e centile de celles obtenues sur
    des données aux colonnes mélangées (Horn, 1965). « Garder 95 % de la variance » ou « valeur
    propre > 1 » retiennent, eux, des axes de pur bruit.
    """
    numeric = config.roles.numeric
    if len(numeric) < 2:
        raise NovaError("L'ACP demande au moins deux variables numériques")
    settings = config.preprocess.model_copy(
        update={"scaling": "standard", "missing_indicator": False, "pca_variance": None}
    )
    roles = config.roles.model_copy(
        update={"nominal": [], "ordinal": {}, "date": [], "numeric": numeric}
    )
    X, prep = prepare(df, UnsupervisedConfig(roles=roles, preprocess=settings, seed=config.seed))
    Z = prep.transform(X).to_numpy()
    usable = Z.std(axis=0) > 1e-9
    names = [c for c, ok in zip(numeric, usable, strict=True) if ok]
    if len(names) < 2:
        raise NovaError("Moins de deux variables numériques varient")
    Z = Z[:, usable]

    pca = PCA(svd_solver="full").fit(Z)
    eigenvalues = pca.explained_variance_
    rng = np.random.default_rng(config.seed)
    sample = Z[sample_rows(len(Z), 5000, config.seed)]
    simulated = [
        np.linalg.eigvalsh(np.cov(rng.permuted(sample, axis=0), rowvar=False))[::-1]
        for _ in range(n_simulations)
    ]
    threshold = np.percentile(simulated, 95, axis=0)[: len(eigenvalues)]
    above = eigenvalues > threshold
    n_significant = int(len(above) if above.all() else np.argmin(above))

    axes = [f"CP{i + 1}" for i in range(len(eigenvalues))]
    scores = pca.transform(Z)
    correlations = pca.components_.T * np.sqrt(eigenvalues) / Z.std(axis=0, ddof=1)[:, None]
    return PCAResult(
        variance=pd.DataFrame(
            {
                "composante": axes,
                "valeur_propre": eigenvalues,
                "seuil_aleatoire": threshold,
                "part": pca.explained_variance_ratio_,
                "part_cumulee": np.cumsum(pca.explained_variance_ratio_),
            }
        ),
        correlations=pd.DataFrame(correlations, index=names, columns=axes),
        scores=pd.DataFrame(scores, index=df.index, columns=axes),
        n_significant=n_significant,
    )


def run_tsne(
    df: pd.DataFrame, config: UnsupervisedConfig, perplexity: float = 30, max_rows: int = 3000
) -> pd.DataFrame:
    """Projection t-SNE en deux dimensions de toutes les variables.

    Une image, rien de plus : ni les distances entre amas, ni leur taille, ni leur densité n'ont
    de sens, et t-SNE dessine des amas même dans du bruit.
    """
    X, prep = prepare(df, config)
    rows = sample_rows(len(X), max_rows, config.seed)
    Z = prep.transform(X.iloc[rows])
    perplexity = min(perplexity, (len(rows) - 1) / 3)
    points = TSNE(perplexity=perplexity, init="pca", random_state=config.seed).fit_transform(
        Z.to_numpy()
    )
    return pd.DataFrame(points, index=df.index[rows], columns=["x", "y"])
