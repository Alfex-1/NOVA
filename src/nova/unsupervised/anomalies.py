"""Détection d'anomalies par deux méthodes complémentaires."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

from nova.config import ColumnRoles
from nova.unsupervised.common import prepare, sample_rows
from nova.unsupervised.config import AnomalyConfig


@dataclass
class AnomalyResult:
    """Scores d'anomalie. `table` a une ligne par ligne du fichier, dans le même ordre."""

    table: pd.DataFrame  # score (0 à 1), rangs par méthode, anomalie, raison
    agreement: float  # corrélation de rang entre les deux méthodes
    both: int  # lignes signalées par les deux méthodes à la fois

    @property
    def flagged(self) -> pd.DataFrame:
        return self.table[self.table["anomalie"]].sort_values("score", ascending=False)


def run_anomalies(df: pd.DataFrame, config: AnomalyConfig) -> AnomalyResult:
    """Classe les lignes de la plus normale à la plus étrange.

    Isolation Forest repère les valeurs extrêmes, Local Outlier Factor les points isolés au
    regard de leur voisinage. Le score est la moyenne de leurs rangs, donc sans unité ni seuil
    naturel : la part de lignes signalées est décidée par l'utilisateur. Rien n'est supprimé.
    """
    X, prep = prepare(df, config)
    rows = sample_rows(len(X), config.max_rows, config.seed)
    Z = prep.transform(X).to_numpy()

    forest = IsolationForest(n_estimators=300, random_state=config.seed, n_jobs=-1).fit(Z[rows])
    isolation = -forest.score_samples(Z)
    neighbors = min(20, len(rows) - 1)
    if len(rows) == len(X):
        lof = LocalOutlierFactor(n_neighbors=neighbors, n_jobs=-1).fit(Z)
        local = -lof.negative_outlier_factor_
    else:
        lof = LocalOutlierFactor(n_neighbors=neighbors, novelty=True, n_jobs=-1).fit(Z[rows])
        local = -lof.score_samples(Z)

    n = len(X)
    rank_isolation, rank_local = rankdata(isolation) / n, rankdata(local) / n
    score = (rank_isolation + rank_local) / 2
    n_flagged = max(1, round(n * config.contamination))
    flagged = np.zeros(n, dtype=bool)
    flagged[np.argsort(-score, kind="stable")[:n_flagged]] = True
    top_isolation, top_local = (
        np.argsort(-r, kind="stable")[:n_flagged] for r in (rank_isolation, rank_local)
    )

    reasons = np.full(n, "", dtype=object)
    reasons[flagged] = _reasons(X, X.loc[flagged], config.roles)
    table = pd.DataFrame(
        {
            "score": score,
            "isolation_forest": rank_isolation,
            "lof": rank_local,
            "anomalie": flagged,
            "raison": reasons,
        },
        index=df.index,
    )
    agreement = float(spearmanr(isolation, local).statistic)
    return AnomalyResult(table, agreement, len(np.intersect1d(top_isolation, top_local)))


def _reasons(X: pd.DataFrame, flagged: pd.DataFrame, roles: ColumnRoles) -> list[str]:
    """Les variables les plus inhabituelles de chaque ligne signalée, prises une par une."""
    surprise, texts = pd.DataFrame(index=flagged.index), pd.DataFrame(index=flagged.index)
    for column in roles.numeric:
        median = X[column].median()
        # 1,4826 x écart absolu médian estime l'écart-type sans être faussé par les anomalies.
        spread = 1.4826 * (X[column] - median).abs().median() or X[column].std()
        if not spread > 0:
            continue
        z = (flagged[column] - median) / spread
        surprise[column] = z.abs().fillna(0)
        texts[column] = [f"{column} = {v:.4g} (médiane {median:.4g})" for v in flagged[column]]
    for column in [*roles.nominal, *roles.ordinal]:
        share = flagged[column].map(X[column].value_counts(normalize=True)).astype(float)
        surprise[column] = -np.log10(share.fillna(1.0)) * 2
        texts[column] = [
            f"{column} = {v} ({s:.1%} des lignes)"
            for v, s in zip(flagged[column], share, strict=True)
        ]
    out = []
    for i in range(len(flagged)):
        row = surprise.iloc[i].sort_values(ascending=False)
        notable = [c for c in row.index[:3] if row[c] > 2.5]
        out.append(
            " ; ".join(str(texts[c].iloc[i]) for c in notable)
            or "combinaison inhabituelle de valeurs chacune ordinaire"
        )
    return out
