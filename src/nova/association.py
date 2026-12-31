"""Mesures d'association entre variables."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """V de Cramér corrigé du biais (Bergsma, 2013), sur les lignes sans valeur manquante."""
    table = pd.crosstab(x, y).to_numpy()
    n = table.sum()
    if min(table.shape, default=0) < 2 or n < 2:
        return 0.0
    phi2 = chi2_contingency(table, correction=False).statistic / n
    r, k = table.shape
    phi2_corrected = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    denominator = min(k - (k - 1) ** 2 / (n - 1), r - (r - 1) ** 2 / (n - 1)) - 1
    return float(np.sqrt(phi2_corrected / denominator)) if denominator > 0 else 0.0


def cramers_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Matrice symétrique des V de Cramér."""
    matrix = np.eye(df.shape[1])
    for i in range(df.shape[1]):
        for j in range(i + 1, df.shape[1]):
            matrix[i, j] = matrix[j, i] = cramers_v(df.iloc[:, i], df.iloc[:, j])
    return pd.DataFrame(matrix, index=df.columns, columns=df.columns)


def association_matrix(df: pd.DataFrame, numeric: list[str], nominal: list[str]) -> pd.DataFrame:
    """|rho| de Spearman entre numériques, V de Cramér entre catégorielles, 0 entre les deux."""
    columns = [*numeric, *nominal]
    matrix = pd.DataFrame(0.0, index=columns, columns=columns)
    if numeric:
        matrix.loc[numeric, numeric] = df[numeric].corr("spearman").abs().fillna(0.0).to_numpy()
    if nominal:
        matrix.loc[nominal, nominal] = cramers_matrix(df[nominal]).to_numpy()
    values = matrix.to_numpy(copy=True)
    np.fill_diagonal(values, 1.0)
    return pd.DataFrame(values, index=columns, columns=columns)


def mutual_information(
    df: pd.DataFrame,
    y: np.ndarray,
    numeric: list[str],
    nominal: list[str],
    classification: bool,
    max_rows: int = 5000,
    seed: int = 0,
) -> pd.Series:
    """Information mutuelle de chaque variable avec la cible, estimée sur `max_rows` lignes."""
    columns = [*numeric, *nominal]
    y = np.asarray(y)
    if len(df) > max_rows:
        rows = np.random.default_rng(seed).choice(len(df), max_rows, replace=False)
        df, y = df.iloc[rows], y[rows]
    encoded = pd.DataFrame(index=df.index)
    for column in numeric:
        encoded[column] = df[column].fillna(df[column].median()).fillna(0.0)
    for column in nominal:
        encoded[column] = df[column].astype("category").cat.codes
    discrete = np.array([c in set(nominal) for c in columns])
    function = mutual_info_classif if classification else mutual_info_regression
    scores = function(encoded[columns], y, discrete_features=discrete, random_state=seed)
    return pd.Series(scores, index=columns)
