"""Graphiques Plotly, partagés par l'application et les rapports.

Règles : une couleur par rôle, jamais plus de trois séries de couleur dans un nuage de points,
pas de double axe, et toujours l'incertitude quand elle existe.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

SERIES = ["#257de0", "#f47230", "#00b894"]
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQUENTIAL = [[0, "#ffffff"], [0.15, "#cce3fd"], [0.5, "#519ced"], [1, "#0e3d7e"]]
DIVERGING = [[0, "#1757ac"], [0.25, "#6aabf1"], [0.5, "#efefef"], [0.75, "#ec8a8b"], [1, "#b02a2b"]]


def _figure(title: str, x: str = "", y: str = "", height: int = 380) -> go.Figure:
    axis = {
        "gridcolor": GRID,
        "linecolor": NEUTRAL,
        "zeroline": False,
        "automargin": True,
        "tickfont": {"color": MUTED},
    }
    return go.Figure(
        layout={
            "title": {"text": title, "font": {"size": 15, "color": INK}, "x": 0, "xanchor": "left"},
            "font": {"family": "system-ui, -apple-system, Segoe UI, sans-serif", "color": INK},
            "paper_bgcolor": "#ffffff",
            "plot_bgcolor": "#ffffff",
            "height": height,
            "margin": {"l": 10, "r": 20, "t": 70, "b": 40},
            "xaxis": {**axis, "title": {"text": x, "font": {"color": MUTED}}},
            "yaxis": {**axis, "title": {"text": y, "font": {"color": MUTED}}},
            "legend": {"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0},
            "bargap": 0.35,
        }
    )


def _short(text: object, width: int = 32) -> str:
    text = str(text)
    return text if len(text) <= width else text[: width - 1] + "…"


# --- Exploration --------------------------------------------------------------------------


def distribution(values: pd.Series, by: pd.Series | None = None) -> go.Figure:
    """Histogramme d'une variable numérique, ou fréquences d'une catégorielle."""
    name = str(values.name)
    if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values):
        fig = _figure(f"Distribution de {name}", name, "Lignes" if by is None else "Densité")
        if by is None:
            fig.add_histogram(x=values, nbinsx=40, marker_color=SERIES[0])
            return fig.update_layout(bargap=0.05)
        levels = by.astype(str).value_counts().index[:3]
        for color, level in zip(SERIES, levels, strict=False):
            fig.add_histogram(
                x=values[by.astype(str) == level],
                name=_short(level),
                histnorm="probability density",
                nbinsx=40,
                marker_color=color,
                opacity=0.55,
            )
        return fig.update_layout(barmode="overlay", bargap=0.05)
    counts = values.astype(str).value_counts()
    top = counts.head(20)[::-1]
    title = f"Modalités de {name}" + (f" (20 sur {len(counts)})" if len(counts) > 20 else "")
    fig = _figure(title, "Lignes", height=max(280, 60 + 26 * len(top)))
    fig.add_bar(
        x=top.to_numpy(), y=[_short(v) for v in top.index], orientation="h", marker_color=SERIES[0]
    )
    return fig.update_yaxes(type="category")


def relation(x: pd.Series, y: pd.Series, max_points: int = 3000) -> go.Figure:
    """Relation entre une variable et une cible numérique."""
    frame = pd.DataFrame({"x": x, "y": y}).dropna()
    frame = frame.sample(min(len(frame), max_points), random_state=0)
    fig = _figure(f"{y.name} selon {x.name}", str(x.name), str(y.name))
    if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
        fig.add_scattergl(
            x=frame["x"], y=frame["y"], mode="markers",
            marker={"color": SERIES[0], "size": 6, "opacity": 0.45},
        )  # fmt: skip
    else:
        for level in frame["x"].astype(str).value_counts().index[:15]:
            fig.add_box(
                y=frame.loc[frame["x"].astype(str) == level, "y"], name=_short(level),
                marker_color=SERIES[0], showlegend=False,
            )  # fmt: skip
    return fig


def heatmap(matrix: pd.DataFrame, title: str, diverging: bool = True) -> go.Figure:
    """Matrice entre -1 et 1 (divergente) ou entre 0 et 1."""
    size = len(matrix.columns)
    fig = _figure(title, height=max(360, 140 + 26 * len(matrix)))
    fig.add_heatmap(
        z=matrix.to_numpy(),
        x=[_short(c) for c in matrix.columns],
        y=[_short(c) for c in matrix.index],
        colorscale=DIVERGING if diverging else SEQUENTIAL,
        zmin=-1 if diverging else 0,
        zmax=1,
        xgap=2,
        ygap=2,
        texttemplate="%{z:.2f}" if size <= 12 else None,
        hovertemplate="%{y} / %{x} : %{z:.2f}<extra></extra>",
        colorbar={"thickness": 12, "outlinewidth": 0},
    )
    return fig.update_yaxes(autorange="reversed", showgrid=False).update_xaxes(showgrid=False)


def bars(
    labels: list[str], values: np.ndarray, title: str, x: str = "", errors: np.ndarray | None = None
) -> go.Figure:
    """Barres horizontales, la première en haut."""
    fig = _figure(title, x, height=max(260, 110 + 28 * len(labels)))
    fig.add_bar(
        x=values,
        y=[_short(v) for v in labels],
        orientation="h",
        marker={"color": SERIES[0], "cornerradius": 4},
        error_x=None if errors is None else {"array": errors, "color": MUTED, "thickness": 1.5},
        hovertemplate="%{y} : %{x:.4g}<extra></extra>",
    )
    return fig.update_yaxes(autorange="reversed", type="category", showgrid=False)


# --- Supervisé ----------------------------------------------------------------------------


def model_comparison(table: pd.DataFrame, metric: str, selected: str) -> go.Figure:
    """Score moyen de validation croisée et son intervalle à 95 %."""
    fig = _figure(
        f"{metric} en validation croisée, intervalle à 95 %",
        metric,
        height=150 + 56 * len(table),
    )
    colors = [SERIES[0] if n == selected else "#8a8a8a" for n in table["name"]]
    fig.add_scatter(
        x=table["mean"],
        y=[f"{r.label} ✓" if r.name_ == selected else r.label
           for r in table.rename(columns={"name": "name_"}).itertuples()],
        mode="markers+text",
        text=[f"{v:.3g}" for v in table["mean"]],
        textposition="top center",
        marker={"color": colors, "size": 11},
        error_x={
            "type": "data",
            "symmetric": False,
            "array": table["ci_high"] - table["mean"],
            "arrayminus": table["mean"] - table["ci_low"],
            "color": MUTED,
            "thickness": 1.5,
            "width": 0,
        },
        hovertemplate="%{y} : %{x:.4g}<extra></extra>",
    )  # fmt: skip
    return fig.update_yaxes(range=[len(table) - 0.5, -0.7])


def predicted_vs_actual(y: np.ndarray, pred: np.ndarray, title: str) -> go.Figure:
    rows = _thin(len(y))
    low, high = float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))
    fig = _figure(title, "Valeur prédite", "Valeur réelle")
    fig.add_scattergl(
        x=pred[rows], y=y[rows], mode="markers", name="Lignes",
        marker={"color": SERIES[0], "size": 6, "opacity": 0.5},
    )  # fmt: skip
    fig.add_scatter(
        x=[low, high], y=[low, high], mode="lines", name="Prédiction parfaite",
        line={"color": MUTED, "dash": "dash", "width": 1.5},
    )  # fmt: skip
    return fig


def residuals(y: np.ndarray, pred: np.ndarray, title: str) -> go.Figure:
    rows = _thin(len(y))
    fig = _figure(title, "Valeur prédite", "Résidu (réel - prédit)")
    fig.add_scattergl(
        x=pred[rows], y=(y - pred)[rows], mode="markers",
        marker={"color": SERIES[0], "size": 6, "opacity": 0.5},
    )  # fmt: skip
    return fig.add_hline(y=0, line={"color": MUTED, "dash": "dash", "width": 1.5})


def _thin(n: int, size: int = 5000) -> np.ndarray:
    return np.arange(n) if n <= size else np.random.default_rng(0).choice(n, size, replace=False)


def confusion(y: np.ndarray, pred: np.ndarray, classes: list[str], title: str) -> go.Figure:
    """Matrice de confusion : effectifs, et couleur selon la part de la classe réelle."""
    counts = confusion_matrix(y, pred, labels=range(len(classes)))
    share = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    names = [_short(c, 20) for c in classes]
    fig = _figure(title, "Classe prédite", "Classe réelle", height=max(340, 160 + 44 * len(names)))
    fig.add_heatmap(
        z=share, x=names, y=names, colorscale=SEQUENTIAL, zmin=0, zmax=1, xgap=2, ygap=2,
        text=counts,
        texttemplate="%{text}<br>%{z:.0%}" if len(names) <= 10 else None,
        hovertemplate="Réel %{y}, prédit %{x} : %{text} (%{z:.0%})<extra></extra>",
        showscale=False,
    )  # fmt: skip
    return fig.update_yaxes(autorange="reversed", type="category").update_xaxes(type="category")


def roc_pr(y: np.ndarray, proba: np.ndarray) -> tuple[go.Figure, go.Figure]:
    """Courbes ROC et précision-rappel de la classe positive."""
    fpr, tpr, _ = roc_curve(y, proba)
    roc = _figure("Courbe ROC", "Taux de faux positifs", "Taux de vrais positifs")
    roc.add_scatter(
        x=fpr, y=tpr, mode="lines", name="Modèle", line={"color": SERIES[0], "width": 2}
    )
    roc.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Hasard",
        line={"color": MUTED, "dash": "dash", "width": 1.5},
    )  # fmt: skip
    precision, recall, _ = precision_recall_curve(y, proba)
    pr = _figure("Courbe précision-rappel", "Rappel", "Précision")
    pr.add_scatter(
        x=recall, y=precision, mode="lines", name="Modèle", line={"color": SERIES[0], "width": 2}
    )
    rate = float(np.mean(y))
    pr.add_scatter(
        x=[0, 1], y=[rate, rate], mode="lines", name=f"Hasard ({rate:.1%})",
        line={"color": MUTED, "dash": "dash", "width": 1.5},
    )  # fmt: skip
    pr.update_yaxes(range=[0, 1.03])
    return roc, pr


def calibration(table: pd.DataFrame) -> go.Figure:
    fig = _figure("Calibration des probabilités", "Probabilité annoncée", "Fréquence observée")
    fig.add_scatter(
        x=table["predicted"], y=table["observed"], mode="lines+markers", name="Modèle",
        line={"color": SERIES[0], "width": 2}, marker={"size": 8}, customdata=table["n"],
        error_y={
            "type": "data", "symmetric": False, "color": MUTED, "thickness": 1.2, "width": 0,
            "array": table["ci_high"] - table["observed"],
            "arrayminus": table["observed"] - table["ci_low"],
        },
        hovertemplate="Annoncé %{x:.2f}, observé %{y:.2f} (%{customdata} lignes)<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(
        x=[0, 1], y=[0, 1], mode="lines", name="Calibration parfaite",
        line={"color": MUTED, "dash": "dash", "width": 1.5},
    )  # fmt: skip
    return fig


def thresholds(table: pd.DataFrame) -> go.Figure:
    fig = _figure("Effet du seuil de décision (prédictions hors pli)", "Seuil", "Score")
    names = {"precision": "Précision", "recall": "Rappel", "f1": "F1"}
    for color, (column, name) in zip(SERIES, names.items(), strict=True):
        fig.add_scatter(
            x=table["threshold"], y=table[column], mode="lines", name=name,
            line={"color": color, "width": 2},
        )  # fmt: skip
    return fig.update_layout(hovermode="x unified").update_yaxes(range=[0, 1.03])


def learning_curve(table: pd.DataFrame, metric: str) -> go.Figure:
    fig = _figure("Courbe d'apprentissage", "Lignes d'entraînement", metric)
    for color, column, name in (
        (SERIES[0], "valid", "Validation"),
        (SERIES[1], "train", "Entraînement"),
    ):
        fig.add_scatter(
            x=table["n"], y=table[column], mode="lines+markers", name=name,
            line={"color": color, "width": 2}, marker={"size": 8},
            error_y={"array": table["valid_std"], "color": NEUTRAL, "width": 0}
            if column == "valid" else None,
        )  # fmt: skip
    return fig.update_layout(hovermode="x unified")


def tuning_history(history: pd.DataFrame, metric: str, greater_is_better: bool) -> go.Figure:
    done = history[~history["interrompu"]].dropna(subset=["score"])
    best = done["score"].cummax() if greater_is_better else done["score"].cummin()
    fig = _figure("Historique d'optimisation", "Essai", metric)
    fig.add_scatter(
        x=done["essai"], y=done["score"], mode="markers", name="Essai",
        marker={"color": NEUTRAL, "size": 8},
    )  # fmt: skip
    fig.add_scatter(
        x=done["essai"], y=best, mode="lines", name="Meilleur jusque-là",
        line={"color": SERIES[0], "width": 2, "shape": "hv"},
    )  # fmt: skip
    return fig


def shap_dependence(x: pd.Series, contributions: pd.Series, unit: str) -> go.Figure:
    fig = _figure(f"Effet de {x.name} sur la prédiction", str(x.name), f"Contribution ({unit})")
    fig.add_scatter(
        x=x if pd.api.types.is_numeric_dtype(x) else x.astype(str),
        y=contributions, mode="markers", marker={"color": SERIES[0], "size": 7, "opacity": 0.6},
    )  # fmt: skip
    return fig.add_hline(y=0, line={"color": MUTED, "dash": "dash", "width": 1.5})


def shap_waterfall(contributions: pd.Series, data: pd.Series, base: float, unit: str) -> go.Figure:
    """Décomposition d'une prédiction, de la moyenne du modèle à sa sortie."""
    order = contributions.abs().sort_values(ascending=False).index
    top, rest = order[:10], order[10:]
    labels = [f"{c} = {_short(_value(data[c]), 18)}" for c in top]
    values = contributions[top].tolist()
    if len(rest):
        labels.append(f"{len(rest)} autres variables")
        values.append(float(contributions[rest].sum()))
    fig = _figure("Décomposition d'une prédiction", unit, height=150 + 30 * len(values))
    fig.add_waterfall(
        orientation="h",
        y=["Moyenne du modèle", *labels, "Prédiction"],
        x=[base, *values, 0],
        measure=["absolute", *["relative"] * len(values), "total"],
        increasing={"marker": {"color": "#dc3c3d"}},
        decreasing={"marker": {"color": SERIES[0]}},
        totals={"marker": {"color": NEUTRAL}},
        connector={"line": {"color": GRID, "width": 1}},
        hovertemplate="%{y} : %{delta:+.4g}<extra></extra>",
    )
    return fig.update_yaxes(autorange="reversed")


def _value(value: object) -> str:
    return f"{value:.4g}" if isinstance(value, float) else str(value)


# --- Non supervisé ------------------------------------------------------------------------


def scatter_highlight(
    points: pd.DataFrame,
    mask: np.ndarray | None,
    title: str,
    name: str = "",
    axes: tuple[str, str] = ("", ""),
) -> go.Figure:
    """Nuage gris, avec un seul sous-ensemble en couleur.

    Au-delà de trois couleurs, un nuage devient illisible, surtout pour un daltonien : on met
    donc un groupe en évidence à la fois.
    """
    x, y = points.iloc[:, 0], points.iloc[:, 1]
    fig = _figure(title, *axes, height=460)
    if mask is None:
        fig.add_scattergl(
            x=x, y=y, mode="markers", marker={"color": SERIES[0], "size": 6, "opacity": 0.5}
        )
        return fig
    for selected, color, label in ((~mask, NEUTRAL, "Autres lignes"), (mask, SERIES[0], name)):
        fig.add_scattergl(
            x=x[selected], y=y[selected], mode="markers", name=label,
            marker={"color": color, "size": 6 if color == NEUTRAL else 8, "opacity": 0.6},
        )  # fmt: skip
    return fig


def cluster_selection(candidates: pd.DataFrame, column: str, title: str) -> go.Figure:
    """Un indice selon le nombre de groupes, une courbe par algorithme."""
    fig = _figure(title, "Nombre de groupes", title)
    colors = dict(zip(("kmeans", "gmm", "agglomerative"), SERIES, strict=True)) | {"hdbscan": MUTED}
    for algorithm, group in candidates.sort_values("k").groupby("algorithm", sort=False):
        fig.add_scatter(
            x=group["k"], y=group[column], name=group["label"].iloc[0],
            mode="markers" if algorithm == "hdbscan" else "lines+markers",
            line={"color": colors[str(algorithm)], "width": 2}, marker={"size": 8},
        )  # fmt: skip
    return fig.update_xaxes(dtick=1)


def silhouette_by_cluster(table: pd.DataFrame) -> go.Figure:
    fig = _figure("Silhouette des lignes, par groupe", "Groupe", "Silhouette")
    for cluster, group in table.groupby("groupe"):
        fig.add_box(
            y=group["silhouette"], name=str(cluster), marker_color=SERIES[0], showlegend=False
        )
    return fig.add_hline(y=0, line={"color": MUTED, "dash": "dash", "width": 1.5})


def permutation_test(null: np.ndarray, observed: float) -> go.Figure:
    fig = _figure("Silhouette observée contre données mélangées", "Silhouette", "Permutations")
    fig.add_histogram(x=null, marker_color=NEUTRAL, nbinsx=20)
    fig.add_vline(
        x=observed, line={"color": SERIES[0], "width": 2},
        annotation={"text": f"Observée : {observed:.2f}", "font": {"color": INK}},
    )  # fmt: skip
    return fig


def cluster_profile(profile: pd.DataFrame, max_rows: int = 25) -> go.Figure:
    """Écart de chaque groupe à l'ensemble, pour les variables qui distinguent le plus."""
    labels = profile["variable"] + profile["modalité"].map(lambda m: f" = {m}" if m else "")
    matrix = pd.pivot_table(
        profile.assign(label=labels), index="label", columns="groupe", values="écart"
    )
    order = matrix.abs().max(axis=1).sort_values(ascending=False).index[:max_rows]
    matrix = matrix.loc[order]
    limit = max(1.0, float(np.nanmax(np.abs(matrix.to_numpy()))))
    fig = _figure(
        "Ce qui distingue chaque groupe", "Groupe", height=max(320, 140 + 28 * len(matrix))
    )
    fig.add_heatmap(
        z=matrix.to_numpy(), x=[str(c) for c in matrix.columns],
        y=[_short(v) for v in matrix.index], colorscale=DIVERGING, zmin=-limit, zmax=limit,
        xgap=2, ygap=2, texttemplate="%{z:+.2f}",
        hovertemplate="Groupe %{x}, %{y} : %{z:+.2f}<extra></extra>",
        colorbar={"thickness": 12, "outlinewidth": 0},
    )  # fmt: skip
    return fig.update_yaxes(autorange="reversed").update_xaxes(type="category")


def scree(variance: pd.DataFrame) -> go.Figure:
    top = variance.head(20)
    fig = _figure("Valeurs propres et seuil de l'analyse parallèle", "", "Valeur propre")
    fig.add_bar(
        x=top["composante"], y=top["valeur_propre"], name="Données", customdata=top["part_cumulee"],
        marker={"color": SERIES[0], "cornerradius": 4},
        hovertemplate="%{x} : %{y:.2f} (cumul %{customdata:.0%})<extra></extra>",
    )  # fmt: skip
    fig.add_scatter(
        x=top["composante"], y=top["seuil_aleatoire"], mode="lines+markers", name="Hasard (95 %)",
        line={"color": SERIES[1], "width": 2}, marker={"size": 8},
    )  # fmt: skip
    return fig


def correlation_circle(correlations: pd.DataFrame, x: str, y: str) -> go.Figure:
    fig = _figure("Cercle des corrélations", x, y, height=520)
    angle = np.linspace(0, 2 * np.pi, 200)
    fig.add_scatter(
        x=np.cos(angle), y=np.sin(angle), mode="lines", line={"color": NEUTRAL, "width": 1},
        hoverinfo="skip", showlegend=False,
    )  # fmt: skip
    quality = correlations[x] ** 2 + correlations[y] ** 2
    # Au-delà de douze étiquettes, elles se recouvrent : le survol donne les autres.
    for i, name in enumerate(quality.sort_values(ascending=False).index[:25]):
        fig.add_scatter(
            x=[0, correlations.loc[name, x]], y=[0, correlations.loc[name, y]],
            mode="lines+markers+text", text=["", _short(name, 18) if i < 12 else ""], textposition="top center",
            line={"color": SERIES[0], "width": 1.5}, marker={"size": [0, 8]}, showlegend=False,
            hovertemplate=f"{name}<extra></extra>",
        )  # fmt: skip
    fig.update_xaxes(range=[-1.15, 1.15])
    return fig.update_yaxes(range=[-1.15, 1.15], scaleanchor="x")
