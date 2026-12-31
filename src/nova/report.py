"""Rapports HTML autonomes : un seul fichier, lisible hors ligne."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from jinja2 import Environment
from markupsafe import Markup
from plotly.offline import get_plotlyjs

from nova import __version__, plots
from nova.config import Config
from nova.supervised.diagnostics import calibration_table, drift_table
from nova.supervised.experiment import ExperimentResult
from nova.supervised.explain import permutation_table
from nova.unsupervised.anomalies import AnomalyResult
from nova.unsupervised.clustering import ClusteringResult
from nova.unsupervised.config import AnomalyConfig

_TEMPLATE = Environment(autoescape=True, trim_blocks=True, lstrip_blocks=True).from_string(
    """<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<style>
:root { color-scheme: light; }
body { font: 16px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; color: #191919;
       background: #fff; max-width: 920px; margin: 0 auto; padding: 40px 16px 80px; }
h1 { font-size: 28px; margin: 0 0 4px; color: #062d57; }
h2 { font-size: 20px; margin: 44px 0 8px; color: #062d57; }
.meta { color: #666; }
.table { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 14px; margin: 12px 0; }
th, td { text-align: left; padding: 6px 12px 6px 0; border-bottom: 1px solid #e7e7e7; }
td { font-variant-numeric: tabular-nums; }
li { margin: 4px 0; }
pre { background: #f6f7f9; padding: 16px; overflow-x: auto; font-size: 13px; }
@media print { details { display: none; } }
</style>
<script>{{ plotlyjs }}</script>
</head>
<body>
<h1>{{ title }}</h1>
<p class="meta">Rapport NOVA {{ version }}, {{ date }}</p>
{% for section in sections %}
<h2>{{ section.title }}</h2>
{% for text in section.texts %}<p>{{ text }}</p>{% endfor %}
{% if section.bullets %}<ul>{% for b in section.bullets %}<li>{{ b }}</li>{% endfor %}</ul>{% endif %}
{% for table in section.html_tables %}<div class="table">{{ table }}</div>{% endfor %}
{% for figure in section.html_figures %}{{ figure }}{% endfor %}
{% endfor %}
<h2>Configuration</h2>
<details><summary>De quoi rejouer cette analyse</summary><pre>{{ config }}</pre></details>
</body>
</html>
"""
)


@dataclass
class Section:
    """Une partie d'un rapport."""

    title: str
    texts: list[str] = field(default_factory=list)
    bullets: list[str] = field(default_factory=list)
    tables: list[pd.DataFrame] = field(default_factory=list)
    figures: list[go.Figure] = field(default_factory=list)

    @property
    def html_tables(self) -> list[Markup]:
        # `to_html` échappe lui-même les cellules.
        return [Markup(t.to_html(index=False, border=0, na_rep="")) for t in self.tables]

    @property
    def html_figures(self) -> list[Markup]:
        return [
            Markup(
                f.to_html(full_html=False, include_plotlyjs=False, config={"displaylogo": False})
            )
            for f in self.figures
        ]


def render(title: str, sections: list[Section], config: Config) -> str:
    return _TEMPLATE.render(
        title=title,
        sections=sections,
        config=config.model_dump_json(indent=2),
        version=__version__,
        date=datetime.now().strftime("%d/%m/%Y"),
        plotlyjs=Markup(get_plotlyjs()),
    )


def number(value: float) -> str:
    """Nombre lisible, à quatre chiffres significatifs."""
    if not np.isfinite(value):
        return ""
    return f"{value:,.0f}".replace(",", " ") if abs(value) >= 10_000 else f"{value:.4g}"


def comparison_display(result: ExperimentResult) -> pd.DataFrame:
    """Tableau comparatif prêt à afficher."""
    t = result.comparison
    return pd.DataFrame(
        {
            "Modèle": t["label"],
            result.metric.label: t["mean"].map(number),
            "Intervalle à 95 %": [
                f"{number(a)} à {number(b)}" for a, b in zip(t["ci_low"], t["ci_high"], strict=True)
            ],
            "Entraînement": t["train_mean"].map(number),
            "p (contre le retenu)": t["p_value"].map(
                lambda p: "" if np.isnan(p) else "< 0,001" if p < 0.001 else f"{p:.3f}"
            ),
            "Durée (s)": t["seconds"].map(lambda s: f"{s:.1f}"),
        }
    )


def test_display(result: ExperimentResult) -> pd.DataFrame:
    """Scores de test prêts à afficher."""
    t = result.test_scores
    return pd.DataFrame(
        {
            "Métrique": t["label"],
            "Score": t["value"].map(number),
            "Intervalle à 95 %": [
                f"{number(a)} à {number(b)}" for a, b in zip(t["ci_low"], t["ci_high"], strict=True)
            ],
        }
    )


_STRATEGIES = {
    "random": "au hasard",
    "stratified": "au hasard, en respectant la proportion des classes",
    "group": "par groupes entiers",
    "time": "dans l'ordre du temps, le test étant la période la plus récente",
}


def supervised_report(result: ExperimentResult) -> str:
    """Rapport d'une expérience supervisée."""
    config, data, metric = result.config, result.data, result.metric
    main = result.test_scores.iloc[0]
    figures = []
    if data.classes:
        figures.append(
            plots.confusion(data.y_test, result.test_pred, data.classes, "Confusion sur le test")
        )
        if len(data.classes) == 2 and result.test_proba is not None:
            proba = result.test_proba[:, 1]
            figures.extend(plots.roc_pr(data.y_test, proba))
            figures.append(plots.calibration(calibration_table(data.y_test, proba)))
    else:
        figures.append(plots.predicted_vs_actual(data.y_test, result.test_pred, "Test"))
        figures.append(plots.residuals(data.y_test, result.test_pred, "Résidus sur le test"))

    importance = permutation_table(result)
    drift = drift_table(data.X_train, data.X_test, config.roles)
    drifted = drift[drift["drift"]]["variable"].tolist() if len(drift) else []
    protocol = (
        f"{len(data.y_train)} lignes d'entraînement et {len(data.y_test)} de test, séparées "
        + _STRATEGIES[config.split_strategy]
        + f". Validation croisée {'imbriquée' if config.modeling.nested else 'simple'} à "
        f"{config.modeling.outer_folds} plis, {config.modeling.n_trials} essais d'optimisation "
        "par modèle."
    )
    sections = [
        Section(
            "Résultat",
            [
                f"Modèle retenu : {result.best.label}. {metric.label} sur le test : "
                f"{number(main['value'])} (intervalle à 95 % : {number(main['ci_low'])} à "
                f"{number(main['ci_high'])})."
            ],
            tables=[test_display(result)],
        ),
        Section("Points d'attention", bullets=result.warnings or ["Aucun."]),
        Section("Protocole", [protocol]),
        Section(
            "Comparaison des modèles",
            tables=[comparison_display(result)],
            figures=[plots.model_comparison(result.comparison, metric.label, result.selected)],
        ),
        Section(
            "Hyperparamètres retenus",
            tables=[
                pd.DataFrame(
                    {
                        "Paramètre": list(result.best.params),
                        "Valeur": [
                            number(v) if isinstance(v, float) else str(v)
                            for v in result.best.params.values()
                        ],
                    }
                )
            ],
        ),
        Section("Comportement sur le test", figures=figures),
        Section(
            "Importance des variables",
            [f"Dégradation du score ({metric.label}) quand la variable est mélangée."],
            figures=[
                plots.bars(
                    importance["variable"].head(20).tolist(),
                    importance["importance"].head(20).to_numpy(),
                    "Importance par permutation, sur le test",
                    errors=importance["std"].head(20).to_numpy(),
                )
            ],
        ),
        Section(
            "Dérive entre entraînement et test",
            [
                f"Variables dont la distribution diffère : {', '.join(drifted)}."
                if drifted
                else "Aucune variable ne diffère nettement entre les deux jeux."
            ],
        ),
    ]
    return render(f"Prédire {config.roles.target}", sections, config)


def candidates_display(result: ClusteringResult) -> pd.DataFrame:
    """Tableau des découpages prêt à afficher."""
    t = result.candidates
    return pd.DataFrame(
        {
            "Algorithme": t["label"],
            "Groupes": t["k"],
            "Silhouette": t["silhouette"].round(3),
            "Stabilité": t["stability"].round(2),
            "Calinski-Harabasz": t["calinski_harabasz"].round(0),
            "Davies-Bouldin": t["davies_bouldin"].round(2),
            "Plus petit groupe": t["smallest"],
            "Bruit": t["noise"].map("{:.0%}".format),
        }
    )


def clustering_report(result: ClusteringResult) -> str:
    """Rapport d'un clustering."""
    best = result.chosen
    sizes = result.labels.value_counts().sort_index()
    sections = [
        Section(
            "Résultat",
            [
                f"{result.k} groupes trouvés par {best['label']}. Silhouette : "
                f"{best['silhouette']:.2f}. Stabilité : {best['stability']:.2f}. Test par "
                f"permutation : p = {result.p_value:.3f}."
            ],
            tables=[
                pd.DataFrame(
                    {
                        "Groupe": ["Bruit" if g == -1 else str(g) for g in sizes.index],
                        "Lignes": sizes.to_numpy(),
                        "Part": [f"{v:.1%}" for v in sizes / sizes.sum()],
                    }
                )
            ],
        ),
        Section("Points d'attention", bullets=result.warnings or ["Aucun."]),
        Section("Profil des groupes", figures=[plots.cluster_profile(result.profile)]),
        Section(
            "Choix du découpage",
            tables=[candidates_display(result)],
            figures=[
                plots.cluster_selection(result.candidates, "silhouette", "Silhouette"),
                plots.permutation_test(result.null_silhouettes, float(best["silhouette"])),
            ],
        ),
    ]
    return render("Groupes dans les données", sections, result.config)


def anomaly_report(result: AnomalyResult, config: AnomalyConfig) -> str:
    """Rapport d'une détection d'anomalies."""
    flagged = result.flagged
    table = pd.DataFrame(
        {"Ligne": flagged.index, "Score": flagged["score"].round(4), "Raison": flagged["raison"]}
    ).head(200)
    sections = [
        Section(
            "Résultat",
            [
                f"{len(flagged)} lignes signalées sur {len(result.table)}, soit la part demandée "
                f"({config.contamination:.1%}). {result.both} le sont par les deux méthodes "
                "séparément. Une ligne signalée est une ligne à examiner, pas à supprimer."
            ],
            tables=[table],
        )
    ]
    return render("Lignes inhabituelles", sections, config)
