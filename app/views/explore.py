"""Exploration des données."""

import pandas as pd
import state
import streamlit as st

from nova import plots
from nova.association import association_matrix
from nova.profiling import find_alerts, missing_correlation, suggest_roles, suggest_task, summarize

data = state.require_data()
st.title("Explorer")


@st.cache_data(show_spinner="Analyse…", max_entries=5)
def profile(version: int, _df: pd.DataFrame) -> pd.DataFrame:
    return summarize(_df)


@st.cache_data(show_spinner="Recherche de problèmes…", max_entries=20)
def alerts(version: int, target: str | None, _df: pd.DataFrame) -> list[tuple[str, str]]:
    task = suggest_task(_df[target]) if target else None
    return [(a.level, a.message) for a in find_alerts(_df, suggest_roles(_df, target), task)]


@st.cache_data(show_spinner="Calcul des associations…", max_entries=5)
def associations(version: int, _df: pd.DataFrame, numeric: list, nominal: list) -> pd.DataFrame:
    sample = _df.sample(min(len(_df), 20_000), random_state=0)
    return association_matrix(sample, numeric, nominal)


target = st.selectbox(
    "Variable à prédire, si vous en avez une",
    [None, *data.df.columns],
    format_func=lambda c: "Aucune" if c is None else c,
    key="cfg_explore_target",
)
summary, variable, links, missing = st.tabs(
    ["Qualité", "Variable par variable", "Associations", "Valeurs manquantes"]
)

with summary:
    icons = {"critique": st.error, "attention": st.warning, "info": st.info}
    with state.user_errors():
        found = alerts(data.version, target, data.df)
    for level, message in found:
        icons[level](message)
    if not found:
        st.success("Aucun problème détecté.", icon=":material/check_circle:")
    frame = profile(data.version, data.df)
    frame = frame.assign(**{"Rôle proposé": frame["Rôle proposé"].map(state.KINDS)})
    state.table(frame.round(3))

with variable:
    column = st.selectbox("Variable", [c for c in data.df.columns if c != target])
    is_class = target is not None and suggest_task(data.df[target]) == "classification"
    state.chart(
        plots.distribution(data.df[column], data.df[target] if is_class else None), "distribution"
    )
    if target is not None and not is_class:
        state.chart(plots.relation(data.df[column], data.df[target]), "relation")

with links:
    st.caption(
        "Entre variables numériques, valeur absolue de la corrélation de Spearman ; entre "
        "catégorielles, V de Cramér corrigé."
    )
    numeric = [c for c, k in data.kinds.items() if k == "numeric"][:40]
    nominal = [c for c, k in data.kinds.items() if k == "nominal" and data.df[c].nunique() <= 50][
        :20
    ]
    for name, columns, args in (
        ("numériques", numeric, (numeric, [])),
        ("catégorielles", nominal, ([], nominal)),
    ):
        if len(columns) > 1:
            matrix = associations(data.version, data.df, *args)
            state.chart(plots.heatmap(matrix, f"Variables {name}", diverging=False), name)

with missing:
    share = data.df.isna().mean()
    share = share[share > 0].sort_values(ascending=False)
    if share.empty:
        st.success("Aucune valeur manquante.", icon=":material/check_circle:")
    else:
        state.chart(
            plots.bars(
                share.index[:30].tolist(), 100 * share.to_numpy()[:30],
                "Valeurs manquantes par variable", "%",
            ),
            "missing",
        )  # fmt: skip
        matrix = missing_correlation(data.df)
        if len(matrix) > 1:
            state.chart(plots.heatmap(matrix, "Absences simultanées (corrélation)"), "missing_corr")
            st.caption("Des valeurs absentes ensemble ne le sont probablement pas par hasard.")
