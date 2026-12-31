"""Réduction de dimension."""

import state
import streamlit as st

from nova import plots
from nova.unsupervised import UnsupervisedConfig, run_pca, run_tsne

data = state.require_data()
st.title("Réduire les dimensions")
with st.expander("Variables et prétraitement", expanded="result_pca" not in st.session_state):
    roles = state.roles_editor(data, {}, "unsupervised")
    preprocess = state.preprocessing_form(roles, False, "red")
with state.user_errors():
    config = UnsupervisedConfig(roles=roles, preprocess=preprocess)

method = st.segmented_control("Méthode", ["ACP", "t-SNE"], default="ACP") or "ACP"

if method == "ACP":
    st.caption("Résume les variables numériques en axes, du plus au moins informatif.")
    if st.button("Calculer l'ACP", type="primary"):
        with state.user_errors(), st.spinner("ACP…"):
            state.store_result("result_pca", run_pca(data.df, config))
        st.rerun()
    if (result := st.session_state.get("result_pca")) is None:
        st.stop()
    n = result.n_significant
    share = result.variance["part_cumulee"].iloc[n - 1] if n else 0
    if n:
        st.success(
            f"{n} axes dépassent ce que produit le hasard ; ils portent {share:.0%} de la variance."
        )
    else:
        st.warning("Aucun axe ne dépasse le hasard : ces variables sont sans lien entre elles.")
    state.chart(plots.scree(result.variance), "scree")
    axes = result.scores.columns.tolist()
    left, right = st.columns(2)
    x = left.selectbox("Axe horizontal", axes, 0)
    y = right.selectbox("Axe vertical", [a for a in axes if a != x], 0)
    with left:
        state.chart(plots.correlation_circle(result.correlations, x, y), "circle")
    with right:
        points = result.scores[[x, y]].sample(min(len(result.scores), 5000), random_state=0)
        state.chart(
            plots.scatter_highlight(points, None, "Lignes projetées", axes=(x, y)), "scores"
        )
    st.markdown("**Corrélations entre variables et axes**")
    st.dataframe(result.correlations.iloc[:, : max(n, 2)].round(2))
    state.download(
        "coordonnees.csv",
        lambda: result.scores.to_csv(index=False),
        "coordonnees_acp.csv",
        "text/csv",
    )
else:
    st.warning(
        "t-SNE donne une image, pas une preuve : la distance entre deux amas et leur taille n'ont "
        "pas de sens, et il en dessine même dans du bruit. Vérifiez dans « Groupes »."
    )
    perplexity = st.slider(
        "Perplexité", 5, 100, 30, help="Taille du voisinage. Essayez-en plusieurs."
    )
    if st.button("Calculer la projection", type="primary"):
        with state.user_errors(), st.spinner("t-SNE…"):
            state.store_result("result_tsne", run_tsne(data.df, config, perplexity))
    if (points := st.session_state.get("result_tsne")) is not None:
        state.chart(plots.scatter_highlight(points, None, f"t-SNE ({len(points)} lignes)"), "tsne")
