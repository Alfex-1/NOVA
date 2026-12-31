"""Recherche de groupes."""

import state
import streamlit as st

from nova import plots, report
from nova.codegen import generate_script
from nova.unsupervised import ClusteringConfig, UnsupervisedConfig, run_clustering, run_pca
from nova.unsupervised.clustering import LABELS

KEY = "result_clustering"
data = state.require_data()
st.title("Chercher des groupes")

with st.expander("Variables et prétraitement", expanded=KEY not in st.session_state):
    st.caption(
        "Les groupes dépendent entièrement des variables choisies : ne gardez que celles qui ont "
        "un sens pour votre question. Une variable catégorielle pèse autant que son nombre de "
        "modalités."
    )
    roles = state.roles_editor(data, {}, "unsupervised")
    preprocess = state.preprocessing_form(roles, False, "clu")

left, right = st.columns(2)
algorithms = left.multiselect(
    "Algorithmes", list(LABELS), format_func=LABELS.get, key=state.keep("cfg_clu_algorithms", ["kmeans", "gmm"]),
    help="K-means : groupes ronds. Mélange gaussien : ellipses. Ward : hiérarchie. HDBSCAN : formes "
    "quelconques, avec du bruit, et choisit lui-même le nombre de groupes.",
)  # fmt: skip
k_min, k_max = right.slider(
    "Nombre de groupes à essayer", 2, 20, key=state.keep("cfg_clu_k", (2, 8))
)
if not algorithms:
    st.stop()

if st.button("Chercher", type="primary", icon=":material/play_arrow:"):
    bar, callback = state.progress_bar("Préparation")
    with state.user_errors():
        config = ClusteringConfig(
            roles=roles, preprocess=preprocess, algorithms=algorithms, k_min=k_min, k_max=k_max
        )
        state.store_result(KEY, run_clustering(data.df, config, callback))
    st.rerun()

result = st.session_state.get(KEY)
if result is None:
    st.stop()

best = result.chosen
st.divider()
a, b, c, d = st.columns(4)
a.metric("Groupes", result.k, border=True, help=f"Trouvés par {best['label']}.")
b.metric(
    "Silhouette",
    f"{best['silhouette']:.2f}",
    border=True,
    help="De -1 à 1. Au-delà de 0,5 : groupes nets.",
)
c.metric(
    "Stabilité",
    f"{best['stability']:.2f}",
    border=True,
    help="1 : mêmes groupes avec d'autres lignes.",
)
d.metric(
    "p (permutation)",
    f"{result.p_value:.3f}",
    border=True,
    help="Probabilité de faire aussi bien sur des données sans lien entre variables.",
)
state.show_warnings(result.warnings)

VIEWS = ["Profil", "Carte", "Choix du découpage", "Exporter"]
view = (
    st.segmented_control("Vue", VIEWS, default=VIEWS[0], label_visibility="collapsed") or VIEWS[0]
)

if view == "Profil":
    sizes = result.labels.value_counts().sort_index()
    names = ["Bruit" if g == -1 else f"Groupe {g}" for g in sizes.index]
    left, right = st.columns([2, 3])
    with left:
        state.chart(plots.bars(names, sizes.to_numpy(), "Taille des groupes", "Lignes"), "sizes")
    with right:
        state.chart(plots.silhouette_by_cluster(result.silhouettes), "silhouettes")
    state.chart(plots.cluster_profile(result.profile), "profile")
    st.caption(
        "Écart à l'ensemble : en écarts-types pour une variable numérique, en proportion pour une "
        "modalité. Aucune p-value : les groupes ont été construits pour différer."
    )

elif view == "Carte":
    numeric = result.config.roles.numeric
    if len(numeric) < 2:
        st.info("La carte demande au moins deux variables numériques.")
    else:
        settings = UnsupervisedConfig(
            roles=result.config.roles, preprocess=result.config.preprocess
        )
        pca = state.memo(KEY, "pca", lambda: run_pca(data.df, settings, 5), "Projection…")
        groups = sorted(g for g in result.labels.unique() if g != -1)
        group = st.segmented_control(
            "Groupe mis en évidence", groups, default=groups[0], format_func=lambda g: f"Groupe {g}"
        )
        points = pca.scores[["CP1", "CP2"]].sample(min(len(pca.scores), 5000), random_state=0)
        mask = (result.labels.loc[points.index] == group).to_numpy()
        share = pca.variance["part"]
        axes = (f"CP1 ({share[0]:.0%})", f"CP2 ({share[1]:.0%})")
        state.chart(
            plots.scatter_highlight(
                points, mask, "Projection sur deux axes d'ACP", f"Groupe {group}", axes
            ),
            "map",
        )
        st.caption(
            f"Ces deux axes ne montrent que {share[:2].sum():.0%} de la variance : des groupes "
            "superposés ici peuvent être bien séparés dans l'espace complet."
        )

elif view == "Choix du découpage":
    left, right = st.columns(2)
    with left:
        state.chart(plots.cluster_selection(result.candidates, "silhouette", "Silhouette"), "sil")
    with right:
        state.chart(plots.cluster_selection(result.candidates, "stability", "Stabilité"), "stab")
    state.chart(plots.permutation_test(result.null_silhouettes, float(best["silhouette"])), "null")
    state.table(report.candidates_display(result))

else:
    st.markdown("Rien n'est téléchargé sans votre clic.")
    stem = state.stem(data.name)
    left, middle, right = st.columns(3)
    with left, st.container(border=True):
        st.markdown("**Données**\n\nVotre fichier, avec le groupe de chaque ligne.")
        state.download(
            "groupes.csv",
            lambda: data.df.assign(groupe=result.labels).to_csv(index=False),
            f"{stem}_groupes.csv",
            "text/csv",
        )
    with middle, st.container(border=True):
        st.markdown("**Rapport**\n\nPage HTML autonome.")
        state.download(
            "rapport.html",
            lambda: report.clustering_report(result),
            f"rapport_{stem}.html",
            "text/html",
        )
    with right, st.container(border=True):
        st.markdown("**Code**\n\nScript Python qui refait cette analyse.")
        state.download(
            "groupes.py", generate_script(result.config, data.name), "groupes.py", "text/x-python"
        )
