"""Accueil : ce que fait NOVA et par où commencer."""

import state
import streamlit as st

st.title("NOVA")
st.markdown(
    "Numerical Optimization & Validation Assistant. Importez un tableau, choisissez une question, "
    "obtenez une réponse accompagnée de son incertitude."
)

supervised, unsupervised = st.columns(2, gap="large")
with supervised, st.container(border=True):
    st.subheader("Supervisé")
    st.markdown(
        "Vous avez une variable à prédire.\n\n"
        "NOVA met un jeu de test de côté, optimise et compare plusieurs modèles par validation "
        "croisée, puis note le meilleur une seule fois sur le test."
    )
    st.page_link("views/supervised_setup.py", label="Entraîner un modèle", icon=":material/tune:")
with unsupervised, st.container(border=True):
    st.subheader("Non supervisé")
    st.markdown(
        "Vous n'avez rien à prédire, mais une structure à découvrir.\n\n"
        "NOVA cherche des groupes et vérifie qu'ils ne sont pas dus au hasard, résume les "
        "variables en quelques axes, et signale les lignes inhabituelles."
    )
    st.page_link(
        "views/clustering.py", label="Chercher des groupes", icon=":material/bubble_chart:"
    )

if state.dataset() is None:
    st.divider()
    st.page_link("views/data.py", label="Importer des données", icon=":material/upload_file:")
