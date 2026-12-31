"""Prédictions sur de nouvelles données."""

import pandas as pd
import state
import streamlit as st

from nova.io import SUPPORTED_EXTENSIONS, read_table

state.require_data()
st.title("Prédire")
result = st.session_state.get("result_supervised")
if result is None:
    st.info("Entraînez d'abord un modèle.")
    st.page_link("views/supervised_setup.py", label="Entraîner un modèle", icon=":material/tune:")
    st.stop()

roles = result.config.roles
st.markdown(
    f"Modèle : **{result.best.label}**, cible **{roles.target}**. Le fichier doit contenir les "
    f"colonnes : {', '.join(roles.features)}."
)
file = st.file_uploader("Nouvelles données", SUPPORTED_EXTENSIONS)
if file is None:
    st.stop()
with state.user_errors(), st.spinner("Prédiction…"):
    new = read_table(file.getvalue(), file.name)
    out = new.assign(**{f"{roles.target}_predit": result.bundle.predict(new)})
    if result.data.classes:
        proba = result.bundle.predict_proba(new).add_prefix("proba_")
        out = pd.concat([out, proba], axis=1)
st.dataframe(out.head(200))
state.download("predictions.csv", out.to_csv(index=False), "predictions.csv", "text/csv")
