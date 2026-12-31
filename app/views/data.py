"""Import des données."""

import state
import streamlit as st

from nova.io import SUPPORTED_EXTENSIONS, read_table

st.title("Importer des données")

left, right = st.columns([3, 2], gap="large")
with left:
    file = st.file_uploader("Fichier à analyser", SUPPORTED_EXTENSIONS, key="upload_train")
    if file is not None and st.session_state.get("loaded_id") != file.file_id:
        with state.user_errors(), st.spinner("Lecture…"):
            state.load(read_table(file.getvalue(), file.name), file.name)
        st.session_state["loaded_id"] = file.file_id
with right:
    examples = state.examples()
    choice = st.selectbox("Ou un exemple", list(examples), index=None, placeholder="Choisir")
    if st.button("Charger l'exemple", disabled=choice is None):
        state.load(examples[choice](), choice.split(" (")[0])

if (data := state.dataset()) is None:
    st.caption("CSV, TXT, TSV (séparateur et décimales détectés), Excel ou Parquet.")
    st.stop()

with st.expander("J'ai un jeu de test séparé (supervisé)", expanded=data.test is not None):
    test = st.file_uploader("Fichier de test", SUPPORTED_EXTENSIONS, key=f"test_{data.version}")
    if test is not None and data.test_name != test.name:
        with state.user_errors():
            data.test, data.test_name = read_table(test.getvalue(), test.name), test.name
    if data.test is not None:
        missing = set(data.df.columns) - set(data.test.columns)
        st.write(f"{data.test_name} : {len(data.test)} lignes.")
        if missing:
            st.warning(f"Colonnes absentes du test : {', '.join(sorted(missing))}")
        if st.button("Retirer le fichier de test"):
            data.test = None
            st.rerun()

st.subheader(data.name)
a, b, c, d = st.columns(4)
a.metric("Lignes", f"{len(data.df):,}".replace(",", " "))
b.metric("Colonnes", data.df.shape[1])
c.metric("Cellules manquantes", f"{data.df.isna().mean().mean():.1%}")
d.metric("Lignes en double", int(data.df.duplicated().sum()))
st.dataframe(data.df.head(100))
