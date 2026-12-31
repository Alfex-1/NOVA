"""Détection d'anomalies."""

import state
import streamlit as st

from nova import report
from nova.codegen import generate_script
from nova.unsupervised import AnomalyConfig, run_anomalies

KEY = "result_anomalies"
data = state.require_data()
st.title("Repérer les anomalies")
with st.expander("Variables et prétraitement", expanded=KEY not in st.session_state):
    roles = state.roles_editor(data, {}, "unsupervised")
    preprocess = state.preprocessing_form(roles, False, "ano")
share = st.slider(
    "Part de lignes à signaler (%)", 0.1, 20.0, step=0.1, key=state.keep("cfg_ano_share", 1.0),
    help="Votre capacité à les examiner. Aucune méthode ne connaît la vraie proportion.",
)  # fmt: skip
if st.button("Analyser", type="primary", icon=":material/play_arrow:"):
    with state.user_errors(), st.spinner("Isolation Forest et Local Outlier Factor…"):
        config = AnomalyConfig(roles=roles, preprocess=preprocess, contamination=share / 100)
        state.store_result(KEY, (run_anomalies(data.df, config), config))
    st.rerun()
if KEY not in st.session_state:
    st.stop()

result, config = st.session_state[KEY]
flagged = result.flagged
a, b, c = st.columns(3)
a.metric("Lignes signalées", len(flagged), border=True)
b.metric("Par les deux méthodes", result.both, border=True)
c.metric(
    "Accord entre méthodes", f"{result.agreement:.2f}", border=True, help="Corrélation de rang."
)
st.caption("À examiner, pas à supprimer : une anomalie peut être l'information la plus précieuse.")
st.dataframe(flagged[["score", "raison"]].join(data.df).head(500))

stem = state.stem(data.name)
left, middle, right = st.columns(3)
with left:
    state.download(
        "anomalies.csv",
        lambda: data.df.join(result.table).to_csv(index=False),
        f"{stem}_anomalies.csv",
        "text/csv",
    )
with middle:
    state.download(
        "rapport.html",
        lambda: report.anomaly_report(result, config),
        f"rapport_{stem}.html",
        "text/html",
    )
with right:
    state.download(
        "anomalies.py", generate_script(config, data.name), "anomalies.py", "text/x-python"
    )
