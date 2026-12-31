"""Point d'entrée de l'application : `streamlit run app/main.py`."""

from pathlib import Path

import state
import streamlit as st

ROOT = Path(__file__).parent
ICON = ROOT.parent / "assets" / "icon.png"

st.set_page_config(page_title="NOVA", page_icon=str(ICON), layout="wide")
state.init()

page = st.navigation(
    {
        "": [st.Page("views/home.py", title="Accueil", icon=":material/home:", default=True)],
        "Données": [
            st.Page("views/data.py", title="Importer", icon=":material/upload_file:"),
            st.Page("views/explore.py", title="Explorer", icon=":material/query_stats:"),
        ],
        "Supervisé": [
            st.Page("views/supervised_setup.py", title="Entraîner", icon=":material/tune:"),
            st.Page(
                "views/supervised_results.py", title="Résultats", icon=":material/leaderboard:"
            ),
            st.Page(
                "views/supervised_predict.py", title="Prédire", icon=":material/online_prediction:"
            ),
        ],
        "Non supervisé": [
            st.Page("views/clustering.py", title="Groupes", icon=":material/bubble_chart:"),
            st.Page("views/reduction.py", title="Dimensions", icon=":material/compress:"),
            st.Page("views/anomalies.py", title="Anomalies", icon=":material/troubleshoot:"),
        ],
    }
)
st.logo(str(ICON), size="large")
with st.sidebar:
    if (data := state.dataset()) is not None:
        lines = f"{len(data.df):,}".replace(",", " ")
        st.caption(f"**{data.name}**  \n{lines} lignes, {data.df.shape[1]} colonnes")
state.enter_page(page.url_path)
page.run()
