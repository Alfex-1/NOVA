"""Résultats d'une expérience supervisée."""

import state
import streamlit as st

from nova import plots, report
from nova.codegen import generate_script
from nova.supervised import diagnostics, explain
from nova.supervised.experiment import BASELINE

KEY = "result_supervised"
data = state.require_data()
st.title("Résultats")
result = st.session_state.get(KEY)
if result is None:
    st.info("Aucun modèle entraîné pour l'instant.")
    st.page_link("views/supervised_setup.py", label="Entraîner un modèle", icon=":material/tune:")
    st.stop()

config, metric, classes = result.config, result.metric, result.data.classes
binary = len(classes) == 2
main = result.test_scores.iloc[0]

st.markdown(
    f"**{result.best.label}** est retenu pour prédire **{config.roles.target}**. Score sur "
    f"{len(result.data.y_test)} lignes de test, jamais vues :"
)
for column, row in zip(
    st.columns(max(4, len(result.test_scores))), result.test_scores.itertuples(), strict=False
):
    column.metric(row.label, report.number(row.value), border=True)
    column.caption(f"{report.number(row.ci_low)} à {report.number(row.ci_high)} (95 %)")
state.show_warnings(result.warnings)

VIEWS = ["Comparaison", "Erreurs", "Diagnostics", "Interprétation", "Dérive", "Exporter"]
view = (
    st.segmented_control("Vue", VIEWS, default=VIEWS[0], label_visibility="collapsed") or VIEWS[0]
)

if view == "Comparaison":
    state.chart(plots.model_comparison(result.comparison, metric.label, result.selected), "compare")
    state.table(report.comparison_display(result))
    st.caption(
        "Intervalles et tests corrigés pour la dépendance entre plis (Nadeau et Bengio), p-values "
        "ajustées par Holm. Un écart important entre entraînement et validation trahit un "
        "surajustement."
    )
    name = st.selectbox(
        "Détail d'un modèle",
        [n for n in result.results if n != BASELINE],
        format_func=lambda n: result.results[n].label,
    )
    model = result.results[name]
    left, right = st.columns([3, 2])
    with left:
        state.chart(
            plots.tuning_history(model.history, metric.label, metric.greater_is_better), "tuning"
        )
    with right:
        st.markdown("**Hyperparamètres**")
        st.json(model.params)
        st.markdown("**Score par pli**")
        state.table(model.valid_scores.round(4).rename_axis("pli").reset_index())

elif view == "Erreurs":
    y, pred, proba = result.data.y_test, result.test_pred, result.test_proba
    if classes:
        state.chart(
            plots.confusion(y, pred, classes, "Matrice de confusion, sur le test"), "confusion"
        )
        if binary:
            roc, pr = plots.roc_pr(y, proba[:, 1])
            left, right = st.columns(2)
            with left:
                state.chart(roc, "roc")
            with right:
                state.chart(pr, "pr")
            state.chart(
                plots.calibration(diagnostics.calibration_table(y, proba[:, 1])), "calibration"
            )
            st.subheader("Choisir un seuil de décision")
            st.caption(
                "Par défaut, une ligne est classée "
                f"« {classes[1]} » au-dessus de 0,5. Le bon seuil dépend du coût de chaque erreur, "
                "que vous seul connaissez. Calculé sur l'entraînement, hors pli : le test reste "
                "vierge."
            )
            truth = result.data.y_train[result.best.oof_rows]
            curve = diagnostics.threshold_table(truth, result.best.oof_proba[:, 1])
            state.chart(plots.thresholds(curve), "thresholds")
            threshold = st.slider("Seuil", 0.02, 0.98, 0.5, 0.02)
            row = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
            a, b, c = st.columns(3)
            a.metric("Précision", f"{row['precision']:.1%}")
            b.metric("Rappel", f"{row['recall']:.1%}")
            c.metric(f"Lignes classées {classes[1]}", f"{row['flagged']:.1%}")
    else:
        left, right = st.columns(2)
        with left:
            state.chart(plots.predicted_vs_actual(y, pred, "Prédit et réel, sur le test"), "actual")
        with right:
            state.chart(plots.residuals(y, pred, "Résidus, sur le test"), "residuals")
        st.caption(
            "Des résidus en éventail signalent une erreur qui croît avec la prédiction ; une "
            "courbe, une forme que le modèle n'a pas captée."
        )

elif view == "Diagnostics":
    out = state.memo(
        KEY, "bias", lambda: diagnostics.bias_variance(result), "Réentraînements bootstrap…"
    )
    st.subheader("Biais et variance")
    st.markdown(out.verdict)
    a, b, c, d = st.columns(4)
    unit = "Taux d'erreur" if classes else "Erreur quadratique"
    a.metric(unit, report.number(out.loss))
    b.metric("Biais" if classes else "Biais² et bruit", report.number(out.bias))
    c.metric("Variance nette" if classes else "Variance", report.number(out.variance))
    d.metric("Erreur d'une constante", report.number(out.reference_loss))
    st.caption(
        f"Mesuré sur {out.n_rounds} réentraînements, sans toucher au jeu de test."
        + (
            " La variance nette est négative quand l'instabilité corrige des erreurs."
            if classes
            else ""
        )
    )
    curve = state.memo(
        KEY, "curve", lambda: diagnostics.learning_curve(result), "Courbe d'apprentissage…"
    )
    state.chart(plots.learning_curve(curve, metric.label), "learning")
    st.caption("Si la courbe de validation progresse encore à droite, plus de données aideraient.")

elif view == "Interprétation":
    st.caption(
        "Ces mesures décrivent le modèle, pas la réalité : une variable importante pour prédire "
        "n'est pas forcément une cause."
    )
    table = state.memo(
        KEY, "permutation", lambda: explain.permutation_table(result), "Permutations…"
    )
    top = table.head(20)
    state.chart(
        plots.bars(
            top["variable"].tolist(), top["importance"].to_numpy(),
            f"Dégradation de {metric.label} quand on mélange la variable", errors=top["std"].to_numpy(),
        ),
        "permutation",
    )  # fmt: skip
    st.caption(
        "Deux variables très corrélées se partagent l'importance et paraissent chacune faibles."
    )

    index = len(classes) - 1
    if len(classes) > 2:
        index = st.selectbox(
            "Classe expliquée", range(len(classes)), format_func=classes.__getitem__
        )
    shap = state.memo(
        KEY, f"shap_{index}", lambda: explain.shap_table(result, index), "Valeurs de Shapley…"
    )
    st.subheader("Effet d'une variable")
    chosen = st.selectbox("Variable", shap.importance().index.tolist())
    if chosen in shap.data:
        state.chart(
            plots.shap_dependence(shap.data[chosen], shap.values[chosen], shap.unit), "dependence"
        )
    st.subheader("Expliquer une prédiction")
    row = st.selectbox("Ligne du test", shap.data.index.tolist())
    contributions = shap.values.loc[row]
    source = shap.data.loc[row].reindex(contributions.index).fillna("")
    state.chart(plots.shap_waterfall(contributions, source, shap.base, shap.unit), "waterfall")
    if (coefficients := explain.linear_coefficients(result)) is not None:
        st.subheader("Coefficients")
        state.table(coefficients.round(4))
        st.caption(
            "Pour un écart-type de chaque variable numérique. Pas de p-value : la pénalisation et "
            "la sélection du modèle les rendraient fausses."
        )

elif view == "Dérive":
    st.markdown("Le jeu de test ressemble-t-il à l'entraînement ? Sinon, le score de test trompe.")
    auc = state.memo(
        KEY, "adversarial", lambda: diagnostics.adversarial_auc(result), "Validation adverse…"
    )
    st.metric("AUC d'un modèle qui distingue test et entraînement", f"{auc:.2f}")
    st.caption("Proche de 0,5 : indiscernables. Au-delà de 0,6 environ, cherchez pourquoi.")
    drift = state.memo(
        KEY, "drift",
        lambda: diagnostics.drift_table(result.data.X_train, result.data.X_test, config.roles),
        "Comparaison des distributions…",
    )  # fmt: skip
    state.table(
        drift.rename(
            columns={
                "variable": "Variable", "test": "Test", "p_value": "p", "psi": "PSI",
                "p_adjusted": "p ajustée", "drift": "Dérive",
            }
        ).round(4)
    )  # fmt: skip
    st.caption("Dérive : p ajustée (Benjamini-Hochberg) sous 0,05 et PSI au-dessus de 0,1.")

else:
    st.markdown("Rien n'est téléchargé sans votre clic.")
    stem = state.stem(data.name)
    left, middle, right = st.columns(3)
    with left, st.container(border=True):
        st.markdown(
            "**Modèle**\n\nPrétraitement compris. Prédit directement sur des données brutes."
        )
        if st.button("Préparer le modèle"):
            state.memo(KEY, "bundle", result.bundle.to_bytes, "Entraînement final…")
        if content := st.session_state[f"{KEY}_cache"].get("bundle"):
            state.download("modele.joblib", content, "modele.joblib", "application/octet-stream")
    with middle, st.container(border=True):
        st.markdown("**Rapport**\n\nPage HTML autonome, à lire ou à imprimer en PDF.")
        if st.button("Préparer le rapport"):
            state.memo(KEY, "report", lambda: report.supervised_report(result), "Rédaction…")
        if content := st.session_state[f"{KEY}_cache"].get("report"):
            state.download("rapport.html", content, f"rapport_{stem}.html", "text/html")
    with right, st.container(border=True):
        st.markdown("**Code**\n\nScript Python qui refait cette expérience, ou sa configuration.")
        script = generate_script(
            config, data.name, data.test_name if data.test is not None else None
        )
        state.download("experience.py", script, "experience.py", "text/x-python")
        state.download(
            "config.json", config.model_dump_json(indent=2), "config.json", "application/json"
        )
    with st.expander("Voir le script"):
        st.code(script, "python")
