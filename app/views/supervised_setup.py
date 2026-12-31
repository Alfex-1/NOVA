"""Configuration et lancement d'une expérience supervisée."""

import state
import streamlit as st

from nova.profiling import suggest_task
from nova.recommend import recommend
from nova.supervised import ModelingConfig, SplitConfig, SupervisedConfig, run_experiment
from nova.supervised.experiment import transformed_frames
from nova.supervised.metrics import METRICS, metrics_for
from nova.supervised.models import MODELS

data = state.require_data()
df = data.df
st.title("Entraîner un modèle")

# --- 1. Cible -----------------------------------------------------------------------------
st.header("1. Que faut-il prédire ?", divider="gray")
columns = [str(c) for c in df.columns]
left, right = st.columns(2)
target = left.selectbox("Variable cible", columns, key=state.keep("cfg_target", columns[-1]))
suggested = suggest_task(df[target])
tasks = {
    "regression": "Une quantité (régression)",
    "classification": "Une catégorie (classification)",
}
task = right.radio(
    "Nature de la cible",
    list(tasks),
    format_func=tasks.get,
    key=state.keep(f"cfg_task_{target}", suggested),
)
labels = state.as_text(df[target]).dropna()
n_classes = labels.nunique()
positive = None
if task == "classification":
    if n_classes == 2:
        counts = labels.value_counts()
        positive = right.selectbox(
            "Classe d'intérêt",
            counts.index.tolist(),
            key=state.keep(f"cfg_positive_{target}", counts.index[1]),
            help="Celle que vous cherchez à détecter.",
        )
    st.caption(
        "Répartition : "
        + ", ".join(f"{k} {v:.1%}" for k, v in labels.value_counts(normalize=True).head(8).items())
    )

# --- 2. Variables -------------------------------------------------------------------------
st.header("2. Avec quelles variables ?", divider="gray")
others = [c for c in columns if c != target]
left, right = st.columns(2)
none = lambda c: "Aucune" if c is None else c  # noqa: E731
group = left.selectbox(
    "Lignes liées entre elles par",
    [None, *others],
    format_func=none,
    key=f"cfg_group_{target}",
    help="Client, patient, machine… Leurs lignes resteront toutes du même côté de chaque découpage.",
)
time = right.selectbox(
    "Lignes ordonnées dans le temps par",
    [None, *[c for c in others if c != group]],
    format_func=none,
    key=f"cfg_time_{target}",
    help="Le modèle sera entraîné sur le passé et testé sur la période la plus récente.",
)
st.caption(
    "Mettez à « Ignorée » toute variable qui ne sera pas connue au moment de prédire : c'est la "
    "première cause de modèles trop beaux pour être vrais."
)
roles = state.roles_editor(data, {"target": target, "group": group, "time": time}, "supervised")

# --- 3. Prétraitement ---------------------------------------------------------------------
st.header("3. Prétraitement", divider="gray")
st.caption("Appris sur les seules lignes d'entraînement de chaque pli, donc sans fuite de données.")
preprocess = state.preprocessing_form(roles, True, "sup")
transform = "none"
if task == "regression":
    options = {"none": "Aucune", "log1p": "log(1 + y)", "yeo-johnson": "Yeo-Johnson"}
    transform = st.selectbox(
        "Transformer la cible",
        list(options),
        format_func=options.get,
        key="cfg_target_transform",
        help="Utile pour une cible très asymétrique (prix, revenus). Les scores restent dans "
        "l'unité d'origine.",
    )
drop_duplicates = st.checkbox(
    "Supprimer les lignes en double", key=state.keep("cfg_duplicates", True)
)

# --- 4. Modèles et validation -------------------------------------------------------------
st.header("4. Modèles et validation", divider="gray")
rare = int(labels.value_counts().min()) if task == "classification" else None
advice = recommend(len(df), task, rare)
for reason in advice.reasons:
    st.caption(f"Réglages proposés. {reason}")
suffix = f"{data.version}_{target}_{task}"

models = st.multiselect(
    "Modèles à comparer",
    list(MODELS),
    format_func=lambda m: MODELS[m].label,
    key=state.keep(f"cfg_models_{suffix}", advice.models),
)
for name in models:
    if (limit := MODELS[name].slow_above) and len(df) > limit:
        st.warning(f"{MODELS[name].label} sera très lent sur {len(df)} lignes.")
available = [m.name for m in metrics_for(task)]
left, right = st.columns(2)
metric = left.selectbox(
    "Métrique à optimiser",
    available,
    format_func=lambda m: METRICS[m].label,
    key=state.keep(f"cfg_metric_{suffix}", advice.metric),
)
if METRICS[metric].note:
    left.caption(METRICS[metric].note)
usual = ["r2", "mae"] if task == "regression" else ["roc_auc", "balanced_accuracy"]
usual = [m for m in usual if m != metric]
extra = right.multiselect(
    "Métriques à afficher aussi",
    [m for m in available if m != metric],
    format_func=lambda m: METRICS[m].label,
    key=state.keep(f"cfg_extra_{suffix}_{metric}", usual),
)
with st.expander("Réglages de la validation"):
    a, b, c = st.columns(3)
    test_size = a.slider(
        "Part du jeu de test (%)", 5, 50, step=5,
        key=state.keep("cfg_test_size", 20), disabled=data.test is not None,
    )  # fmt: skip
    nested = a.toggle(
        "Validation croisée imbriquée",
        key=state.keep(f"cfg_nested_{suffix}", advice.nested),
        help="Réoptimise les hyperparamètres dans chaque pli. Plus long, mais le score n'est plus "
        "flatté par l'optimisation.",
    )
    outer = b.number_input(
        "Plis d'évaluation", 2, 20, key=state.keep(f"cfg_outer_{suffix}", advice.outer_folds)
    )
    repeats = b.number_input(
        "Répétitions", 1, 10,
        key=state.keep(f"cfg_repeats_{suffix}", advice.outer_repeats), disabled=time is not None,
    )  # fmt: skip
    inner = c.number_input(
        "Plis d'optimisation", 2, 20, key=state.keep(f"cfg_inner_{suffix}", advice.inner_folds)
    )
    trials = c.number_input(
        "Essais par optimisation", 1, 500, key=state.keep(f"cfg_trials_{suffix}", advice.n_trials)
    )
    max_rows = b.number_input(
        "Lignes par essai, au plus", 100, None, step=1000,
        key=state.keep(f"cfg_max_rows_{suffix}", advice.tuning_max_rows),
    )  # fmt: skip
    rules = {"best": "Meilleur score moyen", "one_se": "Le plus simple, à une erreur standard près"}
    rule = a.selectbox("Choix du modèle", list(rules), format_func=rules.get, key="cfg_rule")
    weight = task == "classification" and c.checkbox(
        "Compenser le déséquilibre des classes",
        key="cfg_weight",
        help="Déforme les probabilités. Choisir un seuil de décision est souvent préférable.",
    )
    seed = c.number_input("Graine aléatoire", 0, None, key=state.keep("cfg_seed", 42))
    refit = a.checkbox(
        "Réentraîner le modèle exporté sur toutes les données", key=state.keep("cfg_refit", True)
    )

if not models:
    st.info("Choisissez au moins un modèle.")
    st.stop()
with state.user_errors():
    config = SupervisedConfig(
        roles=roles,
        preprocess=preprocess,
        split=SplitConfig(test_size=test_size / 100),
        modeling=ModelingConfig(
            task=task,
            models=models,
            metric=metric,
            extra_metrics=extra,
            positive_class=positive,
            class_weight="balanced" if weight else "none",
            target_transform=transform,
            n_trials=trials,
            inner_folds=inner,
            outer_folds=outer,
            outer_repeats=repeats,
            nested=nested,
            selection_rule=rule,
            tuning_max_rows=max_rows,
        ),
        drop_duplicates=drop_duplicates,
        refit_on_all=refit,
        seed=seed,
    )

studies = 1 + outer * (1 if time else repeats) if nested else 1
fits = studies * trials * inner * len(models)
st.caption(f"Au plus {fits:,} ajustements de modèles.".replace(",", " "))
if st.button("Lancer", type="primary", icon=":material/play_arrow:"):
    bar, callback = state.progress_bar("Préparation")
    with state.user_errors():
        result = run_experiment(df, config, data.test, callback)
    state.store_result("result_supervised", result)
    st.switch_page("views/supervised_results.py")

with st.expander("Je veux seulement les données prétraitées"):
    st.caption(
        "Prétraitement appris sur l'entraînement, appliqué au test. Ne refaites pas de validation "
        "croisée sur ces fichiers : le prétraitement a déjà vu tous les plis."
    )
    if st.button("Préparer les fichiers"):
        with state.user_errors(), st.spinner("Prétraitement…"):
            st.session_state["result_frames"] = transformed_frames(df, config, data.test)
    if frames := st.session_state.get("result_frames"):
        for frame, name in zip(frames, ("train", "test"), strict=True):
            state.download(
                f"{name}.csv ({len(frame)} lignes)",
                frame.to_csv(index=False),
                f"{name}.csv",
                "text/csv",
            )
