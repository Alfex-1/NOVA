"""État de session et éléments d'interface partagés entre les pages."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from pydantic import ValidationError

from nova.config import ColumnRoles, PreprocessConfig
from nova.errors import NovaError
from nova.preprocessing import as_text
from nova.profiling import suggest_kind

KINDS = {
    "numeric": "Numérique",
    "nominal": "Catégorielle",
    "ordinal": "Ordinale",
    "date": "Date",
    "ignored": "Ignorée",
}
_BY_LABEL = {label: kind for kind, label in KINDS.items()}
_PERSISTENT = "cfg_"


@dataclass
class Data:
    """Fichier chargé. `version` change à chaque chargement et invalide les caches."""

    df: pd.DataFrame
    name: str
    version: int
    test: pd.DataFrame | None = None
    test_name: str | None = None
    kinds: dict[str, str] = field(default_factory=dict)  # rôles proposés à l'import


def init() -> None:
    """À appeler en tête de chaque exécution.

    Streamlit oublie la valeur d'un widget dès qu'on quitte sa page. La réaffecter la conserve.
    """
    st.session_state.setdefault("version", 0)
    for key in list(st.session_state):
        if str(key).startswith(_PERSISTENT):
            st.session_state[key] = st.session_state[key]


def keep(key: str, default: Any) -> str:
    """Clé d'un widget persistant, initialisée à sa valeur par défaut.

    Passer la valeur au widget lui-même déclenche un avertissement de Streamlit dès que la
    session en contient déjà une.
    """
    st.session_state.setdefault(key, default)
    return key


def enter_page(page: str) -> None:
    """À l'arrivée sur une page, fige les rôles choisis comme point de départ de son tableau.

    Le faire à chaque exécution remettrait le tableau à zéro à chaque modification.
    """
    if st.session_state.get("page") != page:
        st.session_state["page"] = page
        for key in ("supervised", "unsupervised"):
            st.session_state[f"base_kinds_{key}"] = st.session_state.get(f"cfg_kinds_{key}", {})


def dataset() -> Data | None:
    return st.session_state.get("data")


def load(df: pd.DataFrame, name: str) -> None:
    """Remplace les données et oublie tout ce qui en dépendait."""
    for key in list(st.session_state):
        if str(key).startswith((_PERSISTENT, "result_", "editor_", "base_kinds_")):
            del st.session_state[key]
    st.session_state["version"] += 1
    kinds = {str(c): suggest_kind(df[c]).kind for c in df.columns}
    st.session_state["data"] = Data(df, name, st.session_state["version"], kinds=dict(kinds))


def require_data() -> Data:
    """Données chargées, ou invitation à en charger et arrêt de la page."""
    data = dataset()
    if data is None:
        st.info("Commencez par importer un fichier.")
        st.page_link("views/data.py", label="Importer des données", icon=":material/upload_file:")
        st.stop()
    return data


@contextmanager
def user_errors() -> Iterator[None]:
    """Affiche les erreurs que l'utilisateur peut corriger ; laisse passer les bugs."""
    try:
        yield
    except NovaError as exc:
        st.error(str(exc), icon=":material/error:")
        st.stop()
    except ValidationError as exc:
        for error in exc.errors():
            st.error(error["msg"].removeprefix("Value error, "), icon=":material/error:")
        st.stop()


def memo(result_key: str, name: str, compute: Callable[[], Any], message: str) -> Any:
    """Calcule une fois un élément dérivé d'un résultat, et le garde avec ce résultat."""
    cache = st.session_state.setdefault(f"{result_key}_cache", {})
    if name not in cache:
        with st.spinner(message), user_errors():
            cache[name] = compute()
    return cache[name]


def store_result(key: str, value: Any) -> None:
    st.session_state[key] = value
    st.session_state[f"{key}_cache"] = {}


def progress_bar(message: str) -> tuple[Any, Callable[[float, str], None]]:
    bar = st.progress(0.0, text=message)
    return bar, lambda fraction, text: bar.progress(fraction, text=text)


def show_warnings(warnings: list[str]) -> None:
    for warning in warnings:
        st.warning(warning, icon=":material/warning:")


def chart(figure: Any, key: str) -> None:
    st.plotly_chart(figure, key=key, theme=None, config={"displaylogo": False})


def table(frame: pd.DataFrame, **options: Any) -> None:
    st.dataframe(frame, hide_index=True, **options)


# --- Rôles et prétraitement ---------------------------------------------------------------


def roles_editor(data: Data, reserved: dict[str, str | None], key: str) -> ColumnRoles:
    """Tableau où l'utilisateur corrige le rôle de chaque colonne.

    Args:
        reserved: rôle (target, group, time) -> colonne qui ne peut donc pas être une variable.
    """
    taken = {c for c in reserved.values() if c is not None}
    base = data.kinds | st.session_state.get(f"base_kinds_{key}", {})
    columns = [str(c) for c in data.df.columns if c not in taken]
    frame = pd.DataFrame(
        {
            "Variable": columns,
            "Rôle": [KINDS[base[c]] for c in columns],
            "Exemples": [", ".join(map(str, data.df[c].dropna().unique()[:3])) for c in columns],
            "Manquants": [100 * data.df[c].isna().mean() for c in columns],
        }
    )
    edited = st.data_editor(
        frame,
        key=f"editor_{key}_{data.version}_{'_'.join(sorted(taken))}",
        hide_index=True,
        disabled=["Variable", "Exemples", "Manquants"],
        height=min(420, 38 + 35 * len(frame)),
        column_config={
            "Rôle": st.column_config.SelectboxColumn(options=list(KINDS.values()), required=True),
            "Manquants": st.column_config.NumberColumn(format="%.1f %%"),
        },
    )
    kinds = {v: _BY_LABEL[r] for v, r in zip(edited["Variable"], edited["Rôle"], strict=True)}
    # Une autre page doit partir de ces choix ; celle-ci garde son tableau tel qu'il est.
    st.session_state[f"cfg_kinds_{key}"] = kinds

    ordinal = {}
    for column in [c for c, k in kinds.items() if k == "ordinal"]:
        levels = sorted(as_text(data.df[column]).dropna().unique())
        order = st.multiselect(
            f"Ordre de « {column} », de la plus basse modalité à la plus haute",
            levels,
            key=f"cfg_order_{column}",
            help="Cliquez les modalités dans l'ordre voulu.",
        )
        if set(order) != set(levels):
            st.info(f"Il reste {len(levels) - len(order)} modalités à classer pour « {column} ».")
        ordinal[column] = order
    with user_errors():
        return ColumnRoles(
            **reserved,
            numeric=[c for c, k in kinds.items() if k == "numeric"],
            nominal=[c for c, k in kinds.items() if k == "nominal"],
            date=[c for c, k in kinds.items() if k == "date"],
            ordinal=ordinal,
        )
    raise AssertionError("inaccessible")


def preprocessing_form(roles: ColumnRoles, supervised: bool, key: str) -> PreprocessConfig:
    """Réglages du prétraitement."""
    prefix = f"cfg_{key}_"
    left, right = st.columns(2)
    options: dict[str, Any] = {}
    options["numeric_imputation"] = left.selectbox(
        "Valeurs manquantes numériques",
        ["median", "mean", "knn", "iterative"],
        format_func={
            "median": "Médiane",
            "mean": "Moyenne",
            "knn": "Plus proches voisins",
            "iterative": "Régression sur les autres variables",
        }.get,
        key=prefix + "imputation",
    )
    options["missing_indicator"] = left.checkbox(
        "Signaler au modèle les valeurs imputées",
        key=keep(prefix + "indicator", supervised),
        help="L'absence d'une valeur est souvent une information en soi.",
    )
    options["winsorize"] = right.selectbox(
        "Valeurs extrêmes",
        ["none", "iqr", "quantile"],
        format_func={
            "none": "Ne rien faire",
            "iqr": "Borner au-delà de 3 écarts interquartiles",
            "quantile": "Borner aux 1er et 99e centiles",
        }.get,
        key=prefix + "winsorize",
        help="Les modèles à base d'arbres n'en ont pas besoin.",
    )
    options["scaling"] = right.selectbox(
        "Mise à l'échelle",
        ["auto", "none", "standard", "minmax", "robust", "quantile"]
        if supervised
        else ["auto", "standard", "minmax", "robust", "quantile"],
        format_func={
            "auto": "Automatique, selon le modèle" if supervised else "Standard (défaut)",
            "none": "Aucune",
            "standard": "Standard (moyenne 0, écart-type 1)",
            "minmax": "Entre 0 et 1",
            "robust": "Robuste (médiane et quartiles)",
            "quantile": "Rangs",
        }.get,
        key=prefix + "scaling",
    )
    if supervised and roles.nominal:
        options["nominal_encoding"] = left.selectbox(
            "Variables catégorielles",
            ["onehot", "target"],
            format_func={
                "onehot": "Une colonne par modalité",
                "target": "Moyenne de la cible (beaucoup de modalités)",
            }.get,
            key=prefix + "encoding",
        )
    if roles.numeric:
        with st.expander("Transformer des variables numériques"):
            names = {
                "log": "Logarithme (> 0)",
                "log1p": "log(1 + x)",
                "sqrt": "Racine carrée",
                "box-cox": "Box-Cox (> 0)",
                "yeo-johnson": "Yeo-Johnson",
            }
            transforms: dict[str, str] = {}
            for name, label in names.items():
                free = [c for c in roles.numeric if c not in transforms]
                state_key = f"{prefix}transform_{name}"
                kept = [c for c in st.session_state.get(state_key, []) if c in free]
                st.session_state[state_key] = kept
                transforms |= dict.fromkeys(st.multiselect(label, free, key=state_key), name)
            options["transforms"] = transforms
    if supervised:
        if left.checkbox("Écarter les variables redondantes", key=prefix + "redundancy"):
            options["redundancy_threshold"] = left.slider(
                "Seuil d'association", 0.5, 1.0, step=0.01, key=keep(prefix + "threshold", 0.9),
                help="Corrélation de Spearman ou V de Cramér. La variable la plus informative "
                "sur la cible est conservée.",
            )  # fmt: skip
        if right.checkbox("Réduire les numériques par ACP", key=prefix + "pca"):
            options["pca_variance"] = right.slider(
                "Variance conservée", 0.5, 0.99, step=0.01, key=keep(prefix + "variance", 0.95),
                help="Au prix de l'interprétation : les variables d'origine disparaissent.",
            )  # fmt: skip
    with user_errors():
        return PreprocessConfig(**options)
    raise AssertionError("inaccessible")


# --- Exemples et téléchargements ----------------------------------------------------------


def examples() -> dict[str, Callable[[], pd.DataFrame]]:
    """Jeux de données livrés avec scikit-learn, disponibles hors ligne."""
    from sklearn import datasets

    def tumors() -> pd.DataFrame:
        raw = datasets.load_breast_cancer(as_frame=True)
        diagnosis = raw.target.map({0: "maligne", 1: "bénigne"})
        return raw.data.assign(diagnostic=diagnosis)

    return {
        "Diabète (régression, 442 patients)": lambda: datasets.load_diabetes(
            as_frame=True, scaled=False
        ).frame.rename(columns={"target": "progression"}),
        "Tumeurs (classification, 569 patientes)": tumors,
        "Vins (clustering, 178 vins)": lambda: datasets.load_wine(as_frame=True).data,
    }


def download(label: str, data: Any, name: str, mime: str, help: str | None = None) -> None:
    """Bouton de téléchargement. Une fonction passée en `data` n'est appelée qu'au clic."""
    st.download_button(
        label, data, name, mime, help=help, icon=":material/download:", on_click="ignore"
    )


def stem(name: str) -> str:
    return Path(name).stem
