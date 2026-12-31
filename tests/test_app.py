"""Parcours complets de l'application, sans navigateur."""

import sys
from pathlib import Path

import pytest

testing = pytest.importorskip("streamlit.testing.v1")

APP = Path(__file__).parent.parent / "app"
PAGES = [
    "home",
    "data",
    "explore",
    "supervised_setup",
    "supervised_results",
    "supervised_predict",
    "clustering",
    "reduction",
    "anomalies",
]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.syspath_prepend(str(APP))
    sys.modules.pop("state", None)
    return testing.AppTest.from_file(str(APP / "main.py"), default_timeout=120).run()


def check(app):
    assert not app.exception, app.exception[0].message
    assert not app.error, app.error[0].value
    assert not [w.value for w in app.warning if "Session State" in w.value]
    return app


def click(app, label):
    return check(next(b for b in app.button if b.label == label).click().run())


def go(app, page):
    return check(app.switch_page(f"views/{page}.py").run())


def load(app, prefix):
    go(app, "data")
    box = next(s for s in app.selectbox if s.label == "Ou un exemple")
    box.select(next(o for o in box.options if o.startswith(prefix))).run()
    return click(app, "Charger l'exemple")


def test_every_page_opens_without_data(app):
    for page in PAGES:
        go(app, page)


@pytest.mark.parametrize("example", ["Diabète", "Tumeurs"])
def test_supervised_journey(app, example):
    load(app, example)
    go(app, "explore")
    go(app, "supervised_setup")
    app.multiselect(
        key=next(k.key for k in app.multiselect if k.label == "Modèles à comparer")
    ).set_value(["linear"])
    for label, value in (
        ("Essais par optimisation", 1),
        ("Plis d'évaluation", 2),
        ("Plis d'optimisation", 2),
    ):
        next(n for n in app.number_input if n.label == label).set_value(value)
    next(t for t in app.toggle if "imbriquée" in t.label).set_value(False)
    check(app.run())
    click(app, "Lancer")
    assert app.title[0].value == "Résultats"
    for view in ("Erreurs", "Diagnostics", "Interprétation", "Dérive", "Exporter"):
        next(v for v in app.segmented_control if v.label == "Vue").set_value(view)
        check(app.run())
    click(app, "Préparer le rapport")
    click(app, "Préparer le modèle")
    go(app, "supervised_predict")


def test_unsupervised_journey(app):
    load(app, "Vins")
    go(app, "clustering")
    app.multiselect(key="cfg_clu_algorithms").set_value(["kmeans"])
    app.slider(key="cfg_clu_k").set_value((2, 3))
    check(app.run())
    click(app, "Chercher")
    assert any(m.label == "Groupes" and m.value == "3" for m in app.metric)
    go(app, "reduction")
    click(app, "Calculer l'ACP")
    go(app, "anomalies")
    click(app, "Analyser")


def test_choices_survive_a_page_change(app):
    load(app, "Diabète")
    go(app, "supervised_setup")
    app.selectbox(key="cfg_sup_winsorize").select("iqr").run()
    go(app, "home")
    go(app, "supervised_setup")
    assert app.selectbox(key="cfg_sup_winsorize").value == "iqr"
