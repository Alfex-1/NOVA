import numpy as np
import pandas as pd
import pytest

from nova.config import ColumnRoles
from nova.profiling import find_alerts, suggest_kind, suggest_task
from nova.recommend import recommend
from nova.supervised import run_experiment
from nova.supervised.diagnostics import (
    adversarial_auc,
    benjamini_hochberg,
    bias_variance,
    calibration_table,
    drift_table,
    learning_curve,
    threshold_table,
)
from nova.supervised.evaluation import predict
from nova.supervised.explain import linear_coefficients, permutation_table, shap_table


@pytest.fixture(scope="module", params=["linear", "knn", "random_forest", "lightgbm", "xgboost"])
def fitted(request, df, make_config):
    return run_experiment(df, make_config(models=[request.param], nested=False, n_trials=1))


@pytest.fixture(scope="module")
def linear(df, make_config):
    return run_experiment(df, make_config(nested=False, n_trials=1))


def test_shap_contributions_add_up_to_the_prediction(fitted):
    explained = shap_table(fitted, max_rows=15)
    output, _ = predict(fitted.pipeline, explained.data)
    total = explained.base + explained.values.sum(axis=1)
    np.testing.assert_allclose(total, output, atol=1)
    assert set(explained.values.columns) == {"age", "revenu", "bruit", "ville"}


def test_bias_plus_variance_is_the_loss(linear):
    """Régression : l'ancienne version jugeait « problème majeur » un modèle à R² de 0,96."""
    out = bias_variance(linear, n_rounds=10)
    assert out.bias + out.variance == pytest.approx(out.loss)
    assert out.variance < 0.2 * out.loss
    assert out.loss < out.reference_loss
    assert "sain" in out.verdict


def test_unstable_model_is_detected(df, make_config):
    result = run_experiment(df, make_config(models=["knn"], nested=False, n_trials=1))
    result.results["knn"].params = {"n_neighbors": 1, "weights": "uniform", "p": 2}
    assert "instabilité" in bias_variance(result, n_rounds=10).verdict


def test_permutation_ranks_signal_above_noise(linear):
    table = permutation_table(linear).set_index("variable")["importance"]
    assert table["age"] > 10 * abs(table["bruit"])
    assert table["ville"] > 0


def test_linear_coefficients(linear):
    table = linear_coefficients(linear).set_index("variable")["coefficient"]
    assert table["num__age"] > 0
    assert table["nom__ville_Paris"] > 0


def test_learning_curve_grows(linear):
    curve = learning_curve(linear, fractions=(0.2, 1.0))
    assert curve["n"].is_monotonic_increasing
    assert curve["valid"].iloc[-1] < curve["valid"].iloc[0]


def test_calibration_and_threshold():
    rng = np.random.default_rng(0)
    proba = rng.random(5000)
    y = (rng.random(5000) < proba).astype(int)
    table = calibration_table(y, proba)
    assert (table["predicted"] - table["observed"]).abs().max() < 0.06
    curve = threshold_table(y, proba)
    assert curve["recall"].is_monotonic_decreasing


def test_drift_has_few_false_alarms_and_sees_a_real_shift():
    rng = np.random.default_rng(0)
    names = [f"x{i}" for i in range(40)]
    a = pd.DataFrame(rng.normal(size=(800, 40)), columns=names)
    b = pd.DataFrame(rng.normal(size=(300, 40)), columns=names)
    roles = ColumnRoles(numeric=names)
    assert not drift_table(a, b, roles)["drift"].any()
    b["x7"] += 1
    found = drift_table(a, b, roles)
    assert found.loc[found["drift"], "variable"].tolist() == ["x7"]


def test_benjamini_hochberg_known_example():
    adjusted = benjamini_hochberg(np.array([0.01, 0.02, 0.03, 0.5]))
    np.testing.assert_allclose(adjusted, [0.04, 0.04, 0.04, 0.5])


def test_adversarial_auc_near_half_on_random_split(linear):
    assert 0.3 < adversarial_auc(linear) < 0.7


def test_leaking_variable_is_critical(df):
    leaking = df.assign(prix_ttc=df["prix"] * 1.2)
    roles = ColumnRoles(target="prix", numeric=["age", "prix_ttc"])
    alerts = find_alerts(leaking, roles, "regression")
    assert next(a.message for a in alerts if a.level == "critique").startswith("« prix_ttc »")
    assert not [
        a
        for a in find_alerts(df, ColumnRoles(target="prix", numeric=["age"]), "regression")
        if a.level == "critique"
    ]


def test_role_and_task_suggestions(df):
    kinds = {c: suggest_kind(df[c]).kind for c in df}
    assert kinds["age"] == "numeric"
    assert kinds["ville"] == "nominal"
    assert kinds["date"] == "date"
    assert suggest_kind(pd.Series(range(100), name="n")).kind == "ignored"
    assert suggest_task(df["prix"]) == "regression"
    assert suggest_task(df["achat"]) == "classification"


def test_recommendation_adapts_to_size():
    assert recommend(300, "regression").nested
    assert not recommend(500_000, "regression").nested
    assert recommend(5000, "classification", rare_class=10).outer_folds == 2
