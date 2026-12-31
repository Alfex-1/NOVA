import numpy as np
import pandas as pd
import pytest

from nova.supervised import ModelBundle, SupervisedConfig, run_experiment, transformed_frames
from nova.supervised.experiment import BASELINE
from nova.supervised.models import MODELS


@pytest.fixture(scope="module")
def regression(df, make_config):
    return run_experiment(df, make_config(extra_metrics=["r2"]))


@pytest.fixture(scope="module")
def binary(df, make_config):
    config = make_config("achat", positive_class="oui", extra_metrics=["roc_auc"])
    return run_experiment(df, config)


def test_finds_the_signal(regression):
    scores = regression.test_scores.set_index("metric")
    # Le bruit simulé a un écart-type de 500 : aucun modèle honnête ne descend loin dessous.
    assert 420 < scores.loc["rmse", "value"] < 800
    assert regression.selected == "linear"
    baseline = regression.comparison.set_index("name").loc[BASELINE]
    assert baseline["p_value"] < 0.05


def test_oof_predictions_cover_each_training_row_once(regression):
    rows = regression.best.oof_rows
    assert sorted(rows) == list(range(len(regression.data.y_train)))


def test_same_config_same_result(df, regression):
    again = run_experiment(df, regression.config)
    pd.testing.assert_frame_equal(
        again.comparison.drop(columns="seconds"), regression.comparison.drop(columns="seconds")
    )


def test_config_round_trip(regression, tmp_path):
    regression.config.save(tmp_path / "c.json")
    assert SupervisedConfig.load(tmp_path / "c.json") == regression.config


def test_bundle_predicts_original_labels_on_raw_rows(binary, df, tmp_path):
    binary.bundle.save(tmp_path / "m.joblib")
    bundle = ModelBundle.load(tmp_path / "m.joblib")
    new = df.head(5).drop(columns="achat")
    assert set(bundle.predict(new)) <= {"oui", "non"}
    proba = bundle.predict_proba(new)
    assert proba.columns.tolist() == ["non", "oui"]
    np.testing.assert_allclose(proba.sum(axis=1), 1)


def test_pure_noise_is_reported_as_such(make_config):
    rng = np.random.default_rng(3)
    n = 200
    noise = pd.DataFrame(rng.normal(size=(n, 4)), columns=["age", "revenu", "bruit", "prix"])
    noise["ville"] = rng.choice(["a", "b"], n)
    result = run_experiment(noise, make_config())
    assert any("constante" in w for w in result.warnings)


@pytest.mark.parametrize("model", [m for m in MODELS if m != "linear"])
@pytest.mark.parametrize("target", ["prix", "segment"])
def test_every_model_runs(df, make_config, model, target):
    config = make_config(target, models=[model], nested=False, n_trials=1, class_weight="balanced")
    result = run_experiment(df, config)
    table = result.comparison
    assert table["name"].iloc[0] == model, "le modèle doit battre la constante"
    assert any("optimistes" in w for w in result.warnings)


@pytest.mark.parametrize("options", [{"group": "client"}, {"time": "date"}])
def test_dependent_rows(df, make_config, options):
    config = make_config("achat", nested=False, n_trials=1, **options)
    assert np.isfinite(run_experiment(df, config).test_scores[["value", "ci_low"]]).all(axis=None)


@pytest.mark.parametrize("transform", ["log1p", "yeo-johnson"])
def test_target_transform_returns_original_units(df, make_config, transform):
    data = df.assign(prix=np.exp(df["prix"] / 1000) * 100)
    config = make_config(target_transform=transform, nested=False)
    result = run_experiment(data, config)
    assert result.test_scores["value"][0] < data["prix"].std()


def test_transformed_frames_are_fitted_on_train_only(df, make_config):
    train, test = transformed_frames(df, make_config())
    assert abs(train["num__revenu"].mean()) < 1e-9
    assert abs(test["num__revenu"].mean()) > 1e-6
    assert "prix" in train
    assert not train.isna().any(axis=None)
