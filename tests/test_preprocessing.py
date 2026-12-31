import pickle

import numpy as np
import pandas as pd
import pytest

from nova.association import cramers_v
from nova.config import ColumnRoles, PreprocessConfig
from nova.errors import NovaError
from nova.preprocessing import build_preprocessor, feature_origins, harmonize
from nova.transformers import ColumnTransforms, RedundancyFilter, Winsorizer

ROLES = ColumnRoles(
    numeric=["age", "revenu"], nominal=["ville"], ordinal={"taille": ["S", "M", "L"]}, date=["jour"]
)


@pytest.fixture
def raw():
    rng = np.random.default_rng(1)
    n = 120
    return pd.DataFrame(
        {
            "age": np.where(rng.random(n) < 0.2, np.nan, rng.normal(40, 10, n)),
            "revenu": rng.lognormal(10, 1, n),
            "ville": rng.choice(["Paris", "Lyon", None], n),
            "taille": rng.choice(["S", "M", "L"], n),
            "jour": pd.date_range("2024-01-01", periods=n).astype(str),
        }
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"numeric_imputation": "knn", "winsorize": "iqr"},
        {"numeric_imputation": "iterative", "scaling": "robust"},
        {"nominal_encoding": "target", "scaling": "quantile"},
        {"transforms": {"revenu": "box-cox", "age": "yeo-johnson"}, "redundancy_threshold": 0.9},
        {"pca_variance": 0.9, "missing_indicator": False},
    ],
)
def test_every_option_gives_complete_finite_output(raw, options):
    X, y = harmonize(raw, ROLES), np.arange(len(raw)) % 2
    prep = build_preprocessor(ROLES, PreprocessConfig(**options), "classification", True)
    prep.fit_transform(X, y)
    out = pickle.loads(pickle.dumps(prep)).transform(X)
    assert np.isfinite(out.to_numpy()).all()
    assert len(out) == len(X)


def test_statistics_come_from_training_rows_only(raw):
    X = harmonize(raw, ROLES)
    train, test = X.iloc[:80], X.iloc[80:].copy()
    config = PreprocessConfig(scaling="standard")
    reference = build_preprocessor(ROLES, config, "regression", True).fit(train).transform(train)
    test["revenu"] *= 1e6
    fitted = build_preprocessor(ROLES, config, "regression", True).fit(train)
    fitted.transform(test)
    pd.testing.assert_frame_equal(fitted.transform(train), reference)
    assert abs(reference["num__revenu"].mean()) < 1e-9


def test_unknown_category_does_not_crash(raw):
    X = harmonize(raw, ROLES)
    prep = build_preprocessor(ROLES, PreprocessConfig(), "regression", True).fit(X)
    new = X.head(1).assign(ville="Tokyo")
    assert np.isfinite(prep.transform(new).to_numpy()).all()


def test_integer_categories_match_after_reading_as_float():
    roles = ColumnRoles(nominal=["code"])
    as_int = harmonize(pd.DataFrame({"code": [1, 2]}), roles)
    as_float = harmonize(pd.DataFrame({"code": [1.0, 2.0, np.nan]}), roles)
    assert as_float["code"].tolist()[:2] == as_int["code"].tolist() == ["1", "2"]


def test_harmonize_rejects_text_in_numeric():
    with pytest.raises(NovaError, match="illisibles"):
        harmonize(pd.DataFrame({"a": ["1", "abc"]}), ColumnRoles(numeric=["a"]))


def test_feature_origins_with_ambiguous_names():
    roles = ColumnRoles(nominal=["a", "a_b"])
    X = pd.DataFrame({"a": list("xyzx"), "a_b": list("uvwu")}, dtype=object)
    prep = build_preprocessor(roles, PreprocessConfig(), "regression", False).fit(X)
    origins = feature_origins(prep)
    assert origins["nom__a_x"] == "a"
    assert origins["nom__a_b_u"] == "a_b"


def test_winsorizer_leaves_ordinary_data_alone():
    X = pd.DataFrame({"a": [*np.linspace(0, 1, 100), 50.0]})
    out = Winsorizer("iqr").fit(X).transform(X)["a"]
    assert out.iloc[-1] < 5
    pd.testing.assert_series_equal(out[:-1], X["a"][:-1])


def test_log_refuses_negative_in_training_but_survives_in_production():
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    fitted = ColumnTransforms({"a": "log"}).fit(X)
    assert fitted.transform(pd.DataFrame({"a": [-5.0]}))["a"].iloc[0] == 0.0
    with pytest.raises(NovaError, match="≤ 0"):
        ColumnTransforms({"a": "log"}).fit(-X)


def test_redundancy_filter_only_drops_true_twins():
    """Chaîne A~B~C où A et C ne sont pas redondantes : A et C doivent survivre à la perte de B."""
    rng = np.random.default_rng(0)
    a, c = rng.normal(size=(2, 2000))
    X = pd.DataFrame({"a": a, "b": a + c, "c": c, "a2": a * 2 + 1})
    fitted = RedundancyFilter(["a", "b", "c", "a2"], [], threshold=0.95).fit(X, a + 0.1 * c)
    assert set(fitted.dropped_) in ({"a"}, {"a2"})
    assert {"b", "c"} <= set(fitted.kept_)


def test_cramers_v_bounds():
    x = pd.Series(list("abc") * 100)
    assert cramers_v(x, x) == pytest.approx(1)
    rng = np.random.default_rng(0)
    assert cramers_v(x, pd.Series(rng.choice(list("uv"), 300))) < 0.15
