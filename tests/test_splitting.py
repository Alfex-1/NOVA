import numpy as np
import pytest

from nova.errors import NovaError
from nova.supervised.data import prepare_dataset
from nova.supervised.splitting import holdout_indices, make_folds


@pytest.mark.parametrize("strategy", ["random", "stratified", "group", "time"])
@pytest.mark.parametrize("classification", [True, False])
def test_no_row_and_no_group_on_both_sides(strategy, classification):
    if strategy == "stratified" and not classification:
        pytest.skip("stratification réservée à la classification")
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    groups = np.repeat(np.arange(100), 4).astype(str) if strategy == "group" else None
    pairs = [holdout_indices(y, strategy, 0.2, classification, groups)]
    pairs += make_folds(y, strategy, 4, classification, groups)
    for train, test in pairs:
        assert not set(train) & set(test)
        if groups is not None:
            assert not set(groups[train]) & set(groups[test])
        if strategy == "time":
            assert train.max() < test.min()


def test_groups_straddling_the_time_cut_are_removed():
    y, groups = np.arange(100.0), np.repeat(np.arange(4), 25).astype(str)
    train, test = holdout_indices(y, "time", 0.3, False, groups)
    assert not set(groups[train]) & set(groups[test])


def test_rare_class_gives_a_clear_error():
    y = np.array([0] * 100 + [1] * 3)
    with pytest.raises(NovaError, match="plus rare"):
        make_folds(y, "stratified", 5, True)


def test_train_and_test_never_share_rows(df, make_config):
    """Régression : l'ancienne version remettait tout le fichier dans l'entraînement."""
    doubled = df.iloc[np.r_[0 : len(df), 0:50]]
    data = prepare_dataset(doubled, make_config())
    assert len(data.y_train) + len(data.y_test) == len(df)
    rows = lambda X: set(map(tuple, X[["revenu", "bruit"]].to_numpy()))  # noqa: E731
    assert not rows(data.X_train) & rows(data.X_test)
    assert any("double" in note for note in data.notes)


def test_external_test_rows_are_removed_from_training(df, make_config):
    data = prepare_dataset(df, make_config(), df.iloc[:60])
    assert len(data.y_train) == len(df) - 60
    assert len(data.y_test) == 60


def test_time_split_sorts_first(df, make_config):
    shuffled = df.sample(frac=1, random_state=0)
    data = prepare_dataset(shuffled, make_config(time="date"))
    assert df.loc[data.X_train.index, "date"].max() < df.loc[data.X_test.index, "date"].min()


def test_positive_class_is_coded_one(df, make_config):
    data = prepare_dataset(df, make_config("achat", positive_class="non"))
    assert data.classes == ["oui", "non"]
