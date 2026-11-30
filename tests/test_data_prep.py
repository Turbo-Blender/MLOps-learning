import pandas as pd
import pytest
from sklearn.datasets import load_iris

from data_prep import load_data, split_data


@pytest.fixture
def df():
    return load_iris(as_frame=True).frame


def test_split_sizes(df):
    _, X_test, _, y_test = split_data(df, test_size=0.2, seed=42)
    assert len(X_test) == pytest.approx(len(df) * 0.2, abs=1)
    assert len(X_test) == len(y_test)


def test_split_sum_equals_total(df):
    X_train, X_test, y_train, y_test = split_data(df, test_size=0.2, seed=42)
    assert len(X_train) + len(X_test) == len(df)
    assert len(y_train) + len(y_test) == len(df)


def test_split_removes_target_from_features(df):
    X_train, X_test, _, _ = split_data(df, test_size=0.2, seed=42)
    assert "target" not in X_train.columns
    assert "target" not in X_test.columns


def test_split_is_reproducible(df):
    a = split_data(df, test_size=0.2, seed=42)[1]
    b = split_data(df, test_size=0.2, seed=42)[1]
    pd.testing.assert_frame_equal(a, b)


def test_split_empty_dataframe_raises():
    with pytest.raises(ValueError):
        split_data(pd.DataFrame(columns=["a", "target"]), test_size=0.2, seed=42)


def test_split_missing_target_raises(df):
    with pytest.raises(KeyError):
        split_data(df.drop(columns="target"), test_size=0.2, seed=42)


@pytest.mark.parametrize("test_size", [0, 1, -0.1, 1.5])
def test_split_invalid_test_size_raises(df, test_size):
    with pytest.raises(ValueError):
        split_data(df, test_size=test_size, seed=42)


def test_load_data_returns_dataframe(df, tmp_path):
    path = tmp_path / "iris.csv"
    df.to_csv(path, index=False)
    loaded = load_data(path)
    assert isinstance(loaded, pd.DataFrame)
    assert loaded.shape == df.shape


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "brak.csv")
