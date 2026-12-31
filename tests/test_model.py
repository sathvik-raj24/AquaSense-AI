
import numpy as np
import pandas as pd
import pytest

from src.model import (
    FEATURE_NAMES,
    load_data,
    train_models,
    get_feature_defaults
)


@pytest.fixture(scope="module")
def dataset():
    """Load the original training and testing datasets."""
    return load_data()


@pytest.fixture(scope="module")
def trained_results(dataset):
    """Train all models once for the test module."""
    train_df, test_df = dataset
    return train_models(train_df, test_df)


def test_feature_count():
    """The project must use exactly 11 input features."""
    assert len(FEATURE_NAMES) == 11


def test_dataset_loading(dataset):
    """Check dataset dimensions and required columns."""
    train_df, test_df = dataset

    assert isinstance(train_df, pd.DataFrame)
    assert isinstance(test_df, pd.DataFrame)

    assert train_df.shape == (15651, 12)
    assert test_df.shape == (10434, 12)

    assert list(train_df.columns) == FEATURE_NAMES + ["target"]
    assert list(test_df.columns) == FEATURE_NAMES + ["target"]


def test_dataset_missing_values(dataset):
    """Check that the loaded dataset has no missing values."""
    train_df, test_df = dataset

    assert not train_df.isnull().values.any()
    assert not test_df.isnull().values.any()


def test_feature_defaults(dataset):
    """Check that default input values are valid."""
    train_df, _ = dataset

    defaults = get_feature_defaults(train_df)

    assert len(defaults) == 11

    for feature in FEATURE_NAMES:
        assert feature in defaults
        assert np.isfinite(defaults[feature])


def test_all_models_train(trained_results):
    """Check that all four models train successfully."""
    expected_models = {
        "Ridge Regression",
        "Random Forest",
        "Extra Trees",
        "Gradient Boosting"
    }

    assert set(trained_results.keys()) == expected_models


def test_model_metrics(trained_results):
    """Check that model evaluation metrics are valid."""
    for name, result in trained_results.items():

        assert np.isfinite(result["mae"])
        assert np.isfinite(result["rmse"])
        assert np.isfinite(result["r2"])

        assert result["mae"] >= 0
        assert result["rmse"] >= 0

        assert result["pipeline"] is not None


def test_prediction_output(dataset, trained_results):
    """Check that the best model returns a valid prediction."""
    train_df, _ = dataset

    best_name = min(
        trained_results,
        key=lambda name: trained_results[name]["mae"]
    )

    model = trained_results[best_name]["pipeline"]

    sample = train_df[FEATURE_NAMES].iloc[:5]

    predictions = model.predict(sample)

    assert len(predictions) == 5
    assert np.isfinite(predictions).all()


def test_missing_input_handling(dataset, trained_results):
    """Check that the trained pipeline handles a missing feature."""
    train_df, _ = dataset

    best_name = min(
        trained_results,
        key=lambda name: trained_results[name]["mae"]
    )

    model = trained_results[best_name]["pipeline"]

    sample = train_df[FEATURE_NAMES].iloc[:1].copy()

    sample.iloc[0, 0] = np.nan

    prediction = model.predict(sample)

    assert len(prediction) == 1
    assert np.isfinite(prediction).all()
