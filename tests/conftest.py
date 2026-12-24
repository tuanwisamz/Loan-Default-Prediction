"""Shared test data. pytest loads this file before the tests and passes these fixtures to any test that names them."""
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from config import EXAMPLE_CUSTOMERS_PATH, RANDOM_STATE, TARGET
from data import clean_data, load_data
from features import build_pipeline
from models import make_bundle


@pytest.fixture(scope="session")
def raw_df():
    """The raw data, read once for all tests. Tests must not change it: use .copy() first."""
    return load_data()


@pytest.fixture(scope="session")
def clean_df(raw_df):
    """The cleaned data, made once for all tests."""
    return clean_data(raw_df.copy())


@pytest.fixture(scope="session")
def small_bundle(clean_df):
    """A small, fast model bundle built the same way as train.py's, without the slow grid search.

    The tests check that predict.py works, not how accurate the model is, so 30 trees are enough.
    """
    X = clean_df.drop(columns=TARGET)
    y = clean_df[TARGET]
    forest = RandomForestClassifier(n_estimators=30, min_samples_leaf=5, class_weight="balanced",
                                    random_state=RANDOM_STATE)
    pipeline = build_pipeline(forest).fit(X, y)
    return make_bundle(pipeline, X, threshold=0.5, model_name="test_forest", best_params={})


@pytest.fixture
def example_customers():
    """A fresh copy of dataset/new/example_customers.csv for each test, so tests can change it freely."""
    return pd.read_csv(EXAMPLE_CUSTOMERS_PATH)
