"""Tests for src/features.py: the column lists and the preprocessing pipeline."""
from sklearn.dummy import DummyClassifier

from config import TARGET
from features import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS, build_pipeline


def test_column_lists_cover_exactly_the_15_inputs(clean_df):
    inputs = set(clean_df.columns) - {TARGET}
    assert len(NUMERIC_COLUMNS) + len(CATEGORICAL_COLUMNS) == 15
    assert set(NUMERIC_COLUMNS) | set(CATEGORICAL_COLUMNS) == inputs
    assert set(NUMERIC_COLUMNS).isdisjoint(CATEGORICAL_COLUMNS)


def test_pipeline_accepts_an_unknown_text_value(clean_df):
    """handle_unknown="ignore": a value never seen in training must not crash the pipeline."""
    X = clean_df.drop(columns=TARGET)
    pipeline = build_pipeline(DummyClassifier()).fit(X, clean_df[TARGET])

    new_row = X.head(1).copy()
    new_row["housing"] = "castle"
    assert pipeline.predict_proba(new_row).shape == (1, 2)
