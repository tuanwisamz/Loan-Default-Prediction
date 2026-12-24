"""Tests for src/data.py: load, clean and split."""
from config import TARGET
from data import clean_data, split_data


def test_load_data_has_all_rows_and_columns(raw_df):
    assert raw_df.shape == (1000, 17)
    assert set(raw_df[TARGET]) == {"no", "yes"}


def test_clean_data_renames_merges_and_drops(raw_df):
    cleaned = clean_data(raw_df.copy())

    assert "checking_balance" in cleaned.columns
    assert "Attribute1" not in cleaned.columns
    assert "age" not in cleaned.columns
    assert "car0" not in set(cleaned["purpose"])
    # The 12 car0 rows are now car rows, so no rows are lost
    assert (cleaned["purpose"] == "car").sum() == (raw_df["purpose"].isin(["car", "car0"])).sum()
    assert len(cleaned) == len(raw_df)


def test_clean_data_does_not_change_its_input(raw_df):
    before = raw_df.copy()
    clean_data(before)
    assert before.equals(raw_df)


def test_clean_data_works_without_age(raw_df):
    """New customer files may have no age column."""
    cleaned = clean_data(raw_df.drop(columns="age"))
    assert "age" not in cleaned.columns
    assert len(cleaned.columns) == 16  # The 15 inputs plus the target


def test_split_is_80_20_stratified_with_no_shared_rows(clean_df):
    X_train, X_test, y_train, y_test = split_data(clean_df)

    assert len(X_train) == 800 and len(X_test) == 200
    assert TARGET not in X_train.columns
    # Stratified: both parts keep the 30% "yes" rate
    assert (y_train == "yes").mean() == 0.30
    assert (y_test == "yes").mean() == 0.30
    # No row is in both parts
    assert set(X_train.index).isdisjoint(X_test.index)
