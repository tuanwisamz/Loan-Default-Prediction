"""Tests for src/predict.py: the input checks, the predictions and the command-line script."""
import sys

import pandas as pd
import pytest

import predict
from config import TARGET
from models import save_model
from predict import check_input, predict_customers


# ---- Input checks ----

def test_example_file_has_no_errors_or_warnings(example_customers, small_bundle):
    errors, warnings = check_input(example_customers, small_bundle)
    assert errors == []
    assert warnings == []


def test_raw_data_format_is_accepted(raw_df, small_bundle):
    """Rows in the raw credit.csv format (Attribute1, age, default) pass the checks."""
    errors, _ = check_input(raw_df.head(20).copy(), small_bundle)
    assert errors == []


def test_missing_column_is_an_error(example_customers, small_bundle):
    errors, _ = check_input(example_customers.drop(columns="housing"), small_bundle)
    assert len(errors) == 1
    assert "housing" in errors[0]


def test_empty_file_is_an_error(example_customers, small_bundle):
    errors, _ = check_input(example_customers.head(0), small_bundle)
    assert errors and "no customer rows" in errors[0]


def test_blank_cell_is_an_error_with_its_line_number(example_customers, small_bundle):
    example_customers.loc[1, "job"] = None  # The second customer, on line 3 of the file (line 1 is the header)
    errors, _ = check_input(example_customers, small_bundle)
    assert errors == ["Blank 'job' on line(s) 3"]


def test_text_in_a_numeric_column_is_an_error(example_customers, small_bundle):
    example_customers["amount"] = example_customers["amount"].astype(object)
    example_customers.loc[2, "amount"] = "abc"
    errors, _ = check_input(example_customers, small_bundle)
    assert len(errors) == 1
    assert "'amount' must be a number" in errors[0] and "line(s) 4" in errors[0]


def test_unknown_text_value_is_only_a_warning(example_customers, small_bundle):
    example_customers.loc[0, "housing"] = "Own"  # Wrong case: the model only knows "own"
    errors, warnings = check_input(example_customers, small_bundle)
    assert errors == []
    assert len(warnings) == 1
    assert "'Own'" in warnings[0] and "line(s) 2" in warnings[0]


def test_number_outside_the_training_range_is_only_a_warning(example_customers, small_bundle):
    example_customers.loc[0, "amount"] = 25000  # The training data goes up to 18,424
    errors, warnings = check_input(example_customers, small_bundle)
    assert errors == []
    assert len(warnings) == 1
    assert "'amount' is outside the training range 250-18424" in warnings[0]


# ---- Predictions ----

def test_predictions_have_chances_and_matching_yes_no(example_customers, small_bundle):
    results = predict_customers(example_customers, small_bundle)

    assert len(results) == len(example_customers)
    assert results["customer_id"].tolist() == example_customers["customer_id"].tolist()  # Extra columns are kept
    assert results["default_chance"].between(0, 1).all()
    expected = results["default_chance"] >= small_bundle["threshold"]
    # default_chance is rounded to 3 decimals, so a chance just below the threshold can round up to it: skip that edge
    at_edge = (results["default_chance"] - small_bundle["threshold"]).abs() < 0.001
    assert ((results["prediction"] == "yes") == expected)[~at_edge].all()


def test_predictions_do_not_change_the_input(example_customers, small_bundle):
    before = example_customers.copy()
    predict_customers(example_customers, small_bundle)
    assert example_customers.equals(before)


def test_attribute1_gives_the_same_prediction_as_checking_balance(example_customers, small_bundle):
    renamed = example_customers.rename(columns={"checking_balance": "Attribute1"})
    original = predict_customers(example_customers, small_bundle)["default_chance"]
    from_raw_name = predict_customers(renamed, small_bundle)["default_chance"]
    assert original.equals(from_raw_name)


def test_age_and_default_columns_do_not_change_the_prediction(raw_df, small_bundle):
    rows = raw_df.head(10).copy()
    with_extra = predict_customers(rows, small_bundle)["default_chance"]
    without_extra = predict_customers(rows.drop(columns=["age", TARGET]), small_bundle)["default_chance"]
    assert with_extra.equals(without_extra)


# ---- The command-line script ----

def test_script_writes_the_output_csv(small_bundle, tmp_path, monkeypatch, capsys):
    model_path = tmp_path / "model.joblib"
    output_path = tmp_path / "predictions.csv"
    save_model(small_bundle, model_path)
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)  # Use the test model, not models/final_model.joblib
    monkeypatch.setattr(sys, "argv", ["predict.py", "--output", str(output_path)])

    predict.main()

    saved = pd.read_csv(output_path)
    assert len(saved) == 5
    assert {"customer_id", "default_chance", "prediction"} <= set(saved.columns)
    assert "Flagged" in capsys.readouterr().out


def test_script_stops_on_errors_without_writing(small_bundle, example_customers, tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    bad_input = tmp_path / "bad.csv"
    output_path = tmp_path / "predictions.csv"
    save_model(small_bundle, model_path)
    example_customers.drop(columns="housing").to_csv(bad_input, index=False)
    monkeypatch.setattr(predict, "MODEL_PATH", model_path)
    monkeypatch.setattr(sys, "argv", ["predict.py", str(bad_input), "--output", str(output_path)])

    with pytest.raises(SystemExit):
        predict.main()
    assert not output_path.exists()
