"""Predict each new customer's chance of defaulting, with the model saved by train.py.

The input is a CSV file with one row per customer. The required columns and allowed values
are listed in README.md (Predicting new customers).

Run from the project folder (run python src/train.py once first, to save the model):
    python src/predict.py                                  # Scores dataset/new/example_customers.csv
    python src/predict.py path/to/customers.csv            # Scores your own file
    python src/predict.py customers.csv --output out.csv   # Saves somewhere other than results/predictions.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

from config import EXAMPLE_CUSTOMERS_PATH, MODEL_PATH, PREDICTIONS_PATH, TARGET
from data import clean_data
from models import load_model


def line_numbers(mask):
    """Turn a True/False mask over the rows into the matching line numbers of the CSV file.

    The header is line 1, so the first customer is line 2 (the same number a spreadsheet shows).
    """
    return ", ".join(str(position + 2) for position in np.flatnonzero(mask))


def check_input(df, bundle):
    """Check a table of new customers before predicting.

    Returns (errors, warnings), two lists of messages. Errors stop the prediction.
    Warnings are printed, but the rows are still scored.
    """
    errors, warnings = [], []
    numeric_columns = bundle["numeric_columns"]
    categorical_columns = bundle["categorical_columns"]

    # 1. Every required column must be there. Attribute1 is the raw data's name for checking_balance.
    present = set(df.columns)
    if "Attribute1" in present:
        present.add("checking_balance")
    missing = [column for column in numeric_columns + categorical_columns if column not in present]
    if missing:
        errors.append("Missing columns: " + ", ".join(missing))
        return errors, warnings  # The other checks need these columns
    if len(df) == 0:
        errors.append("The file has a header but no customer rows.")
        return errors, warnings

    df = clean_data(df)  # Same cleaning as the training data (Attribute1 rename, car0 -> car)

    # 2. No blank cells in the required columns
    for column in numeric_columns + categorical_columns:
        blank = df[column].isna() | (df[column].astype(str).str.strip() == "")
        if blank.any():
            errors.append(f"Blank '{column}' on line(s) {line_numbers(blank)}")

    # 3. Numeric columns must hold numbers, ideally inside the range the model learned from
    for column in numeric_columns:
        numbers = pd.to_numeric(df[column], errors="coerce")
        not_a_number = numbers.isna() & df[column].notna()
        if not_a_number.any():
            errors.append(f"'{column}' must be a number, but is not on line(s) {line_numbers(not_a_number)}")
        low, high = bundle["numeric_ranges"][column]
        outside = (numbers < low) | (numbers > high)
        if outside.any():
            warnings.append(f"'{column}' is outside the training range {low}-{high} on line(s) "
                            f"{line_numbers(outside)}. The model is less reliable there.")

    # 4. Text columns should only use values the model has seen. Unknown values count for nothing.
    for column in categorical_columns:
        known = set(bundle["known_categories"][column])
        values = df[column].astype(str)
        unknown = df[column].notna() & ~values.isin(known)
        for value in values[unknown].unique():
            lines = line_numbers(unknown & (values == value))
            warnings.append(f"'{column}' has the unknown value '{value}' on line(s) {lines}. "
                            f"Allowed: {', '.join(sorted(known))}")

    return errors, warnings


def predict_customers(df, bundle):
    """Return the input table with two new columns: default_chance (0 to 1) and prediction (yes / no).

    Run check_input first: this function expects every required column, with no blanks.
    """
    numeric_columns = bundle["numeric_columns"]
    categorical_columns = bundle["categorical_columns"]

    X = clean_data(df)[numeric_columns + categorical_columns].copy()
    X[numeric_columns] = X[numeric_columns].apply(pd.to_numeric)
    X[categorical_columns] = X[categorical_columns].astype(str)

    model = bundle["model"]
    yes_column = list(model.classes_).index("yes")  # The column of predict_proba that holds the chance of "yes"
    chances = model.predict_proba(X)[:, yes_column]

    output = df.copy()
    output["default_chance"] = chances.round(3)
    output["prediction"] = np.where(chances >= bundle["threshold"], "yes", "no")
    return output


def main():
    parser = argparse.ArgumentParser(description="Predict new loan customers' chance of defaulting.")
    parser.add_argument("input", nargs="?", type=Path, default=EXAMPLE_CUSTOMERS_PATH,
                        help="CSV file of new customers (default: the example file)")
    parser.add_argument("--output", type=Path, default=PREDICTIONS_PATH,
                        help="where to save the results (default: results/predictions.csv)")
    args = parser.parse_args()

    bundle = load_model(MODEL_PATH)
    if bundle["sklearn_version"] != sklearn.__version__:
        print(f"Warning: the model was saved with scikit-learn {bundle['sklearn_version']}, "
              f"but {sklearn.__version__} is installed. Run python src/train.py again if results look wrong.")

    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")
    customers = pd.read_csv(args.input)
    print(f"Read {len(customers)} customer(s) from {args.input}")

    errors, warnings = check_input(customers, bundle)
    for message in warnings:
        print("Warning:", message)
    if errors:
        for message in errors:
            print("Error:", message)
        raise SystemExit("Nothing was predicted. Fix the errors above; the file format is in README.md.")

    results = predict_customers(customers, bundle)

    # Show any extra columns (e.g. customer_id) next to the result, so each row is easy to find
    used = set(bundle["numeric_columns"] + bundle["categorical_columns"]) | {"Attribute1", "age", TARGET}
    shown = [column for column in results.columns if column not in used and column not in ("default_chance", "prediction")]
    print(f"\nModel: {bundle['model_name']}, trained on {bundle['trained_rows']} rows. "
          f"'yes' means default_chance >= {bundle['threshold']}.")
    print(results[shown + ["default_chance", "prediction"]].to_string(index=not shown))

    flagged = (results["prediction"] == "yes").sum()
    print(f"\nFlagged {flagged} of {len(results)} customer(s) as likely to default.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"Saved the results to {args.output}")


# Runs main() only when this file is run directly, not when it is imported
if __name__ == "__main__":
    main()
