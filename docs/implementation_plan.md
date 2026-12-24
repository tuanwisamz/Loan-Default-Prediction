# Implementation Plan: Exploration Notebook and Automated Tests

## Goal

Two gaps are left in the project:

1. **Exploration.** `notebooks/01_explore.ipynb` only loads the data and shows its shape. The brief lists "explore" as the first step, and the cleaning choices (rename `Attribute1`, merge `car0`, drop `age`) and the conclusions (`checking_balance` matters most) should be backed by a look at the data.
2. **Tests.** Every check so far was run by hand. Nothing catches it if a later change breaks cleaning, scoring or `predict.py`.

## Part 1: Exploration notebook

Keep the 3 existing cells unchanged and add sections after them:

| Section | What it shows |
|---|---|
| Columns and blanks | Data types, and that there are no blank cells |
| Target balance | 700 "no" vs 300 "yes", and why accuracy is misleading |
| Numeric columns | Summary table; histograms of `amount` and `months_loan_duration` by default |
| Text columns | Default rate for each value of each text column; bar charts for `checking_balance` and `credit_history` |
| Data problems | Why `Attribute1` looks like a checking balance, the 12 `car0` rows, and the "unknown" values |
| Age | Default rate by age group, and why `age` is left out anyway |
| Summary | What the exploration found, and how it led to the cleaning steps |

The notebook is run from start to finish and saved with its outputs, so the charts show on GitHub.

## Part 2: Automated tests (pytest)

- A new `tests/` folder, and `pytest.ini` so that `python -m pytest` finds `src/`.
- `pytest` added to `requirements.txt`.
- A small refactor: `train.py` builds the saved model's details (threshold, column lists, allowed values, numeric ranges) in a new `make_bundle()` function in `models.py`. The tests then build a small, fast model the same way, without running the full one-minute grid search.

| File | What it checks |
|---|---|
| `tests/test_data.py` | 1,000 rows load; cleaning renames `Attribute1`, merges `car0`, drops `age` (also when it is missing); the split is 800/200, stratified, with no shared rows |
| `tests/test_features.py` | The column lists cover exactly the 15 inputs; the pipeline does not crash on an unknown text value |
| `tests/test_evaluate.py` | Recall, precision and ROC-AUC on a tiny example worked out by hand; the threshold table has 9 rows |
| `tests/test_models.py` | Every model has a parameter grid; save then load returns the same data; a missing model file gives a clear error |
| `tests/test_predict.py` | The example file passes with no errors or warnings; chances lie between 0 and 1 and match the threshold; `Attribute1` is accepted; missing columns, blanks and text in numbers are errors; unknown values and out-of-range numbers are warnings; the script writes the output CSV |

## Docs to update

- `README.md`: running the tests, the notebook contents, `tests/` in the project structure.
- `AGENTS.md`: a `tests` section; this plan file.
- `docs/project_brief.md`: testing in the tech stack.
- `docs/manual_command.md`: the test commands.
- `docs/changelog.md`.

## Verification

1. `python -m pytest` passes every test.
2. The notebook runs from top to bottom without errors (`jupyter nbconvert --execute`).
3. `python src/train.py` still gives the same results (CV ROC-AUC 0.783; test recall 0.750, precision 0.536, ROC-AUC 0.784) after the `make_bundle()` refactor.

## Results (2026-12-22)

All three checks passed.

- **Tests:** `python -m pytest` runs 28 tests in about 2 seconds, and all pass: 5 for data, 2 for features, 3 for evaluate, 4 for models and 14 for predict.
- **Notebook:** it runs from top to bottom with no errors and is saved with its outputs. It grew from 3 to 31 cells, and the 3 original cells are unchanged. It found two things that weren't recorded before:
  - `credit_history` runs the opposite way to its labels: `critical` has a 17% default rate and `perfect` 63%.
  - `employment_duration` and `housing` partly stand in for `age`. Only 7% of 19–25-year-olds have worked more than 7 years, against 44% of those over 35, and 42% of the youngest group rent, against 11% of the oldest.
- **Training:** after the refactor, `train.py` gives the same numbers as before and still saves the model, trained on 1,000 rows.
