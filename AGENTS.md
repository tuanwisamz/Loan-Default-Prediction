# Overview
This project intended to create learning project that practises the full scikit-learn workflow (exploration, preprocessing, training, evaluation) by predicting loan default.

# .github
Folder for github workflow.

# dataset
Data set used in this project.

## raw
The original data (`credit.csv`). Never edit it; all cleaning happens in code (`src/data.py`).

## new
New customer data to predict. `example_customers.csv` holds made-up applicants and is the default input for `src/predict.py`. The required columns and allowed values are listed in `README.md` (Predicting new customers).

# docs
This folder include documentations, Implementation Plan, fix-plan and any related documentation intended by user.

If the code function changes, the docs must up to date with the code. Same goes for vice versa.

## implementation_plan.md
The plan for the current piece of work (now: the exploration notebook and automated tests): goal, steps, files and how it is checked. It is replaced when a new piece of work starts.

## changelog.md
State in bullet point the changes that you have made (Maximum 2/3/4 sentences).

## project_brief.md
Contain goal, problem, tech stack etc template intended to narrow the project path.

## conclusions.md
The final write-up: what the results mean, which columns matter most, limitations and next steps.

## manual_command.md
PowerShell commands for setting up the environment, installing packages and running the code.

# notebooks
Jupyter notebooks for exploring the data. Number them in order, e.g. `01_explore.ipynb`. Save them with their outputs, so the charts show on GitHub.

# src
Python code for the pipeline, one file per step. Two files are run: `train.py` (`python src/train.py`) and `predict.py` (`python src/predict.py`); the other files hold functions that they import.

- `config.py`: shared settings (data path, `random_state`, test size, number of cross-validation folds, success targets for recall, precision and ROC-AUC, and the paths of the saved model, the example customers and the predictions).
- `data.py`: load, clean and split the data.
- `features.py`: one-hot encoding and scaling inside a scikit-learn `Pipeline`.
- `models.py`: create the models: dummy classifier, logistic regression, decision tree and random forest; build, save and load the final model's bundle (model, threshold, allowed values, numeric ranges).
- `train.py`: train and compare the models, test the best one, then retrain it on all rows and save it to `models/`.
- `predict.py`: check a CSV of new customers, then predict each one's chance of defaulting with the saved model.
- `evaluate.py`: metrics and charts.

# tests
Automated tests, one file per `src/` file (e.g. `test_predict.py` for `predict.py`). Run with `python -m pytest`; `pytest.ini` adds `src/` to the import path. They build a small model of their own, so they do not need `train.py` to have run. When code changes, update or add the matching tests.

# models
The saved final model (`final_model.joblib`), made by `python src/train.py`. Git-ignored, because `train.py` rebuilds it.

# results
Outputs: charts (e.g. confusion matrices), the model comparison table and the predictions for new customers.

# comment method
Use comment that the developer left, try not to rewrite it. Agents can only arrange the created comment. Do not alter it