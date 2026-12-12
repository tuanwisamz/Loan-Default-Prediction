"""Main script: load the data, compare and tune the models with cross-validation on the training set,
then choose a decision threshold for the best model.

The test set is kept aside and used once, at the end, to check the chosen model.

Run from the project folder:  python src/train.py
"""
import pandas as pd
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate

from config import CV_FOLDS, RANDOM_STATE, RECALL_TARGET, RESULTS_DIR
from data import clean_data, load_data, split_data
from evaluate import SCORING, threshold_table
from features import build_pipeline
from models import PARAM_GRIDS, get_models


def main():
    df = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    # Stratified: every fold keeps the same 70 / 30 mix of "no" and "yes"
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ---- Step 1: grid search. Try each model's settings and keep the best ----
    results = {}         # {model name: {score name: mean score}}
    best_params = {}     # {model name: the settings that scored best}
    best_pipelines = {}  # {model name: the pipeline trained with those settings}
    for name, model in get_models().items():
        
        pipeline = build_pipeline(model)
        grid = GridSearchCV(pipeline, PARAM_GRIDS[name], cv=cv, scoring=SCORING, refit="roc_auc")
        grid.fit(X_train, y_train)
      
        best_params[name] = grid.best_params_
        best_pipelines[name] = grid.best_estimator_
        results[name] = {score: grid.cv_results_[f"mean_test_{score}"][grid.best_index_] for score in SCORING}

    table = pd.DataFrame(results).T.round(3)
    table["best_params"] = pd.Series(best_params)  # Text column, added after rounding the numbers
    print(table)
    table.to_csv(RESULTS_DIR / "cv_comparison.csv")

    # ---- Step 2: choose the decision threshold for the best model ----
    best_name = table["roc_auc"].idxmax()  # The model with the highest ROC-AUC
    print(f"\nBest model by ROC-AUC: {best_name}")

    # Get each training row's chance of "yes", from a model that never saw that row
    probabilities = cross_val_predict(best_pipelines[best_name], X_train, y_train, cv=cv, method="predict_proba")[:, 1]

    # Recall, precision and F1 for each threshold
    thresholds = threshold_table(y_train, probabilities)
    print(f"\nThresholds for {best_name}:")
    print(thresholds)
    thresholds.to_csv(RESULTS_DIR / "threshold_table.csv", index=False)

    # The highest threshold that still catches enough defaulters
    chosen = thresholds[thresholds["recall"] >= RECALL_TARGET]["threshold"].max()
    print(f"Chosen threshold for {best_name}: {chosen}")


# Runs main() only when this file is run directly, not when it is imported
if __name__ == "__main__":
    main()
