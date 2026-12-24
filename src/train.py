"""Main script: load the data, compare and tune the models with cross-validation on the training set,
choose a decision threshold for the best model, then check it once on the test set.

The test set is kept aside and used once, at the end, to check the chosen model.
After that check, the chosen model is retrained on all rows and saved to models/ for predict.py.

Run from the project folder:  python src/train.py
"""
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict

from config import (
    CV_FOLDS,
    MODEL_PATH,
    PRECISION_TARGET,
    RANDOM_STATE,
    RECALL_TARGET,
    RESULTS_DIR,
    ROC_AUC_TARGET,
    TARGET,
)
from data import clean_data, load_data, split_data
from evaluate import (
    SCORING,
    feature_importance_table,
    save_confusion_matrix,
    save_feature_importance_chart,
    test_scores,
    threshold_table,
)
from features import build_pipeline
from models import PARAM_GRIDS, get_models, make_bundle, save_model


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

    # ---- Step 3: check the chosen model ONCE on the test set ----
    # Everything above used the training set only. Do not go back and change the model
    # or the threshold after seeing these results, or the test set is no longer a fair check.

    # Score the final model on the test set.
    final_model = best_pipelines[best_name]
    test_probabilities = final_model.predict_proba(X_test)[:, 1]
    scores = test_scores(y_test, test_probabilities, chosen)
    
    targets = {"recall": RECALL_TARGET, "precision": PRECISION_TARGET, "roc_auc": ROC_AUC_TARGET}
    test_table = pd.DataFrame({"test": scores, "target": pd.Series(targets)}).round(3)
    # F1 has no target, so its "met" cell is left empty instead of showing False
    test_table["met"] = (test_table["test"] >= test_table["target"]).where(test_table["target"].notna())
    print(f"\nTest set scores for {best_name}:")
    print(test_table)
    test_table.to_csv(RESULTS_DIR / "test_results.csv")
    save_confusion_matrix(y_test, test_probabilities, chosen, RESULTS_DIR / "confusion_matrix.png")

    # ---- Step 4: explain the final model, for docs/conclusions.md ----
    # This reads the test set only to explain the model. It does not change the model or the threshold.
    importance = feature_importance_table(final_model, X_test, y_test)
    print(f"\nFeature importance for {best_name}:")
    print(importance)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    save_feature_importance_chart(importance, RESULTS_DIR / "feature_importance.png")

    # ---- Step 5: retrain the chosen model on ALL rows and save it for predict.py ----
    # Testing is finished, so the 200 test rows can now help the model learn.
    # The settings and the threshold stay exactly as chosen above.
    X_all = df.drop(columns=TARGET)
    y_all = df[TARGET]
    production_model = clone(best_pipelines[best_name]).fit(X_all, y_all)

    bundle = make_bundle(production_model, X_all, chosen, best_name, best_params[best_name])
    save_model(bundle, MODEL_PATH)
    print(f"\nSaved {best_name} (threshold {chosen}), retrained on {len(X_all)} rows, to {MODEL_PATH}")


# Runs main() only when this file is run directly, not when it is imported
if __name__ == "__main__":
    main()
