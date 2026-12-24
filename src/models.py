"""Create the models to compare."""
import joblib
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from config import RANDOM_STATE
from features import CATEGORICAL_COLUMNS, NUMERIC_COLUMNS


def get_models():
    """Return the models to train, as {name: model}."""
    class_weight = "balanced"
    random_state = RANDOM_STATE
    max_iter = 1000

    return {
        "dummy": DummyClassifier(),  # Baseline: always predicts the most common answer
        "Logistic_Regression": LogisticRegression(class_weight=class_weight, max_iter=max_iter, random_state=random_state),
        "Decision_Tree": DecisionTreeClassifier(class_weight=class_weight, random_state=random_state),
        "Random_Forest": RandomForestClassifier(class_weight=class_weight, random_state=random_state),
    }

PARAM_GRIDS = {"dummy": {},
               "Logistic_Regression": {"model__C": [0.01, 0.1, 1, 10]},
               "Decision_Tree": {"model__max_depth": [3, 5, 7, None], "model__min_samples_leaf": [1, 5, 10]},
               "Random_Forest": {"model__n_estimators": [100, 300], "model__max_depth": [5, 10, None], 
               "model__min_samples_leaf": [1, 5]}
}


def make_bundle(model, X, threshold, model_name, best_params):
    """Return the dict that predict.py needs: the fitted pipeline, its threshold, and what it learned from.

    X is the data the model was fitted on. train.py saves this dict; the tests build a small one the same way.
    """
    return {
        "model": model,
        "threshold": float(threshold),
        "model_name": model_name,
        "best_params": best_params,
        "numeric_columns": NUMERIC_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        # What the model has seen, so predict.py can warn about new values it never learned from
        "known_categories": {column: sorted(X[column].unique()) for column in CATEGORICAL_COLUMNS},
        "numeric_ranges": {column: (int(X[column].min()), int(X[column].max())) for column in NUMERIC_COLUMNS},
        "trained_rows": len(X),
        "sklearn_version": sklearn.__version__,
    }


def save_model(bundle, path):
    """Save the final model and its details (a dict) to path, creating the folder if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)


def load_model(path):
    """Load the dict saved by save_model. Stops with a clear message if train.py has not been run yet."""
    if not path.exists():
        raise SystemExit(f"No saved model at {path}. Run `python src/train.py` first to train and save it.")
    return joblib.load(path)
