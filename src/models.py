"""Create the models to compare."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from config import RANDOM_STATE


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
