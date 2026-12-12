"""Score the models: recall, precision, F1, ROC-AUC and the confusion matrix. Charts are saved to results/.

The confusion matrix and charts are not written yet.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score

SCORING = {"recall": make_scorer(recall_score, pos_label = "yes"),
        "precision": make_scorer(precision_score, pos_label = "yes", zero_division=0),
        "f1": make_scorer(f1_score, pos_label = "yes"),
        "roc_auc": "roc_auc"}

# Thresholds to try: 0.20, 0.25, ..., 0.60. A model normally says "yes" when the chance is 0.5 or more.
THRESHOLDS = np.arange(0.20, 0.61, 0.05).round(2)


def threshold_table(y_true, probabilities):
    """Return a table with recall, precision and F1 for each threshold in THRESHOLDS."""
    rows = []
    for threshold in THRESHOLDS:
        
        predictions = np.where((probabilities >= threshold), "yes" , "no")
        recall = recall_score(y_true, predictions, pos_label="yes")
        precision = precision_score(y_true, predictions, pos_label="yes", zero_division=0)
        f1 = f1_score(y_true, predictions, pos_label="yes")
        rows.append({"threshold": threshold, "recall": recall, "precision": precision, "f1": f1})
        
    return pd.DataFrame(rows).round(3)
