"""Score the models: recall, precision, F1, ROC-AUC and the confusion matrix. Charts are saved to results/."""
import matplotlib
matplotlib.use("Agg")  # Save charts to files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)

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


def test_scores(y_true, probabilities, threshold):
    """Return the test-set scores as {score name: value}, saying "yes" when the chance is >= threshold."""
    # Score the final model on the test set.
    predictions = np.where(probabilities >= threshold, "yes", "no")
    
    recall = recall_score(y_true, predictions, pos_label="yes")
    precision = precision_score(y_true, predictions, pos_label="yes", zero_division=0)
    f1 = f1_score(y_true, predictions, pos_label="yes")
    
    roc_auc = roc_auc_score(y_true, probabilities)
    return {"recall": recall, "precision": precision, "f1":f1, "roc_auc": roc_auc}



def save_confusion_matrix(y_true, probabilities, threshold, path):
    """Save a confusion matrix chart (counts of right and wrong answers) to path."""
    
    # Draw and save the chart.
    predictions = np.where(probabilities >= threshold , "yes", "no")
    ConfusionMatrixDisplay.from_predictions(y_true, predictions, labels = ["no", "yes"])
    plt.title(f"Test set, threshold {threshold}")
    plt.savefig(path, bbox_inches="tight")
    plt.close() 