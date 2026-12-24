"""Tests for src/evaluate.py, on a tiny example small enough to work out by hand."""
import numpy as np
import pandas as pd
import pytest

from evaluate import THRESHOLDS, test_scores as score_test_set, threshold_table
# test_scores is renamed on import: pytest would otherwise try to run it as a test, because its name starts with "test"

# 4 customers: 2 defaulters (yes) and 2 who repaid (no), with the model's chance of "yes" for each
Y_TRUE = pd.Series(["yes", "no", "yes", "no"])
CHANCES = np.array([0.9, 0.1, 0.4, 0.6])


def test_scores_match_a_hand_worked_example():
    # Threshold 0.5 says "yes" to customers 1 and 4: one real defaulter (1), one false alarm (4).
    # Customer 3 (a defaulter at 0.4) is missed.
    scores = score_test_set(Y_TRUE, CHANCES, threshold=0.5)

    assert scores["recall"] == pytest.approx(0.5)     # Caught 1 of 2 defaulters
    assert scores["precision"] == pytest.approx(0.5)  # 1 of the 2 flagged really defaulted
    assert scores["f1"] == pytest.approx(0.5)
    # ROC-AUC: of the 4 (defaulter, non-defaulter) pairs, the defaulter has the higher chance in 3
    assert scores["roc_auc"] == pytest.approx(0.75)


def test_a_lower_threshold_catches_more_defaulters():
    assert score_test_set(Y_TRUE, CHANCES, threshold=0.3)["recall"] == pytest.approx(1.0)


def test_threshold_table_has_one_row_per_threshold():
    table = threshold_table(Y_TRUE, CHANCES)

    assert list(table.columns) == ["threshold", "recall", "precision", "f1"]
    assert len(table) == len(THRESHOLDS) == 9
    assert table["threshold"].tolist() == pytest.approx([0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])
    # Raising the threshold can only flag fewer customers, so recall never goes up
    assert table["recall"].is_monotonic_decreasing
