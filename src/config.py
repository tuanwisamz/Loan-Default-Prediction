"""Settings shared by every file in src/."""
from pathlib import Path

# Folders and files, built from this file's location so they work from any folder
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "credit.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = PROJECT_ROOT / "models" / "final_model.joblib"  # Saved by train.py, read by predict.py
EXAMPLE_CUSTOMERS_PATH = PROJECT_ROOT / "dataset" / "new" / "example_customers.csv"  # Default input for predict.py
PREDICTIONS_PATH = RESULTS_DIR / "predictions.csv"  # Default output of predict.py

# Data and split settings
TARGET = "default"   # The column to predict (yes / no)
TEST_SIZE = 0.2      # 20% of rows for testing, 80% for training
RANDOM_STATE = 42    # Fixed number so results are the same every run
CV_FOLDS = 5         # Cross-validation: split the training set into 5 parts
# Success targets from docs/project_brief.md, checked on the test set at the end
RECALL_TARGET = 0.70    # Catch at least 70% of defaulters
PRECISION_TARGET = 0.45 # At least 45% of the applicants flagged as "yes" really default
ROC_AUC_TARGET = 0.75   # How well the model ranks defaulters above non-defaulters (0.5 = guessing)
