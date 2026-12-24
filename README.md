# Loan Default Prediction

A learning project that practises the full scikit-learn workflow (exploration, preprocessing, training, evaluation) by predicting whether a loan applicant is likely to default.

## Status

Complete. The four models are compared and tuned with stratified 5-fold cross-validation on the training set, a decision threshold is chosen for the best model, and that model is checked once on the test set. The final model is explained with permutation feature importance (`checking_balance` matters most by far), and the write-up is in [`docs/conclusions.md`](docs/conclusions.md). The final model is then retrained on all 1,000 rows and saved, and it predicts new customers from a CSV file (see [Predicting new customers](#predicting-new-customers)).

## Results

The best model is a tuned random forest with a decision threshold of 0.50. On the 200-row test set it meets all three success targets:

| Score | Test | Target |
|---|---|---|
| Recall | 0.750 | ≥ 0.70 |
| Precision | 0.536 | ≥ 0.45 |
| ROC-AUC | 0.784 | ≥ 0.75 |

It caught 45 of the 60 defaulters and wrongly flagged 39 of the 140 non-defaulters. With only 200 test rows, these scores are estimates. The tables and the confusion matrix are saved in [`results/`](results/).

## Dataset

[`dataset/raw/credit.csv`](dataset/raw/credit.csv) holds German credit data.

- **Size:** 1,000 rows and 17 columns (16 attributes and the target).
- **Target:** `default`, with 700 "no" and 300 "yes" (imbalanced).
- **Cleaning:** rename `Attribute1` to `checking_balance` (assumed from its values) and merge `car0` into `car` (assumed to be a typo).
- **Excluded feature:** `age`, because it can be a sensitive attribute in lending.

## Approach

This is a binary classification problem. Four models will be compared:

1. Dummy classifier (baseline)
2. Logistic regression
3. Decision tree
4. Random forest

Preprocessing runs inside a scikit-learn `Pipeline` to avoid data leakage. The workflow is:

load CSV → explore → clean → split → preprocess and train → compare models → evaluate on the test set → conclusions → retrain on all rows and save → predict new customers

## Evaluation

- **Primary metric:** recall on `default = yes`.
- **Also reported:** precision, F1, ROC-AUC and the confusion matrix.
- **Validation:** stratified 80/20 train/test split, with stratified 5-fold cross-validation on the training set.
- **Success targets:** recall ≥ 0.70, precision ≥ 0.45 and ROC-AUC ≥ 0.75 (all met on the test set; see Results).

## Getting started

You need Python and either Jupyter or VS Code. Everything runs locally on a CPU.

```bash
git clone https://github.com/tuanwisamz/Scikit-learn-.git
cd Scikit-learn-
python -m venv .venv
```

Activate the environment:

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install the libraries:

```bash
pip install -r requirements.txt
```

## Running

Run the pipeline from the project folder:

```bash
python src/train.py
```

This trains, compares and tests the models, then saves the final model to `models/final_model.joblib`. The `models/` folder is not stored in git, so run `train.py` once after cloning, before predicting.

Predict new customers (see the next section for the file format):

```bash
python src/predict.py                                # Scores the example file dataset/new/example_customers.csv
python src/predict.py path/to/customers.csv          # Scores your own file
python src/predict.py customers.csv --output out.csv # Saves the results somewhere other than results/predictions.csv
```

To explore the data, open [`notebooks/01_explore.ipynb`](notebooks/01_explore.ipynb) in VS Code or Jupyter and select the `.venv` environment. It covers the target balance, the numeric and text columns, the default rate for each value, the data problems behind the cleaning steps, and why `age` is left out. It is saved with its outputs, so the charts also show on GitHub.

Run the automated tests (they build a small model of their own, so `train.py` does not need to be run first):

```bash
python -m pytest
```

## Predicting new customers

`src/predict.py` reads a CSV file of new loan applicants and gives each one a chance of defaulting and a yes/no prediction. It uses the saved random forest with the same threshold as the tests (0.50): a customer is flagged `yes` when their chance of defaulting is 0.50 or more.

> This model learned from 1,000 old German loans. It is a learning project, not a tool for real lending decisions.

### Input file requirements

- A CSV file with a header row and one row per customer.
- All 15 columns below, with the exact column names. The order does not matter.
- No blank cells in these columns.
- Text values must be spelled exactly as listed, including spaces, symbols and lower case (`own`, not `Own`).
- `Attribute1` (the name in the raw data) is accepted in place of `checking_balance`.
- Extra columns, such as `customer_id` or a name, are allowed and copied to the output. `age` and `default` are ignored.

Numeric columns (whole numbers):

| Column | Meaning | Range in the training data |
|---|---|---|
| `months_loan_duration` | Length of the loan, in months | 4 – 72 |
| `amount` | Loan amount (Deutsche Mark) | 250 – 18,424 |
| `percent_of_income` | Repayment as a share of income, as a score from 1 to 4 | 1 – 4 |
| `years_at_residence` | Years at the current home, from 1 to 4 | 1 – 4 |
| `existing_loans_count` | Number of loans already held at this bank | 1 – 4 |
| `dependents` | Number of people who depend on the applicant | 1 – 2 |

Text columns (one of the listed values):

| Column | Allowed values |
|---|---|
| `checking_balance` | `< 0 DM`, `1 - 200 DM`, `> 200 DM`, `unknown` |
| `credit_history` | `critical`, `poor`, `good`, `very good`, `perfect` |
| `purpose` | `business`, `car`, `education`, `furniture/appliances`, `renovations` |
| `savings_balance` | `< 100 DM`, `100 - 500 DM`, `500 - 1000 DM`, `> 1000 DM`, `unknown` |
| `employment_duration` | `unemployed`, `< 1 year`, `1 - 4 years`, `4 - 7 years`, `> 7 years` |
| `other_credit` | `none`, `bank`, `store` |
| `housing` | `own`, `rent`, `other` |
| `job` | `unemployed`, `unskilled`, `skilled`, `management` |
| `phone` | `yes`, `no` |

Copy [`dataset/new/example_customers.csv`](dataset/new/example_customers.csv) as a starting point.

### What `predict.py` checks

| Problem in the file | What happens |
|---|---|
| A required column is missing | Error naming the column; nothing is predicted |
| A blank cell, or text in a numeric column | Error with the row number; nothing is predicted |
| A text value not in the list above | Warning; the row is still scored, but that column counts for nothing |
| A number outside the training range | Warning; the row is still scored, but less reliably |
| No saved model | Error asking you to run `python src/train.py` first |

### Output

The results are printed and saved to `results/predictions.csv`: every input column, plus

- `default_chance`: the model's chance that the customer defaults, from 0 to 1;
- `prediction`: `yes` (flag for review) if `default_chance` is 0.50 or more, otherwise `no`.

Result for the example file:

```text
customer_id  default_chance prediction
       C001           0.047         no
       C002           0.832        yes
       C003           0.545        yes
       C004           0.333         no
       C005           0.751        yes

Flagged 3 of 5 customer(s) as likely to default.
```

The chance comes from a model with a test precision of 0.536, so about half of the customers flagged `yes` would in fact repay. Use a `yes` as a reason to look more closely, not as a final decision.

## Project structure

```text
.
├── dataset/
│   ├── raw/credit.csv   # Original data, never edited
│   └── new/example_customers.csv  # Example input for predict.py
├── docs/                # Project brief, implementation plan, conclusions and other documentation
├── models/              # The saved final model (made by train.py, not stored in git)
├── notebooks/           # Jupyter notebooks for exploring the data
├── results/             # Charts, tables and predictions
├── src/
│   ├── config.py        # Shared settings (paths, random_state, test size)
│   ├── data.py          # Load, clean and split the data
│   ├── features.py      # One-hot encoding and scaling (Pipeline)
│   ├── models.py        # Create the models; save and load the final model
│   ├── train.py         # Main script: train, compare, test and save the final model
│   ├── predict.py       # Predict new customers from a CSV file
│   └── evaluate.py      # Metrics and charts
├── tests/               # Automated tests (python -m pytest)
├── AGENTS.md            # Project instructions for coding agents
├── README.md
├── pytest.ini           # Tells pytest where the tests and the src/ code are
└── requirements.txt
```

## Documentation

- [Project brief](docs/project_brief.md): problem, data, model approach and evaluation plan
- [Implementation plan](docs/implementation_plan.md): the current plan (the exploration notebook and automated tests)
- [Conclusions](docs/conclusions.md): what the results mean, limitations and next steps
