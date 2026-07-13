# Give Me Some Credit - Credit Risk Modeling

Predicting the probability that a borrower experiences serious delinquency (90+ days past due) within two years, from the Kaggle [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) competition. The competition is scored on **AUC**, so the deliverable is a calibrated probability per borrower, not a hard label.

## Results

All scores are 5-fold cross-validated AUC on the same fixed folds (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), so every number below is directly comparable.

| Model | CV AUC | vs baseline |
|---|---|---|
| Logistic Regression (median impute + scale) | 0.6985 | −0.1663 |
| Logistic Regression, fair setup (missing flags + quantile transform) | 0.8420 | −0.0228 |
| **LightGBM default (baseline)** | **0.8648** | - |
| LightGBM + sentinel cleaning | 0.8651 | +0.0003 |
| XGBoost tuned | 0.8662 | +0.0014 |
| **LightGBM tuned** | **0.8662** | **+0.0014** |

The honest takeaway: on this dataset, gradient boosting on nearly-raw features is already close to the ceiling (~0.866). Most cleaning and feature-engineering ideas did **not** beat the baseline when measured on fixed folds, and tuned LightGBM and XGBoost converge to the same score - breaking past it would require new signal, not a better model.

## Workflow

The project follows a **beat-the-baseline** protocol: notebook `02` fixes the CV folds and a default-LightGBM ruler (AUC 0.8648); every later experiment changes *one thing at a time* and is kept only if it beats that number on the same folds.

| Notebook | What it does |
|---|---|
| [`01_eda.ipynb`](01_eda.ipynb) | Exploratory analysis: target imbalance (~6.7% positive), missing values, sentinel codes 96/98 in past-due counts, outlier ranges in `RevolvingUtilization` and `DebtRatio` |
| [`02_baseline.ipynb`](02_baseline.ipynb) | Fixes the CV folds and establishes the LightGBM baseline (0.8648) vs a naive Logistic Regression |
| [`03_cleaning.ipynb`](03_cleaning.ipynb) | Cleaning as hypotheses: sentinel 96/98 → NaN (**kept**, +0.0003); age==0 → NaN and 99th-pct outlier capping (tried, didn't help) |
| [`04_features.ipynb`](04_features.ipynb) | Feature engineering one feature at a time (`total_past_due`, `income_per_person`, missing-income flag) - none moved the needle |
| [`05_tuning.ipynb`](05_tuning.ipynb) | `RandomizedSearchCV` over LightGBM and XGBoost → both land at 0.8662 |
| [`06_submission.ipynb`](06_submission.ipynb) | Refits tuned LightGBM on full train, predicts the test set, writes the `Id,Probability` submission |
| [`07_regression.ipynb`](07_regression.ipynb) | Revisits linear-vs-trees *fairly*: with proper preprocessing LogReg jumps 0.6985 → 0.8420, still short of boosting |
| [`pycaret_experiment.ipynb`](pycaret_experiment.ipynb) | Side experiment: PyCaret AutoML leaderboard as a sanity check on model choice |

## Selected EDA figures

Correlation between features:

![Correlation heatmap](image/corr_heatmap.png)

Revolving utilization separates the classes strongly (density-normalized, utilization ≤ 2):

![Revolving utilization distribution by target](image/revolving_dist2.png)

## Setup

1. Install dependencies (Python 3.9+):

   ```bash
   pip install -r requirements.txt
   ```

2. Download the data from the [competition page](https://www.kaggle.com/c/GiveMeSomeCredit/data) (or via the Kaggle CLI) and place it in `dataset/`:

   ```
   dataset/
   ├── cs-training.csv      # 150,000 rows, target: SeriousDlqin2yrs
   ├── cs-test.csv          # 101,503 rows, target blank
   ├── sampleEntry.csv      # submission template (Id,Probability)
   └── Data Dictionary.xls
   ```

   ```bash
   kaggle competitions download -c GiveMeSomeCredit -p dataset/ && unzip dataset/GiveMeSomeCredit.zip -d dataset/
   ```

3. Run the notebooks in order (`01` → `06`). Notebooks `07` and `pycaret_experiment` are optional side studies.
