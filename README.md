# Loan Approval Prediction Using a Decision Tree

A complete Python machine learning project that downloads a Kaggle loan application dataset, cleans it, trains a decision tree classifier, evaluates it on unseen applications, and saves a reusable prediction pipeline.

## 1. Objective

Predict the dataset's `loan_status` label from applicant financial details. The two outcomes are **Approved (1)** and **Rejected (0)**. This is a supervised binary classification problem: each training application has an existing label that the tree learns to predict.

This project is an educational analysis of the supplied dataset. Its scores measure agreement with these labels, rather than repayment risk or lending suitability. The dataset's real-world representativeness and collection process have not been independently verified. Production lending would require independent validation, fairness assessment, and human review. Probabilities from tree leaves are not calibrated approval guarantees.

## 2. Dataset and provenance

- Source: [Loan Approval Prediction Dataset by Archit Sharma on Kaggle](https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset).
- Download: [Kaggle public archive endpoint](https://www.kaggle.com/api/v1/datasets/download/architsharma01/loan-approval-prediction-dataset).
- Downloaded directly from Kaggle on December 23, 2026; no substituted or generated records.
- Local source file: [`data/raw/loan_approval_dataset.csv`](data/raw/loan_approval_dataset.csv).
- Original size: **4,269 rows and 13 columns**.
- Labels: **2,656 Approved**, **1,613 Rejected**.
- Original CSV SHA-256: `4b5cd093d178378f4cfa8c107adb6e599b88be9d8a3b51f3b99c0d5914154e54`.

The source CSV is included, so running the project does not require a Kaggle account or a fresh download. Review the source page's current license and usage terms before redistributing the data. Monetary values retain the source units; the code does not assume or convert currency.

| Column | Meaning | Model use |
|---|---|---|
| `loan_id` | Application identifier | Excluded |
| `no_of_dependents` | Number of dependents | Numeric feature |
| `education` | Graduate / Not Graduate | Categorical feature |
| `self_employed` | Yes / No | Categorical feature |
| `income_annum` | Annual income | Numeric feature |
| `loan_amount` | Requested loan amount | Numeric feature |
| `loan_term` | Loan term as supplied in the source | Numeric feature |
| `cibil_score` | Credit score | Numeric feature |
| `residential_assets_value` | Residential asset value | Numeric feature |
| `commercial_assets_value` | Commercial asset value | Numeric feature |
| `luxury_assets_value` | Luxury asset value | Numeric feature |
| `bank_asset_value` | Bank asset value | Numeric feature |
| `loan_status` | Approved / Rejected | Target only |

## 3. Setup and execution

Use Python **3.11**. These dependency versions match the environment used for the recorded results.

```powershell
cd Loan_Approval_Prediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train.py
python predict.py
python -m unittest -v test_project.py
```

If already inside this project directory, skip the first command. Activation is optional: you can invoke `.\.venv\Scripts\python.exe` directly if PowerShell blocks activation.

To download the original dataset again:

```powershell
python download_data.py
```

This overwrites the local raw CSV. Public endpoint availability can change; if Kaggle requires authentication, download the CSV from the linked dataset page and place it at `data/raw/loan_approval_dataset.csv`. Retraining regenerates model and report files. A changed dataset or library version can change the results.

## 4. Data cleaning

`clean_data()` in `train.py` performs deterministic cleaning:

1. Strip surrounding whitespace from column names and categorical values.
2. Check the expected schema and allowed target/category values.
3. Convert numerical columns using `pd.to_numeric`; unparseable values become missing.
4. Mark negative numeric values, nonpositive income/loan amount/term, and credit scores outside 300–900 as missing. These are explicit project assumptions rather than verified source rules.
5. Remove rows with no target; remove duplicate feature-and-target records while ignoring the identifier.
6. Save the cleaned data and an audit report.

Actual findings: no original missing cells, no duplicate records removed, and no missing target rows. **28 negative residential asset values** became missing. All **4,269 rows** remain.

Two processed CSV files serve different purposes:

- [`loan_approval_cleaned.csv`](data/processed/loan_approval_cleaned.csv) contains normalized original columns; the 28 invalid asset entries are empty cells.
- [`loan_approval_model_ready.csv`](data/processed/loan_approval_model_ready.csv) contains imputed, one-hot encoded inputs and the numeric target, with no missing feature values. Its transformer was fitted using the training split only. It is an inspection/export artifact; use `train.py` with the raw CSV to reproduce evaluation.

Median numeric imputation and most-frequent categorical imputation run inside the scikit-learn pipeline. Categories are one-hot encoded. No scaling is needed for tree threshold splits. The identifier and target never enter the feature transformer.

## 5. Training and leakage prevention

The cleaned data is split **80% training / 20% testing**, using stratification and `random_state=42`: **3,415 training rows** and **854 test rows**. The test set stays outside model selection.

`GridSearchCV` evaluates 40 parameter combinations across five shuffled stratified folds, for **200 cross-validation fits**, followed by refitting the winning pipeline on all training rows. Each fold fits its own imputers and encoder. Selection uses F1 for the Approved class.

| Parameter | Candidates | Selected |
|---|---|---|
| `criterion` | gini, entropy | gini |
| `max_depth` | 3, 5, 7, 10, None | None |
| `min_samples_leaf` | 1, 3, 5, 10 | 5 |

The tree recursively selects feature thresholds that reduce class impurity. Leaves output a class and the fraction of training examples assigned to each class. A minimum of five examples per leaf limits small, overly specific branches. The complete preprocessing pipeline and tree are saved together in `models/decision_tree.joblib`.

## 6. Measured results

| Metric | Result |
|---|---:|
| Training accuracy | 99.21% |
| Mean cross-validation Approved F1 | 98.50% |
| Cross-validation F1 standard deviation | 0.29 percentage points |
| Held-out test accuracy | **98.71%** |
| Held-out balanced accuracy | 98.42% |
| Held-out Approved F1 | 98.97% |
| Held-out ROC AUC | 0.9908 |
| Majority-class baseline accuracy | 62.18% |

| Class | Precision | Recall | F1 | Test examples |
|---|---:|---:|---:|---:|
| Rejected | 99.37% | 97.21% | 98.28% | 323 |
| Approved | 98.33% | 99.62% | 98.97% | 531 |

The model correctly classified **843 of 854** test examples. Nine Rejected applications were predicted Approved; two Approved applications were predicted Rejected. These are errors against the dataset's labels, not observed defaults.

The credit score accounts for approximately **83.28%** of impurity-based feature importance, followed by loan term (**8.59%**), loan amount (**3.78%**), and annual income (**2.97%**). Such importance indicates model usage, not causality; impurity importance can favor continuous features and correlated inputs can share importance unevenly.

![Held-out confusion matrix](results/confusion_matrix.png)

![Feature importance](results/feature_importance.png)

![Decision tree preview](results/decision_tree.png)

The tree image shows only the first three levels for readability. Full learned rules are saved in `results/decision_rules.txt`.

## 7. Predict new applications

The included `sample_applications.csv` contains five held-out feature rows for a runnable demonstration. To use your own data, provide the eleven feature columns listed above; omit the target. An optional identifier is preserved in the output but ignored by the model.

```powershell
python predict.py --input sample_applications.csv --output results/my_predictions.csv
```

The script validates required columns and categories, applies the same numeric validity assumptions, loads the saved preprocessing pipeline, and writes `prediction` and `approval_probability`. Blank feature cells are imputed using saved training statistics. Invalid category spellings produce an explicit error. Keep input values in the same units as the training CSV.

Run `train.py` before predicting if the model file is missing. Only load joblib files from trusted sources, since deserialization can execute code.

## 8. Files and outputs

```text
Loan_Approval_Prediction/
  README.md
  requirements.txt
  download_data.py
  train.py
  predict.py
  test_project.py
  sample_applications.csv
  data/
    raw/loan_approval_dataset.csv
    processed/loan_approval_cleaned.csv
    processed/loan_approval_model_ready.csv
  models/decision_tree.joblib
  results/
    cleaning_report.json
    metrics.json
    cv_results.csv
    split_assignments.csv
    test_predictions.csv
    new_predictions.csv
    feature_importance.csv
    decision_rules.txt
    confusion_matrix.png
    feature_importance.png
    decision_tree.png
```

`metrics.json` contains full-precision measurements and per-class statistics. `cv_results.csv` records every searched configuration. Split assignments make the train/test membership inspectable. `test_predictions.csv` records held-out labels, predictions, and probabilities.

## 9. Validation and limitations

The included checks exercise whitespace normalization, duplicate removal, invalid numeric handling, invalid target rejection, train-only median fitting, exclusion of identifier/target inputs, and prediction with missing features. The CLI sample prediction is also exercised during project verification.

Results describe one reproducible stratified holdout and training-only cross-validation. No temporal or external validation was performed. High accuracy on this source does not establish performance on another lender's applications. Available columns and labels do not establish demographic fairness. Missingness handling and valid ranges are documented assumptions. Future work could assess external data, probability calibration, pruning, and error costs using fresh validation data.
