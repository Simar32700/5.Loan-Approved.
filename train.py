"""Clean the Kaggle data, tune a decision tree, and save reproducible reports."""
import json
import hashlib
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, classification_report,
                             ConfusionMatrixDisplay, f1_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

ROOT = Path(__file__).resolve().parent
NUMERIC = ['no_of_dependents', 'income_annum', 'loan_amount', 'loan_term',
           'cibil_score', 'residential_assets_value', 'commercial_assets_value',
           'luxury_assets_value', 'bank_asset_value']
CATEGORICAL = ['education', 'self_employed']
FEATURES = NUMERIC + CATEGORICAL


def clean_data(raw):
    """Deterministic cleaning only; learned imputations belong in the pipeline."""
    data = raw.copy()
    data.columns = data.columns.str.strip()
    required = FEATURES + ['loan_id', 'loan_status']
    if set(data.columns) != set(required):
        raise ValueError('CSV columns do not match the expected Kaggle schema.')
    for column in CATEGORICAL + ['loan_status']:
        data[column] = data[column].astype('string').str.strip().replace('', pd.NA)
    for column in NUMERIC + ['loan_id']:
        data[column] = pd.to_numeric(data[column], errors='coerce')
    for column, allowed in {'education': ['Graduate', 'Not Graduate'],
                            'self_employed': ['Yes', 'No'],
                            'loan_status': ['Approved', 'Rejected']}.items():
        invalid = data[column].notna() & ~data[column].isin(allowed)
        if invalid.any():
            raise ValueError(f'Unexpected values in {column}')
    # Negative asset values occur in this source; flag as missing rather than
    # inventing a replacement. Training-only median imputation handles them.
    invalid_counts = {}
    for column in NUMERIC:
        invalid = data[column] < 0
        if column in ['income_annum', 'loan_amount', 'loan_term']:
            invalid |= data[column] == 0
        if column == 'cibil_score':
            invalid |= ~data[column].between(300, 900) & data[column].notna()
        invalid_counts[column] = int(invalid.sum())
        data.loc[invalid, column] = float('nan')
    before = len(data)
    data = data.dropna(subset=['loan_status'])
    missing_target = before - len(data)
    # Exclude the identifier from duplicate detection and model inputs.
    duplicates = int(data.duplicated(subset=FEATURES + ['loan_status']).sum())
    data = data.drop_duplicates(subset=FEATURES + ['loan_status']).reset_index(drop=True)
    for column in CATEGORICAL:
        data[column] = data[column].astype(object).where(data[column].notna(), float('nan'))
    report = {'raw_rows': len(raw), 'cleaned_rows': len(data),
              'missing_target_rows_removed': missing_target,
              'duplicate_rows_removed': duplicates,
              'invalid_numeric_values_set_missing': invalid_counts,
              'missing_after_cleaning': data.isna().sum().to_dict(),
              'class_counts': data.loan_status.value_counts().to_dict()}
    return data, report


def main():
    for folder in ['data/processed', 'models', 'results']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    source = ROOT / 'data/raw/loan_approval_dataset.csv'
    data, cleaning = clean_data(pd.read_csv(source))
    cleaning['raw_csv_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    data.to_csv(ROOT / 'data/processed/loan_approval_cleaned.csv', index=False)
    (ROOT / 'results/cleaning_report.json').write_text(json.dumps(cleaning, indent=2))
    X, y = data[FEATURES], data.loan_status.map({'Rejected': 0, 'Approved': 1})
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    numeric = Pipeline([('impute', SimpleImputer(strategy='median'))])
    categorical = Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                            ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    preprocessing = ColumnTransformer([('numeric', numeric, NUMERIC),
                                       ('categorical', categorical, CATEGORICAL)])
    pipeline = Pipeline([('preprocess', preprocessing),
                         ('tree', DecisionTreeClassifier(random_state=42))])
    grid = {'tree__max_depth': [3, 5, 7, 10, None],
            'tree__min_samples_leaf': [1, 3, 5, 10],
            'tree__criterion': ['gini', 'entropy']}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    search = GridSearchCV(pipeline, grid, scoring='f1', cv=cv, n_jobs=1)
    search.fit(X_train, y_train)
    model = search.best_estimator_
    ready = pd.DataFrame(model.named_steps['preprocess'].transform(X),
                         columns=model.named_steps['preprocess'].get_feature_names_out())
    ready['loan_status'] = y.to_numpy()
    ready.to_csv(ROOT / 'data/processed/loan_approval_model_ready.csv', index=False)
    predicted = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    baseline = DummyClassifier(strategy='most_frequent').fit(X_train, y_train)
    metrics = {'train_rows': len(X_train), 'test_rows': len(X_test),
               'positive_class': 'Approved (1)', 'best_parameters': search.best_params_,
               'cv_best_mean_f1': search.best_score_,
               'cv_best_std_f1': float(search.cv_results_['std_test_score'][search.best_index_]),
               'train_accuracy': accuracy_score(y_train, model.predict(X_train)),
               'test_accuracy': accuracy_score(y_test, predicted),
               'test_balanced_accuracy': balanced_accuracy_score(y_test, predicted),
               'test_f1': f1_score(y_test, predicted),
               'test_roc_auc': roc_auc_score(y_test, probabilities),
               'baseline_test_accuracy': accuracy_score(y_test, baseline.predict(X_test)),
               'classification_report': classification_report(y_test, predicted,
                   target_names=['Rejected', 'Approved'], output_dict=True)}
    (ROOT / 'results/metrics.json').write_text(json.dumps(metrics, indent=2))
    pd.DataFrame(search.cv_results_).to_csv(ROOT / 'results/cv_results.csv', index=False)
    predictions = data.loc[X_test.index, ['loan_id']].copy()
    predictions['actual'] = y_test.map({0: 'Rejected', 1: 'Approved'})
    predictions['predicted'] = pd.Series(predicted, index=X_test.index).map({0: 'Rejected', 1: 'Approved'})
    predictions['approval_probability'] = probabilities
    predictions.to_csv(ROOT / 'results/test_predictions.csv', index=False)
    pd.DataFrame({'loan_id': data.loan_id, 'split': ['train' if i in X_train.index else 'test' for i in data.index]}).to_csv(ROOT / 'results/split_assignments.csv', index=False)
    names = model.named_steps['preprocess'].get_feature_names_out()
    tree = model.named_steps['tree']
    importance = pd.Series(tree.feature_importances_, index=names).sort_values(ascending=False)
    importance.rename('importance').to_csv(ROOT / 'results/feature_importance.csv')
    (ROOT / 'results/decision_rules.txt').write_text(export_text(tree, feature_names=list(names)))
    ConfusionMatrixDisplay.from_predictions(y_test, predicted, display_labels=['Rejected', 'Approved'], cmap='Blues')
    plt.title('Decision tree: held-out test set')
    plt.tight_layout()
    plt.savefig(ROOT / 'results/confusion_matrix.png', dpi=160)
    plt.close()
    importance.sort_values().plot.barh(figsize=(9, 6), title='Decision tree feature importance')
    plt.tight_layout()
    plt.savefig(ROOT / 'results/feature_importance.png', dpi=160)
    plt.close()
    plt.figure(figsize=(22, 10))
    plot_tree(tree, feature_names=list(names), class_names=['Rejected', 'Approved'],
              max_depth=3, filled=True, rounded=True, fontsize=8)
    plt.title('Decision tree preview (first 3 levels; full rules in decision_rules.txt)')
    plt.savefig(ROOT / 'results/decision_tree.png', dpi=160, bbox_inches='tight')
    plt.close()
    joblib.dump(model, ROOT / 'models/decision_tree.joblib')
    X_test.head(5).to_csv(ROOT / 'sample_applications.csv', index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
