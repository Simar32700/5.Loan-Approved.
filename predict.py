"""Predict labels for an applicant CSV using the saved preprocessing and tree."""
import argparse
from pathlib import Path
import joblib
import pandas as pd
from train import ROOT, FEATURES, NUMERIC, CATEGORICAL


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'sample_applications.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/new_predictions.csv')
    args = parser.parse_args()
    data = pd.read_csv(args.input)
    data.columns = data.columns.str.strip()
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError(f'Missing applicant columns: {sorted(missing)}')
    for column in CATEGORICAL:
        data[column] = data[column].astype('string').str.strip().replace('', pd.NA)
        allowed = ['Graduate', 'Not Graduate'] if column == 'education' else ['Yes', 'No']
        if (data[column].notna() & ~data[column].isin(allowed)).any():
            raise ValueError(f'Invalid category in {column}; expected {allowed}')
        data[column] = data[column].astype(object).where(data[column].notna(), float('nan'))
    for column in NUMERIC:
        data[column] = pd.to_numeric(data[column], errors='coerce')
        invalid = data[column] < 0
        if column in ['income_annum', 'loan_amount', 'loan_term']:
            invalid |= data[column] == 0
        if column == 'cibil_score':
            invalid |= ~data[column].between(300, 900) & data[column].notna()
        data.loc[invalid, column] = float('nan')
    model = joblib.load(ROOT / 'models/decision_tree.joblib')
    data['prediction'] = pd.Series(model.predict(data[FEATURES])).map({0: 'Rejected', 1: 'Approved'})
    data['approval_probability'] = model.predict_proba(data[FEATURES])[:, 1]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(data[['prediction', 'approval_probability']].to_string(index=False))
    print(f'Saved: {args.output}')


if __name__ == '__main__':
    main()
