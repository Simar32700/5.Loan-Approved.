"""Focused checks for cleaning, leakage boundaries, and saved inference."""
import unittest
import joblib
import pandas as pd
from train import ROOT, FEATURES, clean_data


class ProjectTests(unittest.TestCase):
    def test_cleaning_invalid_values_and_duplicates(self):
        raw = pd.read_csv(ROOT / 'data/raw/loan_approval_dataset.csv').head(2)
        raw.loc[0, ' residential_assets_value'] = -1
        raw.loc[0, ' education'] = ' Graduate  '
        raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
        cleaned, report = clean_data(raw)
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(report['duplicate_rows_removed'], 1)
        self.assertEqual(cleaned.loc[0, 'education'], 'Graduate')
        self.assertTrue(pd.isna(cleaned.loc[0, 'residential_assets_value']))

    def test_unknown_target_rejected(self):
        raw = pd.read_csv(ROOT / 'data/raw/loan_approval_dataset.csv').head(2)
        raw.loc[0, ' loan_status'] = 'Maybe'
        with self.assertRaises(ValueError):
            clean_data(raw)

    def test_split_and_training_median(self):
        data = pd.read_csv(ROOT / 'data/processed/loan_approval_cleaned.csv')
        split = pd.read_csv(ROOT / 'results/split_assignments.csv')
        self.assertFalse(split.loan_id.duplicated().any())
        train = data[data.loan_id.isin(split.loc[split.split == 'train', 'loan_id'])]
        model = joblib.load(ROOT / 'models/decision_tree.joblib')
        numeric = model.named_steps['preprocess'].named_transformers_['numeric']
        from train import NUMERIC
        self.assertEqual(list(numeric.named_steps['impute'].statistics_), list(train[NUMERIC].median()))
        self.assertNotIn('loan_id', model.feature_names_in_)
        self.assertNotIn('loan_status', model.feature_names_in_)

    def test_prediction_with_missing_values(self):
        model = joblib.load(ROOT / 'models/decision_tree.joblib')
        sample = pd.read_csv(ROOT / 'sample_applications.csv')
        sample.loc[0, 'education'] = float('nan')
        sample.loc[0, 'income_annum'] = float('nan')
        result = model.predict_proba(sample[FEATURES])
        self.assertEqual(result.shape, (5, 2))
        self.assertTrue(((result >= 0) & (result <= 1)).all())


if __name__ == '__main__':
    unittest.main()
