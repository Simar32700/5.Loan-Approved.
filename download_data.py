"""Download the public Kaggle archive and extract only its expected CSV."""
from io import BytesIO
from urllib.request import urlopen
from zipfile import ZipFile
from train import ROOT

URL = 'https://www.kaggle.com/api/v1/datasets/download/architsharma01/loan-approval-prediction-dataset'

if __name__ == '__main__':
    with urlopen(URL, timeout=120) as response:
        archive = response.read()
    with ZipFile(BytesIO(archive)) as zipped:
        csv = zipped.read('loan_approval_dataset.csv')
    target = ROOT / 'data/raw/loan_approval_dataset.csv'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(csv)
    print(f'Downloaded {len(csv):,} bytes to {target}')
