## Credit Card Fraud Detection

### Setup

1. Create a virtual environment and install dependencies:

```bash
cd /Users/snehagupta/Desktop/CreditCardFraudDetection
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Train

Run a quick baseline with Logistic Regression and class weights (no resampling):

```bash
python train.py --data-path data/creditcard.csv --model logreg --sampling none
```

Try Random Forest with random oversampling for potentially higher recall:

```bash
python train.py --data-path data/creditcard.csv --model rf --sampling oversample
```

Or try random undersampling:

```bash
python train.py --data-path data/creditcard.csv --model rf --sampling undersample
```

### Predict / Test on any CSV

Use the saved model to predict on the provided dataset or any other CSV with the same columns (feature names and order matching training). If the CSV contains a `Class` column, the script will also print metrics.

```bash
python predict.py --model-path models/model_rf__oversample.joblib --data-path data/creditcard.csv --out-path predictions.csv
```

- Custom CSVs must include the same feature columns used at training time (e.g., `Time`, `Amount`, `V1`..`V28`). Extra columns will be dropped; missing required columns will raise an error.
- You can set a custom decision threshold (default 0.5):

```bash
python predict.py --model-path models/model_rf__oversample.joblib --data-path data/creditcard.csv --threshold 0.4
```

### Outputs

- Trained models are saved in `models/`.
- Metrics and plots are saved in `reports/`.
- Predictions are saved to the specified `--out-path`.
