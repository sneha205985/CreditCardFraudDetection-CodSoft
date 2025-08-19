import argparse
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report


def load_model(model_path: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at: {model_path}")
    return joblib.load(model_path)


def load_input(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Input CSV not found at: {csv_path}")
    return pd.read_csv(csv_path)


def align_columns(df: pd.DataFrame, model) -> pd.DataFrame:
    # Try to use sklearn's learned feature_names_in_ for alignment if available
    feature_names: Optional[np.ndarray] = getattr(model, "feature_names_in_", None)
    if feature_names is None and hasattr(model, "named_steps") and "clf" in model.named_steps:
        feature_names = getattr(model.named_steps["clf"], "feature_names_in_", None)
    if feature_names is None and hasattr(model, "named_steps") and "scaler" in model.named_steps:
        feature_names = getattr(model.named_steps["scaler"], "feature_names_in_", None)

    if feature_names is None:
        # Fall back: assume current df columns are correct
        return df

    missing = [c for c in feature_names if c not in df.columns]
    extra = [c for c in df.columns if c not in feature_names]
    if missing:
        raise ValueError(
            "Input is missing required columns: " + ", ".join(missing)
        )
    if extra:
        # Drop extra columns not used by the model
        df = df.drop(columns=extra)

    # Reorder to match training order
    return df.loc[:, list(feature_names)]


def main():
    parser = argparse.ArgumentParser(description="Run predictions using a saved fraud detection model")
    parser.add_argument("--model-path", type=str, required=True, help="Path to saved .joblib model")
    parser.add_argument("--data-path", type=str, required=True, help="Path to input CSV. If it contains 'Class', metrics will be computed.")
    parser.add_argument("--out-path", type=str, default="predictions.csv", help="Where to save predictions CSV")
    parser.add_argument("--threshold", type=float, default=0.5, help="Decision threshold for positive class if probabilities available")

    args = parser.parse_args()

    model = load_model(args.model_path)
    df = load_input(args.data_path)

    has_label = "Class" in df.columns
    y_true = df["Class"].astype(int) if has_label else None
    X = df.drop(columns=["Class"]) if has_label else df.copy()

    # Align columns/order to model
    X_aligned = align_columns(X, model)

    # Predict probabilities if available
    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_aligned)[:, 1]
        except Exception:
            y_proba = None

    if y_proba is not None:
        y_pred = (y_proba >= args.threshold).astype(int)
    else:
        y_pred = model.predict(X_aligned)

    # Save predictions
    out_df = df.copy()
    if y_proba is not None:
        out_df["fraud_prob"] = y_proba
    out_df["fraud_pred"] = y_pred
    out_df.to_csv(args.out_path, index=False)

    print(f"Saved predictions to: {args.out_path}")

    # If labels provided, print metrics
    if has_label:
        print("\nEvaluation on provided data:")
        print(classification_report(y_true, y_pred, target_names=["genuine", "fraud"]))


if __name__ == "__main__":
    main()
