import argparse
import os
from typing import Tuple, Optional

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils import resample
import matplotlib.pyplot as plt
import seaborn as sns


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the credit card transactions dataset."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    df = pd.read_csv(csv_path)
    if "Class" not in df.columns:
        raise ValueError("Expected a 'Class' column indicating the label")
    return df


def split_features_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Split dataframe into features X and labels y."""
    X = df.drop(columns=["Class"])  # features include V1..V28, Time, Amount
    y = df["Class"].astype(int)
    return X, y


def random_undersample(X: pd.DataFrame, y: pd.Series, random_state: int) -> Tuple[pd.DataFrame, pd.Series]:
    """Downsample majority class to match minority size."""
    Xy = X.copy()
    Xy["Class"] = y.values
    class_counts = Xy["Class"].value_counts()
    if len(class_counts) != 2:
        return X, y
    minority_label = class_counts.idxmin()
    majority_label = class_counts.idxmax()
    n_minority = class_counts.min()
    df_min = Xy[Xy["Class"] == minority_label]
    df_maj = Xy[Xy["Class"] == majority_label]
    df_maj_down = df_maj.sample(n=n_minority, random_state=random_state)
    df_bal = pd.concat([df_min, df_maj_down], axis=0).sample(frac=1.0, random_state=random_state)
    return df_bal.drop(columns=["Class"]), df_bal["Class"].astype(int)


def random_oversample(X: pd.DataFrame, y: pd.Series, random_state: int) -> Tuple[pd.DataFrame, pd.Series]:
    """Upsample minority class to match majority size."""
    Xy = X.copy()
    Xy["Class"] = y.values
    class_counts = Xy["Class"].value_counts()
    if len(class_counts) != 2:
        return X, y
    minority_label = class_counts.idxmin()
    majority_label = class_counts.idxmax()
    n_majority = class_counts.max()
    df_min = Xy[Xy["Class"] == minority_label]
    df_maj = Xy[Xy["Class"] == majority_label]
    df_min_up = resample(
        df_min,
        replace=True,
        n_samples=n_majority,
        random_state=random_state,
    )
    df_bal = pd.concat([df_maj, df_min_up], axis=0).sample(frac=1.0, random_state=random_state)
    return df_bal.drop(columns=["Class"]), df_bal["Class"].astype(int)


def build_pipeline(
    model_name: str,
    sampling_strategy: str,
    random_state: int,
    n_estimators: int,
) -> Tuple[Pipeline, Optional[str]]:
    """Create sklearn pipeline and return it along with model tag suffix for saving."""
    # Configure classifier
    if model_name == "logreg":
        # Use class_weight when not resampling to alleviate imbalance
        class_weight: Optional[str] = None if sampling_strategy != "none" else "balanced"
        clf = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            class_weight=class_weight,
        )
    elif model_name == "rf":
        class_weight = None if sampling_strategy != "none" else "balanced_subsample"
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            class_weight=class_weight,
        )
    else:
        raise ValueError("Unsupported model. Choose from: 'logreg', 'rf'")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])

    return pipeline, None


def ensure_dirs():
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)


def plot_and_save_confusion_matrix(cm: np.ndarray, labels: Tuple[str, str], out_path: str) -> None:
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_and_save_roc_curve(model, X_test, y_test, out_path: str) -> Optional[float]:
    try:
        RocCurveDisplay.from_estimator(model, X_test, y_test)
        plt.title("ROC Curve")
        plt.tight_layout()
        plt.savefig(out_path)
        plt.close()
        # Also compute ROC AUC
        y_score = None
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_score = model.decision_function(X_test)
        if y_score is not None:
            return roc_auc_score(y_test, y_score)
    except Exception:
        pass
    return None


def main():
    parser = argparse.ArgumentParser(description="Credit Card Fraud Detection Trainer")
    parser.add_argument("--data-path", type=str, default="data/creditcard.csv", help="Path to creditcard.csv")
    parser.add_argument("--model", type=str, choices=["logreg", "rf"], default="logreg")
    parser.add_argument("--sampling", type=str, choices=["none", "oversample", "undersample"], default="none")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of trees for RandomForest")

    args = parser.parse_args()

    ensure_dirs()

    print("Loading dataset...")
    df = load_dataset(args.data_path)
    X, y = split_features_labels(df)

    print("Splitting train/test...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    # Apply optional resampling only on the training set
    if args.sampling == "undersample":
        print("Applying random undersampling on training data...")
        X_train, y_train = random_undersample(X_train, y_train, args.random_state)
    elif args.sampling == "oversample":
        print("Applying random oversampling on training data...")
        X_train, y_train = random_oversample(X_train, y_train, args.random_state)

    print(f"Building pipeline: model={args.model}, sampling={args.sampling}")
    pipeline, _ = build_pipeline(
        model_name=args.model,
        sampling_strategy=args.sampling,
        random_state=args.random_state,
        n_estimators=args.n_estimators,
    )

    print("Training model...")
    pipeline.fit(X_train, y_train)

    print("Evaluating...")
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=["genuine", "fraud"])
    cm = confusion_matrix(y_test, y_pred)

    print("\nClassification Report:\n")
    print(report)
    print("Confusion Matrix:\n", cm)

    # Save metrics and artifacts
    model_tag = f"{args.model}__{args.sampling}"
    model_path = os.path.join("models", f"model_{model_tag}.joblib")
    joblib.dump(pipeline, model_path)

    with open(os.path.join("reports", f"classification_report_{model_tag}.txt"), "w") as f:
        f.write(report)

    cm_path = os.path.join("reports", f"confusion_matrix_{model_tag}.png")
    plot_and_save_confusion_matrix(cm, ("genuine", "fraud"), cm_path)

    roc_path = os.path.join("reports", f"roc_curve_{model_tag}.png")
    roc_auc = plot_and_save_roc_curve(pipeline, X_test, y_test, roc_path)
    if roc_auc is not None:
        with open(os.path.join("reports", f"metrics_{model_tag}.txt"), "w") as f:
            f.write(f"ROC-AUC: {roc_auc:.5f}\n")

    print(f"\nSaved model to: {model_path}")
    print(f"Saved report to: reports/classification_report_{model_tag}.txt")
    print(f"Saved confusion matrix plot to: {cm_path}")
    if roc_auc is not None:
        print(f"Saved ROC curve to: {roc_path} (ROC-AUC={roc_auc:.5f})")


if __name__ == "__main__":
    main()
