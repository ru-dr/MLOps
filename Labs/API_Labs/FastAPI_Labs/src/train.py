import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import DecisionTreeClassifier

from data import SPECIES, load_data, split_data

# Resolve paths from this file, so training works from any working directory.
MODEL_DIR = Path(__file__).resolve().parent.parent / "model"
MODEL_PATH = MODEL_DIR / "iris_model.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"


def fit_model(X_train, y_train):
    """
    Train a Decision Tree Classifier and save the model to a file.
    Args:
        X_train (numpy.ndarray): Training features.
        y_train (numpy.ndarray): Training target values.
    Returns:
        DecisionTreeClassifier: The fitted model.
    """
    dt_classifier = DecisionTreeClassifier(max_depth=3, random_state=12)
    dt_classifier.fit(X_train, y_train)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(dt_classifier, MODEL_PATH)
    return dt_classifier


def evaluate_model(model, X_test, y_test):
    """
    Score the model on the held-out test set and save the metrics as JSON.
    Args:
        model: Fitted classifier.
        X_test (numpy.ndarray): Test features.
        y_test (numpy.ndarray): Test target values.
    Returns:
        dict: Test accuracy, per-class report and training metadata.
    """
    y_pred = model.predict(X_test)
    metrics = {
        "model": type(model).__name__,
        "params": {"max_depth": model.max_depth, "random_state": model.random_state},
        "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "test_size": int(len(y_test)),
        "per_class": classification_report(
            y_test, y_pred, target_names=SPECIES, output_dict=True
        ),
        "sklearn_version": sklearn.__version__,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    model = fit_model(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    print(f"Saved model to {MODEL_PATH}")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f} on {metrics['test_size']} samples")
