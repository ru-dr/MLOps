from functools import lru_cache
from pathlib import Path

import joblib

# Resolve from this file, so the API works no matter where uvicorn is started.
MODEL_PATH = Path(__file__).resolve().parent.parent / "model" / "iris_model.pkl"


@lru_cache(maxsize=1)
def load_model():
    """Load the model from disk once and reuse it for every request."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run `python train.py` first."
        )
    return joblib.load(MODEL_PATH)


def predict_data(X):
    """
    Predict the class labels for the input data.
    Args:
        X (numpy.ndarray): Input data for which predictions are to be made.
    Returns:
        y_pred (numpy.ndarray): Predicted class labels.
    """
    return load_model().predict(X)


def predict_proba(X):
    """
    Predict class probabilities for the input data.
    Args:
        X (numpy.ndarray): Input data, one row per flower.
    Returns:
        numpy.ndarray: One row of class probabilities per input row.
    """
    return load_model().predict_proba(X)
