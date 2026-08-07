"""
model.py
Responsible for ONE thing: training, evaluating, saving, and loading the
classification model. Trains three candidates (Logistic Regression, Decision
Tree, Random Forest) as in the original notebook, and lets train.py pick
whichever scores highest on the held-out test set.
"""

import pickle

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

from src.utils import get_logger

logger = get_logger(__name__)


def train_logistic_regression(x_train, y_train) -> LogisticRegression:
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    logger.info("Trained Logistic Regression model")
    return model


def train_decision_tree(x_train, y_train) -> DecisionTreeClassifier:
    model = DecisionTreeClassifier(random_state=42)
    model.fit(x_train, y_train)
    logger.info("Trained Decision Tree model")
    return model


def train_random_forest(x_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(random_state=42)
    model.fit(x_train, y_train)
    logger.info("Trained Random Forest model")
    return model


def evaluate_model(model, x, y, label: str = "test") -> float:
    """Predict, log accuracy + confusion matrix, and return accuracy."""
    try:
        predictions = model.predict(x)
        acc = accuracy_score(y, predictions)
        cm = confusion_matrix(y, predictions)
        logger.info(f"{label} accuracy: {acc:.2%}")
        logger.info(f"{label} confusion matrix:\n{cm}")
        return acc
    except Exception as e:
        logger.error(f"Evaluation failed: {e}")
        raise


def save_model(model, scaler, feature_columns, path: str = "models/loan_model.pkl") -> None:
    """
    Save the model together with its scaler and feature column order.
    All three are required to make a correct live prediction later.
    """
    try:
        with open(path, "wb") as f:
            pickle.dump(
                {"model": model, "scaler": scaler, "feature_columns": feature_columns},
                f,
            )
        logger.info(f"Saved model + scaler + feature columns to '{path}'")
    except (OSError, IOError) as e:
        logger.error(f"Could not save model to '{path}': {e}")
        raise


def load_model(path: str = "models/loan_model.pkl") -> dict:
    try:
        with open(path, "rb") as f:
            payload = pickle.load(f)
        logger.info(f"Loaded model from '{path}'")
        return payload
    except FileNotFoundError:
        logger.error(f"No saved model found at '{path}'. Run train.py first.")
        raise
