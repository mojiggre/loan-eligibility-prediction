"""
train.py
Orchestrates the full loan eligibility pipeline:

    load -> clean -> encode -> split & scale
    -> train 3 candidate models -> evaluate -> save the best one

Run once from the project root before running the Streamlit app:

    python train.py
"""

from src.data_loader import load_data
from src.preprocess import clean_data, encode_features, split_and_scale
from src.model import (
    train_logistic_regression,
    train_decision_tree,
    train_random_forest,
    evaluate_model,
    save_model,
)
from src.utils import get_logger

logger = get_logger(__name__)

DATA_PATH = "data/credit.csv"
MODEL_PATH = "models/loan_model.pkl"


def main():
    logger.info("Starting Loan Eligibility model training pipeline")

    df = load_data(DATA_PATH)
    df = clean_data(df)
    x, y, feature_columns = encode_features(df)
    x_train, x_test, y_train, y_test, scaler = split_and_scale(x, y)

    candidates = {
        "Logistic Regression": train_logistic_regression(x_train, y_train),
        "Decision Tree": train_decision_tree(x_train, y_train),
        "Random Forest": train_random_forest(x_train, y_train),
    }

    scores = {}
    for name, model in candidates.items():
        evaluate_model(model, x_train, y_train, label=f"{name} - train")
        acc = evaluate_model(model, x_test, y_test, label=f"{name} - test")
        scores[name] = acc

    best_name = max(scores, key=scores.get)
    best_model = candidates[best_name]
    logger.info(f"Best model: {best_name} (test accuracy {scores[best_name]:.2%})")

    save_model(best_model, scaler, feature_columns, path=MODEL_PATH)
    logger.info("Training pipeline complete. Model ready for the Streamlit app.")


if __name__ == "__main__":
    main()
