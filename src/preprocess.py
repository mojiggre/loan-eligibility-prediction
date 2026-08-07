"""
preprocess.py
Responsible for ONE thing: turning the raw loan application data into a
clean, numeric, model-ready format. Mirrors the cleaning steps from the
original notebook:

    1. Impute missing values (mode for categoricals, median for numeric)
    2. Drop the Loan_ID column (not predictive)
    3. One-hot encode categorical columns
    4. Encode the target Y/N -> 1/0
    5. Scale numeric features with MinMaxScaler
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from src.utils import get_logger

logger = get_logger(__name__)

CATEGORICAL_COLS = ["Gender", "Married", "Dependents", "Education", "Self_Employed", "Property_Area"]
TARGET_COL = "Loan_Approved"


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values and drop the non-predictive ID column."""
    df = df.copy()

    try:
        df["Gender"] = df["Gender"].fillna("Male")
        df["Married"] = df["Married"].fillna(df["Married"].mode()[0])
        df["Dependents"] = df["Dependents"].fillna(df["Dependents"].mode()[0])
        df["Self_Employed"] = df["Self_Employed"].fillna(df["Self_Employed"].mode()[0])
        df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])
        df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
        df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

        if "Loan_ID" in df.columns:
            df = df.drop("Loan_ID", axis=1)

        missing_left = df.isnull().sum().sum()
        if missing_left > 0:
            logger.warning(f"{missing_left} missing values remain after imputation")
        else:
            logger.info("Missing values imputed successfully")

        return df

    except KeyError as e:
        logger.error(f"Expected column missing from data: {e}")
        raise


def encode_features(df: pd.DataFrame):
    """
    One-hot encode categorical columns and map the target Y/N -> 1/0.
    Returns (x, y, feature_columns) where feature_columns is the exact
    column order the model is trained on (needed later for live predictions).
    """
    df = df.copy()
    df = pd.get_dummies(df, columns=CATEGORICAL_COLS, dtype=int)
    df[TARGET_COL] = df[TARGET_COL].replace({"Y": 1, "N": 0}).astype(int)

    x = df.drop(TARGET_COL, axis=1)
    y = df[TARGET_COL]
    logger.info(f"Encoded features: {x.shape[1]} columns")
    return x, y, list(x.columns)


def split_and_scale(x, y, test_size: float = 0.2, random_state: int = 42):
    """
    Train/test split (stratified on target, since classes are imbalanced
    ~69/31) followed by Min-Max scaling fit on the training set only.
    """
    try:
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_size, random_state=random_state, stratify=y
        )
    except ValueError as e:
        logger.error(f"train_test_split failed: {e}")
        raise

    scaler = MinMaxScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    logger.info(f"Scaled features -> train: {x_train_scaled.shape}, test: {x_test_scaled.shape}")

    return x_train_scaled, x_test_scaled, y_train, y_test, scaler


def build_input_row(raw_input: dict, feature_columns: list, scaler: MinMaxScaler):
    """
    Turn a single raw user input (from the Streamlit form) into a scaled,
    correctly-ordered row the model can predict on.

    Parameters
    ----------
    raw_input : dict
        e.g. {"Gender": "Male", "Married": "Yes", "ApplicantIncome": 5000, ...}
    feature_columns : list
        The exact column names/order the model was trained on.
    scaler : MinMaxScaler
        The scaler fitted during training.
    """
    row_df = pd.DataFrame([raw_input])
    row_df = pd.get_dummies(row_df, columns=CATEGORICAL_COLS, dtype=int)
    # Add any missing dummy columns (categories not chosen by the user) as 0,
    # and drop/reorder to match exactly what the model expects.
    row_df = row_df.reindex(columns=feature_columns, fill_value=0)
    scaled = scaler.transform(row_df)
    return scaled
