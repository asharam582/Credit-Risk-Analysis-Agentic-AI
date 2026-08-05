"""Data loading and the train/test split.

CRITICAL DIFFERENCE FROM THE ORIGINAL NOTEBOOK
-----------------------------------------------
The original imputed missing values BEFORE splitting, and worse, imputed
`credit_score` / `yearly_debt_payments` with the median *grouped by the target*
(`credit_card_default`). Using the label to fill a feature is target leakage:
the model sees a hint of the answer baked into the inputs, so test scores look
better than they ever would in production.

Here we do the opposite:
  1. Load raw data, drop identifiers only.
  2. Split into train/test FIRST (nothing is fit yet).
  3. All imputation/encoding/scaling happens later inside a Pipeline that is
     fit on the training fold only (see pipeline.py). No target ever touches a
     feature transform.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_data(path=config.TRAIN_CSV) -> pd.DataFrame:
    """Load the raw CSV and drop identifier columns."""
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in config.ID_COLS if c in df.columns])
    return df


def split_data(df: pd.DataFrame):
    """Stratified train/test split done up front, before any fitting.

    Returns X_train, X_test, y_train, y_test.
    """
    X = df[config.FEATURES]
    y = df[config.TARGET]
    return train_test_split(
        X,
        y,
        test_size=config.TEST_SIZE,
        stratify=y,               # preserve the 92/8 class balance in both sides
        random_state=config.RANDOM_STATE,
    )
