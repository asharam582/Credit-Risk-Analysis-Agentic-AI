"""Central configuration: paths, column groups, constants.

Keeping column definitions in one place means the data, pipeline, API, and
Streamlit app all agree on the schema. Change it here, everything follows.
"""
from pathlib import Path

# --- paths -----------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
TRAIN_CSV = DATA_DIR / "train.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"

# --- schema ----------------------------------------------------------------
TARGET = "credit_card_default"

# Identifiers carry no predictive signal and must be dropped (a model that
# "learns" from customer_id is memorising rows, not generalising).
ID_COLS = ["customer_id", "name"]

# Feature groups drive the ColumnTransformer in pipeline.py.
CATEGORICAL_COLS = ["gender", "owns_car", "owns_house", "occupation_type"]

NUMERIC_COLS = [
    "age",
    "no_of_children",
    "net_yearly_income",
    "no_of_days_employed",
    "total_family_members",
    "migrant_worker",
    "yearly_debt_payments",
    "credit_limit",
    "credit_limit_used(%)",
    "credit_score",
    "prev_defaults",
    "default_in_last_6months",
]

FEATURES = CATEGORICAL_COLS + NUMERIC_COLS

# --- reproducibility -------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.30
