"""The preprocessing + resampling + model pipeline.

Everything that "learns" from data (imputation medians, one-hot categories,
scaler min/max, SMOTE synthetic points) lives INSIDE this pipeline. Because a
scikit-learn/imblearn pipeline is fit only on the data passed to `.fit()`, when
we run cross-validation each fold fits its own transforms on its own training
part. That is what makes the evaluation leakage-free.

The original notebook fit the scaler and ran SMOTE as loose steps on the whole
training set once, and did WOE binning on the FULL dataset before splitting.
Both leak information across the split boundary.
"""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from . import config


def build_preprocessor() -> ColumnTransformer:
    """Impute + scale numerics, impute + one-hot categoricals."""
    numeric = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", MinMaxScaler()),
        ]
    )
    categorical = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            # handle_unknown='ignore' -> a category unseen in training (or the
            # 'XNA' gender edge case) becomes all-zeros instead of crashing.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric, config.NUMERIC_COLS),
            ("cat", categorical, config.CATEGORICAL_COLS),
        ]
    )


def build_pipeline(model, use_smote: bool = True) -> ImbPipeline:
    """Wrap preprocessing + optional SMOTE + a classifier into one estimator.

    SMOTE sits between preprocessing and the model. imblearn ensures it only
    runs during `.fit()` (on training folds) and never resamples test data.
    """
    steps = [("preprocess", build_preprocessor())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=config.RANDOM_STATE)))
    steps.append(("model", model))
    return ImbPipeline(steps=steps)
