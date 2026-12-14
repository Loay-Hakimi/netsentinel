"""Model factory for the classical baselines.

Two gradient/ensemble baselines that train in seconds-to-minutes on CPU:

- RandomForest (scikit-learn) — a strong, zero-tuning tabular baseline.
- XGBoost — gradient-boosted trees, usually the top classical tabular model.

Both expose the scikit-learn ``fit`` / ``predict`` / ``predict_proba`` API, so
the training and evaluation code treats every model uniformly. The neural
network lives in :mod:`netsentinel.nn` and exposes the same three methods.
"""

from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42


def build_random_forest() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
    )


def build_xgboost(num_classes: int) -> XGBClassifier:
    params = dict(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss" if num_classes > 2 else "logloss",
    )
    if num_classes > 2:
        params["objective"] = "multi:softprob"
        params["num_class"] = num_classes
    else:
        params["objective"] = "binary:logistic"
    return XGBClassifier(**params)


# Registry of classical model builders, keyed by CLI name.
CLASSICAL_BUILDERS = {
    "random_forest": lambda num_classes: build_random_forest(),
    "xgboost": lambda num_classes: build_xgboost(num_classes),
}
