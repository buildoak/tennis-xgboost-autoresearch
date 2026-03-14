"""XGBoost model training, evaluation, and report generation.

Single model type: XGBoost. No MLP, no RandomForest, no DecisionTree.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from tennis_predict.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_RANDOM_STATE,
    META_COLUMNS,
    TARGET_COLUMN,
)
from tennis_predict.data import event_slice


def build_xgboost_classifier(random_state: int) -> Any:
    """Create an XGBClassifier with sensible defaults."""
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise RuntimeError(
            "XGBoost could not be loaded. On macOS the wheel needs libomp. "
            "Install it with `brew install libomp` or point `DYLD_LIBRARY_PATH` "
            "at a directory containing `libomp.dylib`."
        ) from exc

    return XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        min_child_weight=5,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
    )


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Return all columns that are not meta/label columns."""
    meta = set(META_COLUMNS)
    return [column for column in frame.columns if column not in meta]


def numeric_columns(frame: pd.DataFrame) -> list[str]:
    """Return numeric feature columns (excluding categoricals)."""
    feature_set = set(feature_columns(frame))
    return [
        column for column in frame.columns
        if column in feature_set and column not in CATEGORICAL_FEATURES
    ]


def build_preprocessor(frame: pd.DataFrame) -> ColumnTransformer:
    """Build sklearn preprocessor: median imputation for numeric, one-hot for categorical."""
    numeric_features = numeric_columns(frame)
    categorical_features = [
        column for column in CATEGORICAL_FEATURES if column in frame.columns
    ]
    return ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                numeric_features,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model(
    frame: pd.DataFrame,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline:
    """Build the XGBoost pipeline (preprocessor + classifier)."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(frame)),
            ("model", build_xgboost_classifier(random_state)),
        ]
    )


def split_frame(
    features: pd.DataFrame,
    cutoff_date: str,
    test_event: str,
    test_year: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split features into train (before cutoff) and test (specific event)."""
    cutoff = pd.Timestamp(cutoff_date)
    train = features.loc[features["match_date"] <= cutoff].copy()
    test = event_slice(features, test_event, test_year)
    if train.empty:
        raise ValueError("Training split is empty. Check the cutoff date.")
    if test.empty:
        raise ValueError("Test split is empty. Check the event name and year.")
    return train, test


def evaluate_model(
    model: Pipeline,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """Fit model on train data and evaluate on test data."""
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1].astype(float)
    predictions = (probabilities >= 0.5).astype(int)
    scores = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "roc_auc": float(roc_auc_score(y_test, probabilities))
        if len(np.unique(y_test)) > 1
        else float("nan"),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "log_loss": float(log_loss(y_test, probabilities, labels=[0, 1])),
    }
    return scores


def extract_feature_importances(model: Pipeline) -> pd.DataFrame | None:
    """Extract feature importance from fitted XGBoost model."""
    estimator = model.named_steps["model"]
    if not hasattr(estimator, "feature_importances_"):
        return None
    preprocessor = model.named_steps["preprocessor"]
    feature_names = preprocessor.get_feature_names_out()
    importances = estimator.feature_importances_
    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    """Convert DataFrame to markdown table."""
    headers = list(frame.columns)
    header_row = "| " + " | ".join(headers) + " |"
    separator_row = "| " + " | ".join(["---"] * len(headers)) + " |"
    data_rows = [
        "| " + " | ".join(str(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    ]
    return "\n".join([header_row, separator_row, *data_rows])


def markdown_report(
    summary: dict[str, Any],
    scores: dict[str, float],
    feature_importances: pd.DataFrame | None,
) -> str:
    """Generate a markdown report for a training run."""
    tour = summary["tour"].upper()
    lines = [
        f"# {tour} XGBoost Report",
        "",
        f"- tour: `{summary['tour']}`",
        f"- train rows: `{summary['train_rows']}`",
        f"- test rows: `{summary['test_rows']}`",
        f"- cutoff date: `{summary['cutoff_date']}`",
        f"- test event: `{summary['test_event']}` ({summary['test_year']})",
        "",
        "## Metrics",
        "",
        f"| metric | value |",
        f"| --- | --- |",
    ]
    for metric, value in scores.items():
        lines.append(f"| {metric} | {value:.4f} |")

    if feature_importances is not None and not feature_importances.empty:
        lines.extend([
            "",
            "## Top 20 Features",
            "",
            dataframe_to_markdown(feature_importances.head(20)),
        ])
    return "\n".join(lines)


def train_and_report(
    features: pd.DataFrame,
    models_dir: Path,
    tour: str,
    cutoff_date: str,
    test_event: str,
    test_year: int,
) -> dict[str, Any]:
    """Train XGBoost, evaluate, save model + metrics + report.

    Returns dict with summary, scores, and feature_importances.
    """
    train, test = split_frame(
        features,
        cutoff_date=cutoff_date,
        test_event=test_event,
        test_year=test_year,
    )
    feat_cols = feature_columns(train)
    x_train = train[feat_cols]
    y_train = train[TARGET_COLUMN].astype(int)
    x_test = test[feat_cols]
    y_test = test[TARGET_COLUMN].astype(int)

    models_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(features)
    scores = evaluate_model(model, x_train, y_train, x_test, y_test)

    # Save model
    joblib.dump(model, models_dir / "model.joblib")

    # Feature importances
    importances = extract_feature_importances(model)
    if importances is not None:
        importances.to_csv(models_dir / "feature_importance.csv", index=False)

    # Predictions
    probabilities = model.predict_proba(x_test)[:, 1].astype(float)
    prediction_frame = test[
        ["match_id", "match_date", "tourney_name", "surface", "round",
         "player_a_name", "player_b_name", "winner_name", "label"]
    ].copy()
    prediction_frame["prob_player_a_wins"] = probabilities
    prediction_frame["predicted_label"] = (probabilities >= 0.5).astype(int)
    prediction_frame["predicted_winner"] = np.where(
        prediction_frame["predicted_label"] == 1,
        prediction_frame["player_a_name"],
        prediction_frame["player_b_name"],
    )
    prediction_frame.to_csv(models_dir / "predictions.csv", index=False)

    # Summary
    summary = {
        "tour": tour,
        "cutoff_date": cutoff_date,
        "test_event": test_event,
        "test_year": test_year,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
    }
    metrics_output = {"summary": summary, "scores": scores}
    (models_dir / "metrics.json").write_text(
        json.dumps(metrics_output, indent=2), encoding="utf-8"
    )
    (models_dir / "report.md").write_text(
        markdown_report(summary, scores, importances), encoding="utf-8"
    )

    return {"summary": summary, "scores": scores, "feature_importances": importances}
