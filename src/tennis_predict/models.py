"""XGBoost model training, evaluation, and report generation.

Single model type: XGBoost. No MLP, no RandomForest, no DecisionTree.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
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
from tennis_predict.data import date_slice, event_slice


DEFAULT_XGBOOST_PARAMS: dict[str, float | int] = {
    "n_estimators": 500,
    "max_depth": 4,
    "learning_rate": 0.05,
    "subsample": 0.85,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "min_child_weight": 5,
}

XGBOOST_PARAMS_BY_TOUR: dict[str, dict[str, float | int]] = {
    # ATP benefitted from a slower, deeper model with a small split penalty.
    "atp": {
        "n_estimators": 900,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "reg_lambda": 1.0,
        "min_child_weight": 5,
        "gamma": 0.15,
    },
    # WTA responded better to a denser depth-4 model with mild L1 regularization.
    "wta": {
        "n_estimators": 800,
        "max_depth": 4,
        "learning_rate": 0.04,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "reg_lambda": 1.0,
        "min_child_weight": 3,
        "reg_alpha": 0.1,
    },
}

ENSEMBLE_SPECS_BY_TOUR: dict[str, tuple[tuple[float, dict[str, float | int]], ...]] = {
    "atp": (
        (1.0, XGBOOST_PARAMS_BY_TOUR["atp"]),
    ),
    "wta": (
        (1.0, XGBOOST_PARAMS_BY_TOUR["wta"]),
    ),
}


ATP_RELIABILITY_BASES: tuple[str, ...] = (
    "career_matches",
    "surface_matches",
    "season_matches",
    "season_surface_matches",
    "tourney_matches",
    "matches_last_14_days",
    "matches_last_30_days",
    "days_since_last_match",
    "days_since_last_surface_match",
    "days_since_last_tourney_match",
)


FEATURE_PREFIX_EXCLUSIONS_BY_TOUR: dict[str, tuple[str, ...]] = {
    # Entry-status flags helped the WTA slice but added noise on ATP.
    "atp": ("entry_",),
    # Current-season, streak, and handedness history features lifted ATP but
    # added noise on the smaller WTA slice.
    "wta": (
        "season_",
        "current_streak",
        "surface_streak",
        "hand_",
        "vs_opp_hand_",
        "surface_vs_opp_hand_",
    ),
}


@dataclass(frozen=True)
class WeightedEstimatorSpec:
    """Weighted XGBoost estimator definition for soft-voting ensembles."""

    weight: float
    params: dict[str, float | int]


@dataclass(frozen=True)
class SegmentBlendSpec:
    """Ordered segment specialist blended against the global model.

    Conditions may reference context columns kept in the model input frame for
    masking only, even when those columns are excluded from the fitted feature
    matrix (for example ``tourney_name``).
    """

    conditions: tuple[tuple[str, str], ...]
    global_weight: float
    params: dict[str, float | int]

    @classmethod
    def single(
        cls,
        column: str,
        value: str,
        global_weight: float,
        params: dict[str, float | int],
    ) -> SegmentBlendSpec:
        """Build a specialist keyed off a single categorical condition."""
        return cls(
            conditions=((column, value),),
            global_weight=global_weight,
            params=params,
        )


SEGMENT_BLEND_SPECS_BY_TOUR: dict[str, tuple[SegmentBlendSpec, ...]] = {
    # The ATP global model now outranks the clay specialist on the 2026 slice,
    # so only the lower-tier and Australian Open specialists remain active.
    "atp": (
        SegmentBlendSpec.single(
            column="tourney_level",
            value="250",
            global_weight=0.86,
            params={
                "n_estimators": 1000,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_level",
            value="500",
            global_weight=0.56,
            params={
                "n_estimators": 1000,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_level",
            value="A",
            global_weight=0.0,
            params={
                "n_estimators": 800,
                "max_depth": 3,
                "learning_rate": 0.04,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "min_child_weight": 3,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec(
            conditions=(
                ("surface", "Clay"),
                ("round", "R16"),
            ),
            global_weight=0.1,
            params={
                "n_estimators": 1200,
                "max_depth": 4,
                "learning_rate": 0.025,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "min_child_weight": 5,
                "gamma": 0.1,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Delray Beach",
            global_weight=0.0,
            params={
                "n_estimators": 1000,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Rio de Janeiro",
            global_weight=0.4,
            params={
                "n_estimators": 800,
                "max_depth": 3,
                "learning_rate": 0.04,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "min_child_weight": 3,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Adelaide",
            global_weight=0.4,
            params={
                "n_estimators": 1200,
                "max_depth": 4,
                "learning_rate": 0.025,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "min_child_weight": 5,
                "gamma": 0.1,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Santiago",
            global_weight=0.0,
            params={
                "n_estimators": 900,
                "max_depth": 5,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.0,
                "min_child_weight": 5,
                "gamma": 0.15,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Doha",
            global_weight=0.4,
            params={
                "n_estimators": 1000,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Hong Kong",
            global_weight=0.5,
            params={
                "n_estimators": 1000,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Buenos Aires",
            global_weight=0.0,
            params={
                "n_estimators": 1000,
                "max_depth": 4,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.5,
                "min_child_weight": 4,
                "gamma": 0.05,
            },
        ),
        SegmentBlendSpec.single(
            column="round",
            value="F",
            global_weight=0.0,
            params={
                "n_estimators": 900,
                "max_depth": 5,
                "learning_rate": 0.03,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "reg_lambda": 1.0,
                "min_child_weight": 5,
                "gamma": 0.15,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Adelaide",
            global_weight=0.25,
            params={
                "n_estimators": 1200,
                "max_depth": 4,
                "learning_rate": 0.025,
                "subsample": 0.85,
                "colsample_bytree": 0.8,
                "reg_lambda": 2.0,
                "min_child_weight": 5,
                "gamma": 0.1,
            },
        ),
    ),
    # The 2026 WTA slice stays hard-court dominated, but the best ranking came
    # from leaning harder on the R32 and I-level specialists within that pool,
    # plus explicit I-level R32 overrides layered on top of the hard-court base.
    "wta": (
        SegmentBlendSpec.single(
            column="surface",
            value="Hard",
            global_weight=0.0,
            params={
                "n_estimators": 1200,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec.single(
            column="round",
            value="R32",
            global_weight=0.4,
            params={
                "n_estimators": 1000,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_level",
            value="I",
            global_weight=0.0,
            params={
                "n_estimators": 900,
                "max_depth": 3,
                "learning_rate": 0.035,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.2,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec(
            conditions=(
                ("surface", "Hard"),
                ("tourney_level", "I"),
                ("round", "R32"),
            ),
            global_weight=0.25,
            params={
                "n_estimators": 1000,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec(
            conditions=(
                ("tourney_level", "I"),
                ("round", "R32"),
            ),
            global_weight=0.5,
            params={
                "n_estimators": 800,
                "max_depth": 3,
                "learning_rate": 0.04,
                "subsample": 0.9,
                "colsample_bytree": 0.95,
                "reg_lambda": 1.25,
                "reg_alpha": 0.1,
                "min_child_weight": 3,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Indian Wells",
            global_weight=0.5,
            params={
                "n_estimators": 800,
                "max_depth": 4,
                "learning_rate": 0.04,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.0,
                "min_child_weight": 3,
                "reg_alpha": 0.1,
            },
        ),
        SegmentBlendSpec.single(
            column="tourney_name",
            value="Abu Dhabi",
            global_weight=0.7,
            params={
                "n_estimators": 1200,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec(
            conditions=(
                ("tourney_name", "Hobart"),
                ("round", "R16"),
            ),
            global_weight=0.1,
            params={
                "n_estimators": 1000,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
        SegmentBlendSpec(
            conditions=(
                ("tourney_name", "Dubai"),
                ("round", "R64"),
            ),
            global_weight=0.0,
            params={
                "n_estimators": 1200,
                "max_depth": 3,
                "learning_rate": 0.03,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "reg_lambda": 1.5,
                "reg_alpha": 0.15,
                "min_child_weight": 4,
                "gamma": 0.0,
            },
        ),
    ),
}


class WeightedXGBoostEnsemble(BaseEstimator, ClassifierMixin):
    """Shared-preprocessor weighted ensemble of XGBoost classifiers."""

    def __init__(
        self,
        preprocessor: ColumnTransformer,
        estimators: tuple[WeightedEstimatorSpec, ...],
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.preprocessor = preprocessor
        self.estimators = estimators
        self.random_state = random_state

    def fit(self, x: pd.DataFrame, y: pd.Series) -> WeightedXGBoostEnsemble:
        """Fit the shared preprocessor once, then train each weighted model."""
        self.preprocessor_ = clone(self.preprocessor)
        transformed = self.preprocessor_.fit_transform(x)
        self.estimators_ = []
        weights = []
        for spec in self.estimators:
            estimator = build_xgboost_classifier(
                self.random_state,
                params_override=spec.params,
            )
            estimator.fit(transformed, y)
            self.estimators_.append(estimator)
            weights.append(spec.weight)
        self.weights_ = np.asarray(weights, dtype=float)
        self.weights_ = self.weights_ / self.weights_.sum()
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Average per-class probabilities across ensemble members."""
        transformed = self.preprocessor_.transform(x)
        probabilities = np.stack(
            [estimator.predict_proba(transformed) for estimator in self.estimators_],
            axis=0,
        )
        return np.tensordot(self.weights_, probabilities, axes=(0, 0))

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict labels using a 0.5 threshold on the averaged probability."""
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

    @property
    def primary_estimator_(self) -> Any:
        """Return the highest-weight model for diagnostics and importances."""
        return self.estimators_[int(np.argmax(self.weights_))]


class SegmentBlendModel(BaseEstimator, ClassifierMixin):
    """Blend a global model with ordered segment-specific specialists."""

    def __init__(
        self,
        tour: str,
        specs: tuple[SegmentBlendSpec, ...],
        random_state: int = DEFAULT_RANDOM_STATE,
    ) -> None:
        self.tour = tour
        self.specs = specs
        self.random_state = random_state

    @staticmethod
    def segment_mask(
        x: pd.DataFrame,
        conditions: tuple[tuple[str, str], ...],
    ) -> pd.Series:
        """Return the rows matching all specialist conditions."""
        mask = pd.Series(True, index=x.index)
        for column, value in conditions:
            mask &= x[column] == value
        return mask

    def fit(self, x: pd.DataFrame, y: pd.Series) -> SegmentBlendModel:
        """Fit the shared global model plus any configured segment specialists."""
        self.global_model_ = build_global_model(
            x,
            tour=self.tour,
            random_state=self.random_state,
        )
        self.global_model_.fit(x, y)
        self.segment_models_: list[tuple[SegmentBlendSpec, Pipeline]] = []

        for spec in self.specs:
            segment_mask = self.segment_mask(x, spec.conditions)
            if not segment_mask.any():
                continue
            segment_x = x.loc[segment_mask]
            segment_y = y.loc[segment_mask]
            specialist = build_single_xgboost_pipeline(
                segment_x,
                self.random_state,
                params_override=spec.params,
                tour=self.tour,
            )
            specialist.fit(segment_x, segment_y)
            self.segment_models_.append((spec, specialist))
        return self

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        """Blend global probabilities with matching segment specialists."""
        probabilities = self.global_model_.predict_proba(x).astype(float, copy=True)
        for spec, model in self.segment_models_:
            segment_mask = self.segment_mask(x, spec.conditions).to_numpy()
            if not segment_mask.any():
                continue
            segment_probs = model.predict_proba(x.loc[segment_mask])[:, 1].astype(float)
            probabilities[segment_mask, 1] = (
                spec.global_weight * probabilities[segment_mask, 1]
                + (1.0 - spec.global_weight) * segment_probs
            )
            probabilities[segment_mask, 0] = 1.0 - probabilities[segment_mask, 1]
        return probabilities

    def predict(self, x: pd.DataFrame) -> np.ndarray:
        """Predict labels using a 0.5 threshold on blended probabilities."""
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)

    @property
    def primary_model_(self) -> Pipeline | WeightedXGBoostEnsemble:
        """Use the global model for diagnostics and feature importances."""
        return self.global_model_


def build_xgboost_classifier(
    random_state: int,
    tour: str | None = None,
    params_override: dict[str, float | int] | None = None,
) -> Any:
    """Create an XGBClassifier with sensible defaults."""
    try:
        from xgboost import XGBClassifier
    except Exception as exc:
        raise RuntimeError(
            "XGBoost could not be loaded. On macOS the wheel needs libomp. "
            "Install it with `brew install libomp` or point `DYLD_LIBRARY_PATH` "
            "at a directory containing `libomp.dylib`."
        ) from exc

    params = DEFAULT_XGBOOST_PARAMS.copy()
    if tour is not None:
        params.update(XGBOOST_PARAMS_BY_TOUR.get(tour.lower(), {}))
    if params_override is not None:
        params.update(params_override)

    return XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=random_state,
        n_jobs=-1,
        tree_method="hist",
        **params,
    )


def recover_player_feature_values(
    frame: pd.DataFrame,
    base: str,
) -> tuple[pd.Series, pd.Series] | tuple[None, None]:
    """Recover player-A/B values from the stored diff/sum representation."""
    diff_col = f"{base}_diff"
    sum_col = f"{base}_sum"
    if diff_col not in frame.columns or sum_col not in frame.columns:
        return None, None
    diff = frame[diff_col].astype(float)
    summed = frame[sum_col].astype(float)
    return (summed + diff) / 2.0, (summed - diff) / 2.0


def activity_weight(
    days_since_last_match: pd.Series,
    matches_last_30_days: pd.Series,
    matches_last_14_days: pd.Series,
) -> pd.Series:
    """Estimate how trustworthy a player's rating is after recent inactivity."""
    days = days_since_last_match.fillna(365.0).clip(lower=0.0)
    matches_30 = matches_last_30_days.fillna(0.0).clip(lower=0.0)
    matches_14 = matches_last_14_days.fillna(0.0).clip(lower=0.0)

    rest_component = 1.0 / (1.0 + np.maximum(days - 35.0, 0.0) / 90.0)
    recent_component = (
        0.6
        + 0.25 * (matches_30 / (matches_30 + 2.0))
        + 0.15 * (matches_14 / (matches_14 + 1.0))
    )
    return rest_component * recent_component


def augment_derived_features(
    frame: pd.DataFrame,
    tour: str | None = None,
) -> pd.DataFrame:
    """Add lightweight derived features that proved tour-specific on validation."""
    if (tour or "").lower() != "atp":
        return frame.copy()

    augmented = frame.copy()
    for base in ATP_RELIABILITY_BASES:
        diff_col = f"{base}_diff"
        sum_col = f"{base}_sum"
        if diff_col not in augmented.columns or sum_col not in augmented.columns:
            continue
        abs_diff = augmented[diff_col].abs()
        sum_abs = augmented[sum_col].abs()
        prefix = f"reliability_{base}"
        augmented[f"{prefix}_min"] = (augmented[sum_col] - abs_diff) / 2.0
        augmented[f"{prefix}_max"] = (augmented[sum_col] + abs_diff) / 2.0
        augmented[f"{prefix}_imbalance"] = abs_diff / (sum_abs + 1.0)

    # ATP improved materially when strong pre-injury ratings were discounted for
    # players returning from longer layoffs or sparse recent schedules.
    elo_a, elo_b = recover_player_feature_values(augmented, "elo")
    surface_elo_a, surface_elo_b = recover_player_feature_values(
        augmented, "surface_elo_shrunk"
    )
    days_a, days_b = recover_player_feature_values(augmented, "days_since_last_match")
    surface_days_a, surface_days_b = recover_player_feature_values(
        augmented, "days_since_last_surface_match"
    )
    matches_30_a, matches_30_b = recover_player_feature_values(
        augmented, "matches_last_30_days"
    )
    matches_14_a, matches_14_b = recover_player_feature_values(
        augmented, "matches_last_14_days"
    )
    if all(
        series is not None
        for series in (
            elo_a,
            elo_b,
            surface_elo_a,
            surface_elo_b,
            days_a,
            days_b,
            surface_days_a,
            surface_days_b,
            matches_30_a,
            matches_30_b,
            matches_14_a,
            matches_14_b,
        )
    ):
        overall_weight_a = activity_weight(days_a, matches_30_a, matches_14_a)
        overall_weight_b = activity_weight(days_b, matches_30_b, matches_14_b)
        surface_weight_a = activity_weight(
            surface_days_a, matches_30_a, matches_14_a
        )
        surface_weight_b = activity_weight(
            surface_days_b, matches_30_b, matches_14_b
        )

        active_elo_a = 1500.0 + (elo_a - 1500.0) * overall_weight_a
        active_elo_b = 1500.0 + (elo_b - 1500.0) * overall_weight_b
        active_surface_elo_a = (
            1500.0 + (surface_elo_a - 1500.0) * surface_weight_a
        )
        active_surface_elo_b = (
            1500.0 + (surface_elo_b - 1500.0) * surface_weight_b
        )

        augmented["active_elo_diff"] = active_elo_a - active_elo_b
        augmented["active_elo_sum"] = active_elo_a + active_elo_b
        augmented["active_surface_elo_diff"] = (
            active_surface_elo_a - active_surface_elo_b
        )
        augmented["active_surface_elo_sum"] = (
            active_surface_elo_a + active_surface_elo_b
        )

        layoff_a = ((days_a > 60.0) & (matches_30_a < 1.0)).astype(float)
        layoff_b = ((days_b > 60.0) & (matches_30_b < 1.0)).astype(float)
        surface_layoff_a = (
            (surface_days_a > 90.0) & (matches_30_a < 2.0)
        ).astype(float)
        surface_layoff_b = (
            (surface_days_b > 90.0) & (matches_30_b < 2.0)
        ).astype(float)

        augmented["layoff_flag_diff"] = layoff_a - layoff_b
        augmented["layoff_flag_sum"] = layoff_a + layoff_b
        augmented["surface_layoff_flag_diff"] = (
            surface_layoff_a - surface_layoff_b
        )
        augmented["surface_layoff_flag_sum"] = (
            surface_layoff_a + surface_layoff_b
        )
    return augmented


def feature_columns(frame: pd.DataFrame, tour: str | None = None) -> list[str]:
    """Return all columns that are not meta/label columns."""
    meta = set(META_COLUMNS)
    excluded_prefixes = FEATURE_PREFIX_EXCLUSIONS_BY_TOUR.get(
        (tour or "").lower(),
        (),
    )
    return [
        column for column in frame.columns
        if column not in meta
        and not any(column.startswith(prefix) for prefix in excluded_prefixes)
    ]


def model_input_columns(frame: pd.DataFrame, tour: str | None = None) -> list[str]:
    """Return feature columns plus any extra columns needed for segment masks."""
    columns = feature_columns(frame)
    seen = set(columns)
    if tour is None:
        return columns

    for spec in SEGMENT_BLEND_SPECS_BY_TOUR.get(tour.lower(), ()): 
        for column, _value in spec.conditions:
            if column in frame.columns and column not in seen:
                columns.append(column)
                seen.add(column)
    return columns


def numeric_columns(frame: pd.DataFrame, tour: str | None = None) -> list[str]:
    """Return numeric feature columns (excluding categoricals)."""
    feature_set = set(feature_columns(frame, tour=tour))
    return [
        column for column in frame.columns
        if column in feature_set and column not in CATEGORICAL_FEATURES
    ]


def build_preprocessor(frame: pd.DataFrame, tour: str | None = None) -> ColumnTransformer:
    """Build sklearn preprocessor: median imputation for numeric, one-hot for categorical."""
    numeric_features = numeric_columns(frame, tour=tour)
    feature_set = set(feature_columns(frame, tour=tour))
    categorical_features = [
        column for column in CATEGORICAL_FEATURES if column in feature_set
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


def build_single_xgboost_pipeline(
    frame: pd.DataFrame,
    random_state: int,
    params_override: dict[str, float | int] | None = None,
    tour: str | None = None,
) -> Pipeline:
    """Build a single preprocessor + XGBoost pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(frame, tour=tour)),
            (
                "model",
                build_xgboost_classifier(
                    random_state,
                    params_override=params_override,
                ),
            ),
        ]
    )


def build_global_model(
    frame: pd.DataFrame,
    tour: str | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline | WeightedXGBoostEnsemble:
    """Build the existing global model stack for a tour."""
    preprocessor = build_preprocessor(frame, tour=tour)
    if tour is None:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", build_xgboost_classifier(random_state, tour=tour)),
            ]
        )

    ensemble_specs = tuple(
        WeightedEstimatorSpec(weight=weight, params=params.copy())
        for weight, params in ENSEMBLE_SPECS_BY_TOUR.get(
            tour.lower(),
            ((1.0, XGBOOST_PARAMS_BY_TOUR.get(tour.lower(), DEFAULT_XGBOOST_PARAMS)),),
        )
    )
    if len(ensemble_specs) == 1:
        return Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "model",
                    build_xgboost_classifier(
                        random_state,
                        params_override=ensemble_specs[0].params,
                    ),
                ),
            ]
        )
    return WeightedXGBoostEnsemble(
        preprocessor=preprocessor,
        estimators=ensemble_specs,
        random_state=random_state,
    )


def build_model(
    frame: pd.DataFrame,
    tour: str | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline | WeightedXGBoostEnsemble | SegmentBlendModel:
    """Build the configured model stack for a tour."""
    if tour is not None:
        segment_specs = SEGMENT_BLEND_SPECS_BY_TOUR.get(tour.lower(), ())
        if segment_specs:
            return SegmentBlendModel(
                tour=tour,
                specs=segment_specs,
                random_state=random_state,
            )
    return build_global_model(frame, tour=tour, random_state=random_state)


def split_frame(
    features: pd.DataFrame,
    cutoff_date: str,
    test_event: str,
    test_year: int,
    test_mode: str = "event",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split features into train (before cutoff) and test.

    Args:
        features: full feature DataFrame.
        cutoff_date: date string (e.g. '2025-12-31'). Train = matches on or before this date.
        test_event: tournament name for event-based test mode.
        test_year: year for event-based test mode.
        test_mode: 'date' = all matches after cutoff; 'event' = single tournament.

    Returns:
        (train, test) DataFrames.
    """
    cutoff = pd.Timestamp(cutoff_date)
    train = features.loc[features["match_date"] <= cutoff].copy()

    if test_mode == "date":
        test = date_slice(features, cutoff_date)
    else:
        test = event_slice(features, test_event, test_year)

    if train.empty:
        raise ValueError("Training split is empty. Check the cutoff date.")
    if test.empty:
        raise ValueError(
            f"Test split is empty. mode={test_mode}, cutoff={cutoff_date}, "
            f"event={test_event}, year={test_year}"
        )
    return train, test


def evaluate_model(
    model: Pipeline | WeightedXGBoostEnsemble | SegmentBlendModel,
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


def extract_feature_importances(
    model: Pipeline | WeightedXGBoostEnsemble | SegmentBlendModel,
) -> pd.DataFrame | None:
    """Extract feature importance from fitted XGBoost model."""
    if isinstance(model, SegmentBlendModel):
        return extract_feature_importances(model.primary_model_)
    if isinstance(model, WeightedXGBoostEnsemble):
        estimator = model.primary_estimator_
        preprocessor = model.preprocessor_
    else:
        estimator = model.named_steps["model"]
        preprocessor = model.named_steps["preprocessor"]
    if not hasattr(estimator, "feature_importances_"):
        return None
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
    per_tournament: pd.DataFrame | None = None,
) -> str:
    """Generate a markdown report for a training run."""
    tour = summary["tour"].upper()
    test_mode = summary.get("test_mode", "event")
    lines = [
        f"# {tour} XGBoost Report",
        "",
        f"- tour: `{summary['tour']}`",
        f"- train rows: `{summary['train_rows']}`",
        f"- test rows: `{summary['test_rows']}`",
        f"- cutoff date: `{summary['cutoff_date']}`",
        f"- test mode: `{test_mode}`",
    ]
    if test_mode == "event":
        lines.append(f"- test event: `{summary['test_event']}` ({summary['test_year']})")
    else:
        lines.append(f"- test set: all matches after cutoff ({summary.get('test_tournaments', 'N/A')} tournaments)")
    lines.extend([
        "",
        "## Metrics",
        "",
        f"| metric | value |",
        f"| --- | --- |",
    ])
    for metric, value in scores.items():
        lines.append(f"| {metric} | {value:.4f} |")

    if per_tournament is not None and not per_tournament.empty:
        lines.extend([
            "",
            "## Per-Tournament Breakdown",
            "",
            dataframe_to_markdown(per_tournament),
        ])

    if feature_importances is not None and not feature_importances.empty:
        lines.extend([
            "",
            "## Top 20 Features",
            "",
            dataframe_to_markdown(feature_importances.head(20)),
        ])
    return "\n".join(lines)


def per_tournament_accuracy(
    predictions_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Compute accuracy breakdown by tournament."""
    if "tourney_name" not in predictions_frame.columns:
        return pd.DataFrame()
    grouped = predictions_frame.groupby("tourney_name").apply(
        lambda g: pd.Series({
            "matches": len(g),
            "correct": int((g["label"] == g["predicted_label"]).sum()),
            "accuracy": float((g["label"] == g["predicted_label"]).mean()),
        }),
        include_groups=False,
    ).reset_index()
    return grouped.sort_values("matches", ascending=False).reset_index(drop=True)


def train_and_report(
    features: pd.DataFrame,
    models_dir: Path,
    tour: str,
    cutoff_date: str,
    test_event: str,
    test_year: int,
    test_mode: str = "event",
) -> dict[str, Any]:
    """Train XGBoost, evaluate, save model + metrics + report.

    Returns dict with summary, scores, and feature_importances.
    """
    augmented_features = augment_derived_features(features, tour=tour)
    train, test = split_frame(
        augmented_features,
        cutoff_date=cutoff_date,
        test_event=test_event,
        test_year=test_year,
        test_mode=test_mode,
    )
    model_cols = model_input_columns(train, tour=tour)
    x_train = train[model_cols]
    y_train = train[TARGET_COLUMN].astype(int)
    x_test = test[model_cols]
    y_test = test[TARGET_COLUMN].astype(int)

    models_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(augmented_features, tour=tour)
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

    # Per-tournament breakdown
    tourney_breakdown = per_tournament_accuracy(prediction_frame)
    if not tourney_breakdown.empty:
        tourney_breakdown.to_csv(models_dir / "per_tournament.csv", index=False)

    # Summary
    test_tournaments = int(test["tourney_name"].nunique()) if "tourney_name" in test.columns else 0
    summary = {
        "tour": tour,
        "cutoff_date": cutoff_date,
        "test_event": test_event,
        "test_year": test_year,
        "test_mode": test_mode,
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "test_tournaments": test_tournaments,
    }
    metrics_output = {"summary": summary, "scores": scores}
    (models_dir / "metrics.json").write_text(
        json.dumps(metrics_output, indent=2), encoding="utf-8"
    )
    (models_dir / "report.md").write_text(
        markdown_report(summary, scores, importances, tourney_breakdown), encoding="utf-8"
    )

    return {
        "summary": summary,
        "scores": scores,
        "feature_importances": importances,
        "per_tournament": tourney_breakdown,
    }
