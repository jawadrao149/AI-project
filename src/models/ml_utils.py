"""
Shared utilities for Phase 4b machine-learning match outcome models:
- Feature whitelist validation against configs/feature_columns.yaml
- Explicit label mapping H -> 0, D -> 1, A -> 2 and probability column alignment [pH, pD, pA]
- Training-only median imputation and NaN-pattern group indicator flags
  (roll_5, roll_10, venue_roll_5, ewm_5, ewm_10)
- Zero-weight row dropping and sample_weight validation
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence
import numpy as np
import pandas as pd
import yaml

from src.models.base import validate_predicted_probabilities

FEATURES_PATH = Path("data/processed/features.parquet")
FEATURE_COLUMNS_YAML = Path("configs/feature_columns.yaml")
SEED_YAML = Path("configs/seed.yaml")
MODELS_YAML = Path("configs/models.yaml")

METADATA_COLUMNS: set[str] = {
    "match_id",
    "season",
    "Date",
    "HomeTeam",
    "AwayTeam",
    "FTR",
}

LABEL_TO_INT: dict[str, int] = {"H": 0, "D": 1, "A": 2}
INT_TO_LABEL: dict[int, str] = {0: "H", 1: "D", 2: "A"}

NAN_PATTERN_GROUPS: tuple[str, ...] = (
    "roll_5",
    "roll_10",
    "venue_roll_5",
    "ewm_5",
    "ewm_10",
)


def load_project_seed(seed_path: str | Path = SEED_YAML) -> int:
    """Load canonical random seed from configs/seed.yaml."""
    p = Path(seed_path)
    if not p.exists():
        return 42
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return int(data.get("seed", 42))


def load_feature_whitelist(config_path: str | Path = FEATURE_COLUMNS_YAML) -> list[str]:
    """Load the exact ordered list of 100 feature columns from configs/feature_columns.yaml."""
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(f"Feature columns config not found at {p}")
    with open(p, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    features = list(data.get("features", []))
    expected_n = int(data.get("n_features", len(features)))
    if len(features) != expected_n:
        raise ValueError(
            f"Feature whitelist count mismatch in {p}: n_features={expected_n}, len={len(features)}"
        )
    return features


def get_logreg_feature_columns(
    whitelist: Sequence[str] | None = None,
    config_path: str | Path = FEATURE_COLUMNS_YAML,
) -> list[str]:
    """
    Return the ordered list of features for multinomial logistic regression:
    all `diff_*` columns from the feature whitelist except `diff_matchweek`.
    """
    if whitelist is None:
        whitelist = load_feature_whitelist(config_path)
    return [c for c in whitelist if c.startswith("diff_") and c != "diff_matchweek"]


def load_and_validate_features_table(
    features_path: str | Path = FEATURES_PATH,
    config_path: str | Path = FEATURE_COLUMNS_YAML,
    features_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load data/processed/features.parquet (or validate an in-memory features DataFrame)
    and assert that its feature columns match configs/feature_columns.yaml exactly.
    """
    whitelist = load_feature_whitelist(config_path)
    if features_df is None:
        p = Path(features_path)
        if not p.exists():
            raise FileNotFoundError(f"Processed features parquet not found at {p}")
        df = pd.read_parquet(p)
    else:
        df = features_df

    if "match_id" not in df.columns:
        raise ValueError("Features table must contain 'match_id' column for joining.")

    actual_feature_cols = [c for c in df.columns if c not in METADATA_COLUMNS]
    if actual_feature_cols != whitelist:
        missing = [c for c in whitelist if c not in actual_feature_cols]
        extra = [c for c in actual_feature_cols if c not in whitelist]
        raise AssertionError(
            f"Feature columns in table do not match whitelist in {config_path}. "
            f"Missing: {missing[:5]}, Extra: {extra[:5]}"
        )

    return df, whitelist


def resolve_match_features(
    matches: pd.DataFrame,
    selected_cols: Sequence[str],
    features_table: pd.DataFrame,
    whitelist: Sequence[str],
) -> pd.DataFrame:
    """
    Join `matches` on `match_id` against `features_table` and return ONLY `selected_cols`
    in the exact row order of `matches`. Never reads FTHG, FTAG, FTR, or odds from `matches`.
    """
    if "match_id" not in matches.columns:
        raise ValueError("Input matches DataFrame must contain 'match_id'.")

    whitelist_set = set(whitelist)
    invalid = [c for c in selected_cols if c not in whitelist_set]
    if invalid:
        raise AssertionError(f"Attempted to use non-whitelisted feature columns: {invalid}")

    # Only read match_id from matches so outcomes (FTHG, FTAG, FTR) are never touched
    keys = matches[["match_id"]].copy()
    sub_feat = features_table[["match_id"] + list(selected_cols)]
    merged = keys.merge(sub_feat, on="match_id", how="left")

    if len(merged) != len(matches):
        raise ValueError(
            f"Row count changed after joining on match_id: expected {len(matches)}, got {len(merged)}"
        )
    if merged["match_id"].isna().any():
        raise ValueError("Failed to match all match_ids in features table.")

    return merged[list(selected_cols)]


def encode_labels(ftr_series: pd.Series | Sequence[str] | np.ndarray) -> np.ndarray:
    """
    Explicitly map match outcome labels {'H' -> 0, 'D' -> 1, 'A' -> 2}.
    """
    vals = np.asarray(ftr_series)
    out = np.empty(len(vals), dtype=np.int64)
    for i, v in enumerate(vals):
        s = str(v)
        if s not in LABEL_TO_INT:
            raise ValueError(f"Unknown outcome label '{v}' at index {i}; expected 'H', 'D', or 'A'.")
        out[i] = LABEL_TO_INT[s]
    return out


def filter_positive_weights(
    train_matches: pd.DataFrame,
    sample_weight: np.ndarray | None,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """
    Validate `sample_weight` and drop rows with zero weight before fitting,
    so zeroing out old seasons is strictly equivalent to training only on recent seasons.
    If all active weights equal 1.0, returns None for the weight array so unweighted
    and all-ones fits execute the identical code path.
    """
    n_rows = len(train_matches)
    if n_rows == 0:
        raise ValueError("train_matches cannot be empty.")

    if sample_weight is None:
        return train_matches.reset_index(drop=True), None

    w = np.asarray(sample_weight, dtype=np.float64)
    if w.ndim != 1 or len(w) != n_rows:
        raise ValueError(f"sample_weight must have shape ({n_rows},), got {w.shape}")
    if np.isnan(w).any() or np.isinf(w).any():
        raise ValueError("sample_weight contains NaN or Inf values.")
    if (w < 0.0).any():
        raise ValueError("sample_weight must be non-negative.")

    pos_mask = w > 0.0
    if not np.any(pos_mask):
        raise ValueError("sample_weight must contain at least one strictly positive weight.")

    active_df = train_matches.loc[pos_mask].reset_index(drop=True)
    active_w = w[pos_mask]

    if np.allclose(active_w, 1.0, atol=1e-15):
        return active_df, None
    return active_df, active_w


def get_nan_group_columns(feature_cols: Sequence[str], group_name: str) -> list[str]:
    """
    Return the subset of `feature_cols` belonging to one of the 5 NaN pattern groups:
    ('roll_5', 'roll_10', 'venue_roll_5', 'ewm_5', 'ewm_10').
    """
    if group_name == "roll_5":
        return [
            c for c in feature_cols
            if "_roll_" in c and "_venue_roll_" not in c and c.endswith("_5")
        ]
    if group_name == "roll_10":
        return [
            c for c in feature_cols
            if "_roll_" in c and "_venue_roll_" not in c and c.endswith("_10")
        ]
    if group_name == "venue_roll_5":
        return [c for c in feature_cols if "_venue_roll_" in c and c.endswith("_5")]
    if group_name == "ewm_5":
        return [c for c in feature_cols if "_ewm_" in c and c.endswith("_5")]
    if group_name == "ewm_10":
        return [c for c in feature_cols if "_ewm_" in c and c.endswith("_10")]
    raise ValueError(f"Unknown NaN pattern group '{group_name}'")


def compute_nan_group_indicators(
    X_df: pd.DataFrame,
    feature_cols: Sequence[str],
) -> tuple[np.ndarray, list[str]]:
    """
    Compute the 5 missing-value indicator flags for the NaN pattern groups:
    (roll_5, roll_10, venue_roll_5, ewm_5, ewm_10).
    """
    indicators = []
    indicator_names = []
    for grp in NAN_PATTERN_GROUPS:
        grp_cols = get_nan_group_columns(feature_cols, grp)
        if grp_cols:
            flag = X_df[grp_cols].isna().any(axis=1).to_numpy(dtype=np.float64)
        else:
            flag = np.zeros(len(X_df), dtype=np.float64)
        indicators.append(flag)
        indicator_names.append(f"isna_{grp}")

    return np.column_stack(indicators), indicator_names


def map_classifier_probabilities(
    clf: Any,
    X: np.ndarray,
    single_class: int | None = None,
) -> np.ndarray:
    """
    Map classifier predictions explicitly using H -> 0, D -> 1, A -> 2 into [pH, pD, pA]
    without relying on scikit-learn's default classes_ ordering.
    """
    n = len(X)
    probs = np.zeros((n, 3), dtype=np.float64)

    if single_class is not None:
        probs[:, int(single_class)] = 1.0
        return validate_predicted_probabilities(probs, n_expected=n)

    raw_probs = np.asarray(clf.predict_proba(X), dtype=np.float64)
    classes = list(clf.classes_)

    for col_idx, cls_label in enumerate(classes):
        target_col = int(cls_label)
        if target_col not in (0, 1, 2):
            raise ValueError(f"Unexpected integer class label {cls_label} in classifier.classes_")
        probs[:, target_col] = raw_probs[:, col_idx]

    return validate_predicted_probabilities(probs, n_expected=n)
