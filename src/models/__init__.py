"""
Statistical and machine learning match prediction models package.
"""
from src.models.base import MatchModel, validate_predicted_probabilities
from src.models.dixon_coles import DixonColesModel
from src.models.elo import EloModel, load_elo_config, tune_elo_hyperparameters
from src.models.lightgbm_model import (
    LIGHTGBM_AVAILABLE,
    LIGHTGBM_IMPORT_ERROR,
    LightGBMModel,
    load_lgbm_config,
    tune_lgbm_hyperparameters,
)
from src.models.logistic_regression import (
    LogisticRegressionModel,
    load_logreg_config,
    tune_logreg_hyperparameters,
)
from src.models.random_forest import (
    RandomForestModel,
    load_rf_config,
    tune_rf_hyperparameters,
)

__all__ = [
    "MatchModel",
    "validate_predicted_probabilities",
    "DixonColesModel",
    "EloModel",
    "load_elo_config",
    "tune_elo_hyperparameters",
    "LogisticRegressionModel",
    "load_logreg_config",
    "tune_logreg_hyperparameters",
    "RandomForestModel",
    "load_rf_config",
    "tune_rf_hyperparameters",
    "LightGBMModel",
    "LIGHTGBM_AVAILABLE",
    "LIGHTGBM_IMPORT_ERROR",
    "load_lgbm_config",
    "tune_lgbm_hyperparameters",
]
