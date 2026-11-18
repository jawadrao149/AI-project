"""
Evaluation package for EPL match outcome prediction.
"""
from src.evaluation.baselines import (
    predict_always_home,
    predict_expanding_class_frequency,
    predict_uniform,
)
from src.evaluation.benchmarks import (
    BOOKMAKER_COLUMNS,
    compute_implied_probabilities,
    compute_overround_report,
    get_bookmaker_benchmark,
    load_benchmark_data,
)
from src.evaluation.metrics import (
    accuracy,
    brier_score,
    evaluate_predictions,
    log_loss,
    macro_f1,
    ranked_probability_score,
    rps,
    validate_predictions_and_labels,
)
from src.evaluation.walkforward import (
    paired_bootstrap_ci,
    score,
    train_indices,
    validate_predictions,
)

__all__ = [
    # Metrics
    "accuracy",
    "brier_score",
    "evaluate_predictions",
    "log_loss",
    "macro_f1",
    "ranked_probability_score",
    "rps",
    "validate_predictions_and_labels",
    # Benchmarks
    "BOOKMAKER_COLUMNS",
    "compute_implied_probabilities",
    "compute_overround_report",
    "get_bookmaker_benchmark",
    "load_benchmark_data",
    # Baselines
    "predict_always_home",
    "predict_expanding_class_frequency",
    "predict_uniform",
    # Walk-forward
    "paired_bootstrap_ci",
    "score",
    "train_indices",
    "validate_predictions",
]
