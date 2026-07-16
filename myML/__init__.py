"""myML: personal ML helpers for train/test splitting, time-series CV, hyperparameter search, and model evaluation."""

from .TrainTest import (
    StaggeredTimeSeriesSplit,
    tt_split_timeseries,
    plot_gridsearchcv_scores,
    plot_timeseries_cv_split,
)
from .CV import bayes_search_cv, tqdm_callback
from .model_eval import get_coefs, tt_results

__all__ = [
    "StaggeredTimeSeriesSplit",
    "tt_split_timeseries",
    "plot_gridsearchcv_scores",
    "plot_timeseries_cv_split",
    "bayes_search_cv",
    "tqdm_callback",
    "get_coefs",
    "tt_results",
]
