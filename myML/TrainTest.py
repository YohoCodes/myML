"""Train/test splitting, time-series CV helpers, and CV visualization for notebooks."""

import re

import numpy as np
import pandas as pd
from sklearn.utils import indexable
from sklearn.utils.validation import _num_samples
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import seaborn as sns


class StaggeredTimeSeriesSplit:
    """Rolling time-series CV similar to :class:`~sklearn.model_selection.TimeSeriesSplit` with a wider fold stride.

    Starts of validation windows are distributed deterministically and as evenly as possible
    across the feasible range. This allows controlled overlap between validation windows while
    preserving chronological order.

    Parameters
    ----------
    n_splits : int, default 5
        Number of folds (must be at least 2).
    max_train_size : int, optional
        Cap on training indices per fold (rolling window); ``None`` uses all data before the gap.
    test_size : int
        Validation window length (required).
    gap : int, default 0
        Samples excluded between the end of training and the start of validation (same idea as sklearn).
    """

    def __init__(
        self,
        n_splits=5,
        *,
        max_train_size=None,
        test_size=None,
        gap=0,
    ):
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits = n_splits
        self.max_train_size = max_train_size
        self.test_size = test_size
        self.gap = gap

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        yield from self._split(X)

    def _split(self, X):
        (X,) = indexable(X)
        n_samples = _num_samples(X)
        n_splits = self.n_splits
        gap = self.gap
        test_size = self.test_size
        if test_size is None:
            raise ValueError("test_size must be set for StaggeredTimeSeriesSplit.")
        if test_size <= 0:
            raise ValueError("test_size must be a positive integer.")
        if gap < 0:
            raise ValueError("gap must be a non-negative integer.")

        max_test_start = n_samples - test_size
        min_test_start = gap
        if self.max_train_size is not None:
            if self.max_train_size <= 0:
                raise ValueError("max_train_size must be a positive integer when provided.")
            min_test_start = gap + self.max_train_size

        if max_test_start < min_test_start:
            raise ValueError(
                f"Not enough samples (n_samples={n_samples}) for n_splits={n_splits}, "
                f"test_size={test_size}, gap={gap}, max_train_size={self.max_train_size!r}. "
                "Reduce n_splits, gap, test_size, or max_train_size."
            )

        # Deterministically distribute fold starts across [min_test_start, max_test_start]
        # with deltas differing by at most one sample.
        n_intervals = n_splits - 1
        total_span = max_test_start - min_test_start
        base_step = total_span // n_intervals
        remainder = total_span % n_intervals

        indices = np.arange(n_samples)
        test_starts = [min_test_start]
        for i in range(1, n_splits):
            step = base_step + (1 if i <= remainder else 0)
            test_starts.append(test_starts[-1] + step)

        for test_start in test_starts:
            train_end = test_start - gap
            if self.max_train_size is not None:
                yield (
                    indices[train_end - self.max_train_size : train_end],
                    indices[test_start : test_start + test_size],
                )
            else:
                yield (
                    indices[:train_end],
                    indices[test_start : test_start + test_size],
                )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(n_splits={self.n_splits}, "
            f"max_train_size={self.max_train_size!r}, test_size={self.test_size!r}, "
            f"gap={self.gap})"
        )


def tt_split_timeseries(df, p_train=0.8, X_cols=None, y_col=None):
    """Split a time-ordered dataframe into train and test by row position (no shuffling).

    The first ``floor(p_train * n_rows)`` rows are training; the remainder are test.

    Parameters
    ----------
    df : pandas.DataFrame
        Input table; should be ordered earliest→latest for time-series use.
    p_train : float, default 0.8
        Fraction of rows assigned to training (prefix of the frame).
    X_cols : list of str or None
        Feature columns; if ``None`` and ``y_col`` is set, all columns except ``y_col`` are features.
    y_col : str or None
        Target column. If both ``X_cols`` and ``y_col`` are ``None``, returns full ``train``/``test`` frames.

    Returns
    -------
    tuple
        ``(train, test)``, or ``(X_train, y_train, X_test, y_test)`` when ``y_col`` is provided.
    """

    # Create a copy of the dataframe
    df = df.copy()

    # Multiplying row length by the training proportion
    thresh = int(p_train * df.shape[0])

    # Create train and test sets
    train = df.iloc[:thresh].reset_index(drop=True)
    test = df.iloc[thresh:].reset_index(drop=True)

    # If no columns are specified, return the train and test sets
    if (X_cols is None) and (y_col is None):
        return train, test
    # If only the target column is specified, return the train and test sets with the target column dropped
    elif (X_cols is None) and (y_col is not None):
        X_train = train.drop(columns=[y_col])
        y_train = train[y_col]
        X_test = test.drop(columns=[y_col])
        y_test = test[y_col]
        return X_train, y_train, X_test, y_test
    # If both the target and feature columns are specified, return the train and test sets with filtered columns
    else:
        X_train = train[X_cols]
        y_train = train[y_col]
        X_test = test[X_cols]
        y_test = test[y_col]

        return X_train, y_train, X_test, y_test

def plot_gridsearchcv_scores(gs, x_param=None, figsize=(10, 6)):
    """Plot per-fold test scores and mean test score vs one search hyperparameter.

    Reads ``gs.cv_results_`` (GridSearchCV, BayesSearchCV, or any object exposing the same
    columns), plots ``split*_test_score`` and ``mean_test_score`` vs one ``param_*`` column.

    Parameters
    ----------
    gs : fitted search object
        Must have ``cv_results_`` with ``param_*`` and score columns.
    x_param : str or None
        Hyperparameter name for the x-axis (without the ``param_`` prefix). If None, uses the
        first ``param_*`` column.
    figsize : tuple, default (10, 6)
        Figure size in inches.

    Raises
    ------
    ValueError
        If no suitable ``param_*`` or score columns exist, or ``x_param`` is unknown.

    Returns
    -------
    None
        Displays a figure via ``plt.show()``.
    """
    # extract results from grid search object
    cv_results = pd.DataFrame(gs.cv_results_)
    # Discover param columns (param_*)
    param_cols = [c for c in cv_results.columns if c.startswith('param_')]
    # Discover score columns (split*_test_score and mean_test_score)
    score_cols = [c for c in cv_results.columns if re.match(r'split\d+_test_score|mean_test_score', c)]
    score_cols = sorted(score_cols, key=lambda s: (s == 'mean_test_score', s))  # mean last
    if not param_cols:
        raise ValueError("No param_* columns found in cv_results_.")
    if not score_cols:
        raise ValueError("No split*_test_score or mean_test_score columns found in cv_results_.")
    # Choose x-axis param
    if x_param is None:
        x_param = param_cols[0]
    else:
        param_key = f'param_{x_param}' if not x_param.startswith('param_') else x_param
        if param_key not in param_cols:
            raise ValueError(f"Parameter '{x_param}' not found. Available: {[p.replace('param_','') for p in param_cols]}")
        x_param = param_key
    # Display name for x-axis (param_foo -> Foo or custom)
    x_label = x_param.replace('param_', '').replace('_', ' ').title()
    # Build dataframe with selected params and all score columns
    use_cols = param_cols + score_cols
    plot_df = cv_results[use_cols].copy()
    plot_df = plot_df.rename(columns={x_param: x_label})
    fig, ax = plt.subplots(figsize=figsize)
    for score in score_cols:
        sns.lineplot(x=x_label, y=score, data=plot_df, ax=ax, marker='o', label=score)
    ax.set_title(f'Test score vs {x_label}')
    ax.set_ylabel('Test score')
    ax.set_xlabel(x_label)
    ax.legend(title='CV Split')
    plt.tight_layout()
    plt.show()


def plot_timeseries_cv_split(cv_splitter, X, figsize=(14, 2.8), ax=None, title="Time-series CV splits"):
    """Heatmap of train vs validation vs unused indices for each CV fold.

    Each row is one fold. Colors: unused (light), train (light blue), validation (dark blue).
    Uses :func:`matplotlib.axes.Axes.imshow` (no per-sample outlines) so large ``n_samples`` stays
    readable; per-cell black edges would overlap into a solid black band. Thin horizontal lines
    separate folds only.

    Parameters
    ----------
    cv_splitter
        Object with ``get_n_splits()`` and ``split(X)`` (e.g. ``TimeSeriesSplit`` or
        :class:`StaggeredTimeSeriesSplit`).
    X : array-like or pandas.DataFrame
        Only ``len(X)`` (number of samples) is used.
    figsize : tuple, default (14, 2.8)
        Figure size when ``ax`` is None.
    ax : matplotlib.axes.Axes or None
        Target axes; if None, a new figure is created.
    title : str
        Axes title.

    Returns
    -------
    None
        Displays a figure via ``plt.show()``.
    """
    n_samples = len(X)
    n_splits = cv_splitter.get_n_splits()
    grid = np.zeros((n_splits, n_samples), dtype=float)
    for i, (train_idx, test_idx) in enumerate(cv_splitter.split(X)):
        grid[i, train_idx] = 1.0
        grid[i, test_idx] = 2.0

    cmap = ListedColormap(["#f0f0f0", "#9ecae1", "#08519c"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], cmap.N)

    created_fig = ax is None
    if created_fig:
        _, ax = plt.subplots(figsize=figsize)

    ax.imshow(
        grid,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        norm=norm,
        extent=(-0.5, n_samples - 0.5, n_splits - 0.5, -0.5),
    )
    ax.invert_yaxis()
    # Separate folds without per-column edges (those would stack to solid black when n_samples is large).
    for yi in range(1, n_splits):
        ax.axhline(yi - 0.5, color="black", linewidth=0.4, zorder=10)
    ax.set_yticks(np.arange(n_splits))
    ax.set_yticklabels([f"Fold {i + 1}" for i in range(n_splits)])
    ax.set_xlabel("Sample index (time order)")
    ax.set_title(title)
    ax.set_xlim(-0.5, n_samples - 0.5)

    legend_elems = [
        Patch(facecolor="#f0f0f0", edgecolor="black", linewidth=0.8, label="Not in fold"),
        Patch(facecolor="#9ecae1", edgecolor="black", linewidth=0.8, label="Train"),
        Patch(facecolor="#08519c", edgecolor="black", linewidth=0.8, label="Validation"),
    ]
    ax.legend(handles=legend_elems, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)

    plt.tight_layout()
    plt.show()