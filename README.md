# myML

Personal machine learning helpers for time-series workflows built on scikit-learn. The package covers four stages of a typical notebook workflow: chronological train/test splitting, time-series cross-validation, Bayesian hyperparameter search (with disk caching), and model evaluation/inspection for binary classifiers.

---

## Table of contents

- [Concepts](#concepts)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Project layout](#project-layout)
- [Cached search artifacts](#cached-search-artifacts)
- [API reference](#api-reference)
  - [Preprocessing and splitting](#preprocessing-and-splitting)
    - [`tt_split_timeseries`](#tt_split_timeseries)
    - [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit)
  - [Hyperparameter search](#hyperparameter-search)
    - [`bayes_search_cv`](#bayes_search_cv)
    - [`tqdm_callback`](#tqdm_callback)
  - [Model evaluation](#model-evaluation)
    - [`get_coefs`](#get_coefs)
    - [`tt_results`](#tt_results)
  - [Visualization](#visualization)
    - [`plot_timeseries_cv_split`](#plot_timeseries_cv_split)
    - [`plot_gridsearchcv_scores`](#plot_gridsearchcv_scores)

---

## Concepts

Time-series data cannot be split or cross-validated with shuffling: the model must always train on the past and validate on the future. Everything in this package preserves chronological order.

The central idea is `StaggeredTimeSeriesSplit`, a cross-validator similar to scikit-learn's `TimeSeriesSplit` but with a different placement of validation windows:

| Behavior | `sklearn.TimeSeriesSplit` | `StaggeredTimeSeriesSplit` |
| --- | --- | --- |
| Validation window placement | Contiguous blocks at the end of the data | Distributed as evenly as possible across the feasible range |
| Window overlap | Never overlaps | Windows may overlap when the range is tight |
| Fold start spacing | Fixed by `test_size` | Deterministic steps differing by at most one sample |
| Training window | Expanding, or rolling via `max_train_size` | Same (expanding, or rolling via `max_train_size`) |

Distributing validation windows across the whole series (rather than stacking them at the end) gives each fold a different market/seasonal regime while keeping the same number of folds and window length.

---

## Installation

Install directly from GitHub (dependencies are pulled in automatically):

```bash
pip install "git+https://github.com/YohoCodes/myML.git"
```

To pin a specific release, append a tag: `pip install "git+https://github.com/YohoCodes/myML.git@v0.1.0"`.

Dependencies:

| Package | Used by |
| --- | --- |
| `numpy`, `pandas` | all modules |
| `scikit-learn` | splitting utilities, evaluation displays |
| `matplotlib`, `seaborn` | plotting helpers |
| `scikit-optimize` (`skopt`) | `bayes_search_cv` |
| `tqdm` | search progress bar |
| `joblib` | caching `cv_results_` to disk |

---

## Quick start

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from skopt.space import Real

from myML import (
    StaggeredTimeSeriesSplit,
    tt_split_timeseries,
    plot_timeseries_cv_split,
    bayes_search_cv,
    plot_gridsearchcv_scores,
    get_coefs,
    tt_results,
)

# Synthetic time-ordered binary classification data
rng = np.random.default_rng(0)
n = 500
df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
df["y"] = (df["x1"] + rng.normal(scale=0.5, size=n) > 0).astype(int)

# 1. Chronological train/test split (first 80% of rows train)
X_train, y_train, X_test, y_test = tt_split_timeseries(df, p_train=0.8, y_col="y")

# 2. Build a time-series CV splitter and inspect its folds
cvs = StaggeredTimeSeriesSplit(n_splits=5, test_size=50, gap=5)
plot_timeseries_cv_split(cvs, X_train)

# 3. Bayesian hyperparameter search (results cached under CV/)
pipe = make_pipeline(StandardScaler(), LogisticRegression())
params = {"logisticregression__C": Real(1e-3, 1e3, prior="log-uniform")}
search, results, cv_data = bayes_search_cv(
    pipe, X_train, y_train, params, cvs,
    model_name="logreg", n_iter=15, force=True,
    export_results=True, path="CV",
)
plot_gridsearchcv_scores(search, x_param="logisticregression__C")

# 4. Inspect and evaluate the refit best model
get_coefs(search.best_estimator_, plot=True)
tt_results(search.best_estimator_, X_train, y_train, X_test, y_test, tau=0.5)
```

---

## Project layout

| Path | Role |
| --- | --- |
| `__init__.py` | Re-exports the public API listed in this document. |
| `TrainTest.py` | [`tt_split_timeseries`](#tt_split_timeseries), [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit), [`plot_timeseries_cv_split`](#plot_timeseries_cv_split), [`plot_gridsearchcv_scores`](#plot_gridsearchcv_scores). |
| `CV.py` | [`bayes_search_cv`](#bayes_search_cv), [`tqdm_callback`](#tqdm_callback). |
| `model_eval.py` | [`get_coefs`](#get_coefs), [`tt_results`](#tt_results). |

---

## Cached search artifacts

[`bayes_search_cv`](#bayes_search_cv) persists two files per model when `export_results=True`, and reads the same files back when the interactive prompt is skipped. Files live in the directory given by `path` (created on export if missing), or the current working directory when `path` is None:

| File | Format | Contents |
| --- | --- | --- |
| `{path}/{model_name}_cv_results.json` | JSON | The summary `results` dict (fields below). |
| `{path}/{model_name}_cv_data.joblib` | joblib | The full `cv_results_` mapping from the fitted search (arrays are not JSON-safe, hence joblib). |

The `results` dict:

| Field | Type | Description |
| --- | --- | --- |
| `params` | `dict` | Best hyperparameter values found by the search. |
| `avg_score` | `float` | Mean CV test score of the best candidate. |
| `std_score` | `float` | Standard deviation of that candidate's fold scores. |
| `var_score` | `float` | `std_score ** 2`, for convenience. |

---

## API reference

### Preprocessing and splitting

#### `tt_split_timeseries`

```python
tt_split_timeseries(df, p_train=0.8, X_cols=None, y_col=None)
```

Split a time-ordered dataframe into train and test sets by row position, with no shuffling. The first `floor(p_train * n_rows)` rows become the training set and the remainder the test set; both are returned with a reset index.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `df` | `pandas.DataFrame` | - | Input table, ordered earliest to latest. |
| `p_train` | `float` | `0.8` | Fraction of rows assigned to training (the prefix of the frame). |
| `X_cols` | `list of str` or `None` | `None` | Feature columns. If `None` while `y_col` is set, every column except `y_col` is used as a feature. |
| `y_col` | `str` or `None` | `None` | Target column. If both `X_cols` and `y_col` are `None`, full frames are returned instead of X/y pairs. |

**Returns** - `(train, test)` as two DataFrames when no columns are specified; otherwise `(X_train, y_train, X_test, y_test)`.

**See also** - [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit) for cross-validation folds within the training portion.

#### `StaggeredTimeSeriesSplit`

```python
StaggeredTimeSeriesSplit(n_splits=5, *, max_train_size=None, test_size=None, gap=0)
```

Rolling time-series cross-validator. Validation window starts are distributed deterministically and as evenly as possible across the feasible range of the data, which allows controlled overlap between validation windows while preserving chronological order (train always precedes validation). See [Concepts](#concepts) for a comparison with `sklearn.TimeSeriesSplit`.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `n_splits` | `int` | `5` | Number of folds; must be at least 2. |
| `max_train_size` | `int` or `None` | `None` | Cap on training samples per fold (rolling window). `None` uses all data before the gap (expanding window). |
| `test_size` | `int` | `None` | Validation window length. Required; there is no usable default. |
| `gap` | `int` | `0` | Samples excluded between the end of training and the start of validation. |

**Methods**

| Method | Description |
| --- | --- |
| `split(X, y=None, groups=None)` | Yields `(train_indices, test_indices)` integer arrays per fold. |
| `get_n_splits(X=None, y=None, groups=None)` | Returns `n_splits`. |

**Raises** - `ValueError` if `n_splits < 2` (at construction), or at split time if `test_size` is missing or non-positive, `gap` is negative, `max_train_size` is non-positive, or the data is too short for the requested configuration.

**Notes** - Compatible with any scikit-learn API that accepts a CV splitter (`cross_val_score`, `GridSearchCV`, `BayesSearchCV`, ...). Fold start positions step by amounts that differ by at most one sample, so folds are reproducible for a given configuration.

**See also** - [`plot_timeseries_cv_split`](#plot_timeseries_cv_split) to visualize the folds; [`bayes_search_cv`](#bayes_search_cv), which accepts this splitter via its `cvs` argument.

---

### Hyperparameter search

#### `bayes_search_cv`

```python
bayes_search_cv(model, X_train, y_train, parameters, cvs, model_name="",
                n_iter=25, random_state=90, export_results=False, force=False,
                scoring='accuracy', path=None)
```

Run `skopt.BayesSearchCV` over a hyperparameter space with a caller-supplied CV splitter, showing a tqdm progress bar, and optionally cache the outcome to disk. When `force=False`, the function first prompts on stdin: entering `y` runs the search, while pressing enter skips it and loads the [cached artifacts](#cached-search-artifacts) from a previous run instead.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `model` | sklearn estimator | - | Pipeline or estimator compatible with `BayesSearchCV`. |
| `X_train` | array-like | - | Training features (full training set used by the search). |
| `y_train` | array-like | - | Training labels. |
| `parameters` | `dict` | - | Mapping of hyperparameter names to skopt space objects (`Real`, `Integer`, `Categorical`). |
| `cvs` | CV splitter | - | Object with `split` and `get_n_splits`, e.g. [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit) or `StratifiedKFold`. |
| `model_name` | `str` | `""` | Base name for the cache files (see [Cached search artifacts](#cached-search-artifacts)). |
| `n_iter` | `int` | `25` | Number of Bayesian optimization iterations. |
| `random_state` | `int` | `90` | Seed for the search. |
| `export_results` | `bool` | `False` | If True, write the JSON summary and joblib cache after a successful fit. |
| `force` | `bool` | `False` | If True, run immediately without prompting. If False, prompt first and fall back to the cache on skip. |
| `scoring` | `str` or callable | `'accuracy'` | Metric name or scorer passed to `BayesSearchCV`. |
| `path` | `str` or `None` | `None` | Directory for the cache files, used for both export and cache loading. None means the current working directory. A provided directory is created on export if it does not exist. |

**Returns** - `(search, results, cv_data)`. `search` is the fitted `BayesSearchCV` (or `None` when results were loaded from cache), `results` is the summary dict described in [Cached search artifacts](#cached-search-artifacts), and `cv_data` is the search's `cv_results_` mapping. Returns `(None, None, None)` if the run was skipped and no cache exists.

**Notes** - The search runs with `verbose=100`, so per-fit logging is printed alongside the progress bar. `BayesSearchCV` refits the best candidate on the full training data by default, so `search.best_estimator_` is ready for evaluation with [`tt_results`](#tt_results).

**See also** - [`plot_gridsearchcv_scores`](#plot_gridsearchcv_scores) to plot fold scores from the fitted search; [`tqdm_callback`](#tqdm_callback), the progress hook used internally.

#### `tqdm_callback`

```python
tqdm_callback(total)
```

Progress bar hook for `BayesSearchCV.fit(..., callback=...)`. Creates a tqdm bar sized to `total` at construction; each call (one per completed search iteration) advances it by one step.

**Parameters** - `total` (`int`): expected number of callback invocations, typically `n_iter`.

**Returns** - The instance is callable; `__call__(res)` returns None and ignores the optimizer result `res`.

**See also** - [`bayes_search_cv`](#bayes_search_cv), which constructs one automatically.

---

### Model evaluation

#### `get_coefs`

```python
get_coefs(m, plot=False, feature_names=None, figsize=(5, 5), figtitle=None,
          intercept=True, max_features=None)
```

Extract a fitted linear model's coefficients (and intercept) as a sorted DataFrame, optionally with a horizontal bar chart. Works with a bare linear estimator or a `Pipeline` whose final step is linear; feature names come from the pipeline's `get_feature_names_out()` when available, else `feature_names_in_`, else generic `x0`, `x1`, ....

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `m` | fitted estimator or `Pipeline` | - | Linear model, or pipeline ending in one. |
| `plot` | `bool` | `False` | If True, draw a horizontal bar chart of coefficients (largest magnitude at the top). |
| `feature_names` | list-like or `None` | `None` | Names for the non-intercept columns; overrides automatic name discovery. |
| `figsize` | `tuple` | `(5, 5)` | Figure size in inches when plotting. |
| `figtitle` | `str` or `None` | `None` | Plot title. |
| `intercept` | `bool` | `True` | If False, omit the intercept from the chart (the returned DataFrame always includes it). |
| `max_features` | `int` or `None` | `None` | Keep at most this many non-intercept features by largest absolute coefficient, in both the DataFrame and the plot. |

**Returns** - `pandas.DataFrame` with columns `feature` and `coef`; the intercept row first, remaining rows sorted by descending absolute coefficient.

**Notes** - If a pipeline transform step does not support `get_feature_names_out()` (e.g. a bare `FunctionTransformer`), names fall back to `x0`, `x1`, ... rather than failing.

**See also** - [`tt_results`](#tt_results) for predictive performance of the same fitted model.

#### `tt_results`

```python
tt_results(pipe, X_train, y_train, X_test, y_test, tau=0.5, plot=True, axes=None)
```

Evaluate a fitted binary classifier on train and test sets using a probability threshold. Takes `predict_proba` scores for class 1, thresholds them at `tau`, then (when `plot=True`) prints `classification_report` for both sets and draws four plots: train and test confusion matrices, the test ROC curve, and the test precision-recall curve, each with a chance baseline. Always returns the computed probabilities and predictions so the plots can be recreated later without re-scoring the model.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `pipe` | fitted estimator or `Pipeline` | - | Binary classifier exposing `predict_proba`. |
| `X_train` | array-like | - | Training features. |
| `y_train` | array-like | - | Training labels (0/1). |
| `X_test` | array-like | - | Test features. |
| `y_test` | array-like | - | Test labels (0/1). |
| `tau` | `float` | `0.5` | Probability threshold for predicting the positive class. |
| `plot` | `bool` | `True` | If True, print the reports and draw the four plots. |
| `axes` | array-like of `matplotlib.axes.Axes` or `None` | `None` | At least 4 axes to draw into (used in raveled order); only consulted when `plot=True`. When provided, no figure is created and the caller handles layout and display. When None, a new 2x2 figure is created and shown. |

**Returns** - `dict` with the pieces needed to recreate the plots:

| Key | Contents |
| --- | --- |
| `probs_train` | Class-1 probabilities on the training set. |
| `probs_test` | Class-1 probabilities on the test set. |
| `y_pred_train` | 0/1 labels from thresholding `probs_train` at `tau`. |
| `y_pred_test` | 0/1 labels from thresholding `probs_test` at `tau`. |
| `tau` | The threshold used. |

**Raises** - `ValueError` if `axes` is provided but contains fewer than 4 axes.

**See also** - [`get_coefs`](#get_coefs) for inspecting the model's coefficients.

---

### Visualization

#### `plot_timeseries_cv_split`

```python
plot_timeseries_cv_split(cv_splitter, X, figsize=(14, 2.8), ax=None,
                         title="Time-series CV splits")
```

Draw a heatmap of train vs validation vs unused sample indices for each CV fold, one row per fold. Colors: light gray for unused, light blue for train, dark blue for validation. Rendering uses `imshow` without per-sample outlines so large sample counts stay readable; thin horizontal lines separate the folds.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `cv_splitter` | CV splitter | - | Object with `get_n_splits()` and `split(X)`, e.g. [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit) or `TimeSeriesSplit`. |
| `X` | array-like or `pandas.DataFrame` | - | Only `len(X)` is used. |
| `figsize` | `tuple` | `(14, 2.8)` | Figure size when `ax` is None. |
| `ax` | `matplotlib.axes.Axes` or `None` | `None` | Target axes; a new figure is created when None. |
| `title` | `str` | `"Time-series CV splits"` | Axes title. |

**Returns** - None. Displays the figure via `plt.show()`.

**See also** - [`StaggeredTimeSeriesSplit`](#staggeredtimeseriessplit), the splitter this was built to inspect.

#### `plot_gridsearchcv_scores`

```python
plot_gridsearchcv_scores(gs, x_param=None, figsize=(10, 6))
```

Plot per-fold test scores and the mean test score against one search hyperparameter. Reads `gs.cv_results_` (from `GridSearchCV`, `BayesSearchCV`, or any object exposing the same columns) and draws one line per `split*_test_score` column plus `mean_test_score`.

**Parameters**

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `gs` | fitted search object | - | Must expose `cv_results_` with `param_*` and score columns. |
| `x_param` | `str` or `None` | `None` | Hyperparameter for the x-axis, with or without the `param_` prefix. Defaults to the first `param_*` column. |
| `figsize` | `tuple` | `(10, 6)` | Figure size in inches. |

**Returns** - None. Displays the figure via `plt.show()`.

**Raises** - `ValueError` if `cv_results_` has no `param_*` columns, no score columns, or `x_param` is not among the search parameters.

**See also** - [`bayes_search_cv`](#bayes_search_cv), whose fitted search (or cached `cv_data`) provides the input.
