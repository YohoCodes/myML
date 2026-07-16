"""Bayesian hyperparameter search wrapper around scikit-optimize with tqdm progress."""

import json
import os

import joblib
from sklearn.model_selection import StratifiedKFold
from skopt import BayesSearchCV
from tqdm import tqdm


class tqdm_callback:
    """Progress bar hook for :class:`skopt.BayesSearchCV` ``fit(..., callback=...)``."""

    def __init__(self, total):
        """Create a tqdm bar that will be advanced once per completed search iteration.

        Args:
            total: Expected number of callback invocations (typically ``n_iter``).
        """
        self.pbar = tqdm(total=total)

    def __call__(self, res):
        """Advance the progress bar by one step (``BayesSearchCV`` callback API).

        Args:
            res: Optimizer result object passed by ``BayesSearchCV`` (unused).
        """
        self.pbar.update(1)


def bayes_search_cv(
    model,
    X_train,
    y_train,
    parameters,
    cvs,
    model_name="",
    n_iter=25,
    random_state=90,
    export_results=False,
    force=False,
    scoring='accuracy',
    path=None
):
    """Run :class:`skopt.BayesSearchCV` with a caller-supplied CV splitter and optional disk cache.

    Uses the ``scoring`` metric (default accuracy). When ``force`` is False, prompts before
    running; if the user skips, attempts to load prior results from ``{path}/{model_name}_*``
    (the current directory when ``path`` is None).

    Parameters
    ----------
    model : sklearn estimator
        Pipeline or estimator compatible with ``BayesSearchCV``.
    X_train, y_train
        Training features and labels (full training set used by the search).
    parameters : dict
        Mapping of hyperparameter names to skopt space objects (see scikit-optimize docs).
    cvs : sklearn cross-validator
        Object with ``split`` and ``get_n_splits`` (e.g. time-series or stratified K-fold).
    model_name : str, default ""
        Base name for ``{model_name}_cv_results.json`` and ``{model_name}_cv_data.joblib``.
    n_iter : int, default 25
        Bayesian optimization iterations.
    random_state : int, default 90
        Seed for the search (and any randomized steps in the estimator).
    export_results : bool, default False
        If True, write JSON summary and joblib of ``cv_results_`` after a successful fit.
    force : bool, default False
        If True, run immediately without prompting; if False, prompt or load cache on skip.
    scoring : str or callable, default ``'accuracy'``
        Metric name or scorer for ``BayesSearchCV``.
    path : str or None, default None
        Directory for the cache files (both export and load). None uses the current
        directory. A provided directory is created on export if it does not exist.

    Returns
    -------
    tuple
        ``(search, results, cv_data)`` where ``search`` is the fitted ``BayesSearchCV``
        (or ``None`` when loading from cache), ``results`` is a dict with best ``params``
        and aggregate scores, and ``cv_data`` is ``cv_results_``. If cache load fails after
        skip, returns ``(None, None, None)``.
    """

    # Resolve the cache directory: current directory when no path is given
    out_dir = "." if path is None else path
    results_file = os.path.join(out_dir, f"{model_name}_cv_results.json")
    cv_data_file = os.path.join(out_dir, f"{model_name}_cv_data.joblib")

    if not force:
        # Check with user before running
        response = input("To run the Baye's Search Cross Validation, type 'y' and then press enter. To skip, press enter.")
        # Check response from user input
        if response != 'y':
            # Load cached summary (JSON) and full cv_results (joblib; arrays not JSON-safe)
            try:
                with open(results_file, "r") as f:
                    results = json.load(f)
                cv_data = joblib.load(cv_data_file)
                return None, results, cv_data
            except Exception:
                print("No results found. Please run the Baye's Search Cross Validation first.")
                return None, None, None

    # # Cross Validation Split
    # cvs = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    # Use BayesSearchCV to find the best parameters
    search = BayesSearchCV(
        estimator=model,
        search_spaces=parameters,
        cv=cvs,
        scoring=scoring,
        n_iter=n_iter,
        random_state=random_state,
        verbose=100
    )
    # Pass it to the fit method
    search_callback = tqdm_callback(total=n_iter) # Match n_iter
    # Fit the search directly
    search.fit(X_train, y_train, callback=search_callback)
    # Save best parameters and score summary to a JSON file
    best_i = search.best_index_
    best_avg_score = float(search.cv_results_["mean_test_score"][best_i])
    best_std_score = float(search.cv_results_["std_test_score"][best_i])
    results = {
        "params": dict(search.best_params_),  # OrderedDict to dict
        "avg_score": best_avg_score,
        "std_score": best_std_score,
        "var_score": best_std_score ** 2
    }
    # Extract the cv_results_: History of the search
    cv_data = search.cv_results_

    if export_results:
        # Ensure the target directory exists (no-op for the current directory)
        os.makedirs(out_dir, exist_ok=True)
        # Export results as JSON
        with open(results_file, "w") as f:
            json.dump(results, f, indent=4)
        # Export cv data as joblib
        joblib.dump(cv_data, cv_data_file)
        print(f"Results saved to {results_file} and {cv_data_file}")

    return search, results, cv_data