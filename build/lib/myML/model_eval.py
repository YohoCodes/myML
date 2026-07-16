"""Model inspection and binary classification evaluation helpers (coefficients, ROC/PR, confusion)."""

# Sklearn modules
from sklearn.pipeline import Pipeline
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import classification_report
from sklearn.metrics import RocCurveDisplay
from sklearn.metrics import PrecisionRecallDisplay

# Data libraries
import pandas as pd
import numpy as np

# Plotting libraries
import matplotlib.pyplot as plt

def get_coefs(m, plot = False, feature_names = None, figsize = (5,5), figtitle = None, intercept = True, max_features = None):
    """Extract linear model coefficients (and intercept) as a sorted DataFrame.

    Works with a fitted linear estimator or a :class:`~sklearn.pipeline.Pipeline`
    whose last step is linear. Feature names come from the pipeline's
    ``get_feature_names_out()`` when possible, else ``feature_names_in_`` or
    generic ``x0``, ``x1``, ...

    Args:
        m: Fitted sklearn linear model or Pipeline ending in a linear estimator.
        plot: If True, draw a horizontal bar chart of coefficients.
        feature_names: Optional list/array of names for non-intercept columns; overrides
            automatic names when provided.
        figsize: ``(width, height)`` in inches for the plot.
        figtitle: Optional matplotlib title when ``plot`` is True.
        intercept: If False and ``plot`` is True, omit the intercept from the chart.
        max_features: If set, retain at most this many non-intercept features by largest
            absolute coefficient (applies to both returned DataFrame and plot).

    Returns:
        ``pandas.DataFrame`` with columns ``feature`` and ``coef``, intercept first,
        remaining rows sorted by descending absolute coefficient.
    """
    
    # Last step of a Pipeline is the estimator; otherwise m is the fitted model itself
    w0 = m[-1].intercept_ if isinstance(m, Pipeline) else m.intercept_
    w1 = m[-1].coef_ if isinstance(m, Pipeline) else m.coef_
    w = np.concatenate((w0.reshape(-1), w1.reshape(-1)))
    # Names for transformed columns (after preprocessor); optional override via feature_names
    if feature_names is None:
        if isinstance(m, Pipeline):
            try:
                # Requires every transform step to support get_feature_names_out (e.g. not a bare FunctionTransformer)
                feature_names = m[:-1].get_feature_names_out()
            except Exception:
                # Fallback so fitted models still work without refitting (e.g. old pipelines)
                n_coef = int(np.size(m[-1].coef_))
                feature_names = np.array([f"x{i}" for i in range(n_coef)], dtype=object)
        else:
            feature_names = m.feature_names_in_
    feature_names = np.concatenate((['intercept'], feature_names))
    # Create a data frame (do NOT sort here - for plotting, sort later)
    w_df = pd.DataFrame({'feature': feature_names, 'coef': w})
    if max_features is not None:
        is_intercept = w_df['feature'] == 'intercept'
        intercept_rows = w_df[is_intercept]
        feat_rows = w_df[~is_intercept].copy()
        feat_rows = feat_rows.assign(_abs=feat_rows['coef'].abs()).nlargest(max_features, '_abs').drop(columns='_abs')
        w_df = pd.concat([intercept_rows, feat_rows], ignore_index=True)
        # Keep order for clarity; no sort yet

    if plot:
        plot_df = w_df.copy()
        if not intercept:
            plot_df = plot_df[plot_df['feature'] != 'intercept']  # bar chart: coefficients only
        # Sort features so largest |coef| are at the top of the plot
        plot_df = plot_df.assign(_abs=plot_df['coef'].abs()).sort_values("_abs", ascending=False).drop(columns='_abs')
        plt.figure(figsize=figsize)
        plt.barh(plot_df['feature'], plot_df['coef'])
        plt.ylabel('Features')
        plt.xlabel('Coefficient Value')
        plt.axvline(x=0, color=".5")
        if figtitle is not None:
            plt.title(figtitle)
        plt.grid()
        plt.gca().invert_yaxis()  # So the largest coefficient appears at the top
        plt.show()
    
    # For df return, sort with largest values at the top (descending by absolute value, except intercept remains first)
    is_intercept = w_df['feature'] == 'intercept'
    intercept_rows = w_df[is_intercept]
    feat_rows = w_df[~is_intercept].copy()
    feat_rows = feat_rows.assign(_abs=feat_rows['coef'].abs()).sort_values('_abs', ascending=False).drop(columns='_abs')
    w_df_sorted = pd.concat([intercept_rows, feat_rows], ignore_index=True)

    return w_df_sorted

def tt_results(pipe, X_train, y_train, X_test, y_test, tau=0.5, plot=True, axes=None):
    """Evaluate a binary classifier on train/test using a probability threshold.

    Uses ``predict_proba`` for class 1, then applies ``tau`` to obtain hard labels.
    When ``plot`` is True, shows train and test confusion matrices, the test ROC
    curve, and the test precision-recall curve; and prints
    :func:`~sklearn.metrics.classification_report` for both sets. Always returns
    the computed probabilities and predictions so the plots can be recreated later.

    Args:
        pipe: Fitted sklearn estimator or Pipeline with ``predict_proba`` (binary).
        X_train: Training features.
        y_train: Training labels (0/1).
        X_test: Test features.
        y_test: Test labels (0/1).
        tau: Probability threshold for predicting the positive class.
        plot: If True, draw the four evaluation plots
            (confusion matrices + ROC + precision-recall).
        axes: Optional array-like of at least 4 matplotlib Axes to draw into
            (used in raveled order). Only used when ``plot`` is True. When provided,
            no figure is created and the caller is responsible for layout and display;
            when None, a new 2x2 figure is created and shown.

    Returns:
        dict: Everything needed to recreate the plots, with keys:
            ``probs_train`` (array of class-1 probabilities on the training set),
            ``probs_test`` (array of class-1 probabilities on the test set),
            ``y_pred_train`` (0/1 labels from thresholding ``probs_train`` at ``tau``),
            ``y_pred_test`` (0/1 labels from thresholding ``probs_test`` at ``tau``),
            ``tau`` (the threshold used).

    Raises:
        ValueError: If ``axes`` is provided but contains fewer than 4 axes.
    """

    # Get the probability of the event happening (Class 1)
    probs_train = pipe.predict_proba(X_train)[:, 1]
    probs_test = pipe.predict_proba(X_test)[:, 1]

    # Extracting the class probabilities
    y_fit = (probs_train > tau).astype(int)
    y_pred = (probs_test > tau).astype(int)

    if plot:
        # Use caller-supplied axes when given; otherwise create a fresh 2x2 figure
        created_fig = axes is None
        if created_fig:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = np.ravel(axes)
        if axes.size < 4:
            raise ValueError(f"axes must contain at least 4 axes, got {axes.size}.")

        # Train Confusion Matrix
        ConfusionMatrixDisplay.from_predictions(y_train, y_fit, ax=axes[0])
        axes[0].set_title("Train Confusion Matrix")
        print(f"Train Results:")
        print(classification_report(y_train, y_fit))

        # Test Confusion Matrix
        ConfusionMatrixDisplay.from_predictions(y_test, y_pred, ax=axes[1])
        axes[1].set_title("Test Confusion Matrix")
        print(f"Test Results:")
        print(classification_report(y_test, y_pred))

        # ROC Curve for test set (chance = diagonal TPR = FPR)
        RocCurveDisplay.from_estimator(pipe, X_test, y_test, ax=axes[2])
        axes[2].plot([0, 1], [0, 1], linestyle="--", color="0.5", linewidth=1, label="Chance")
        axes[2].legend(loc="lower right")
        axes[2].set_title("Test ROC Curve")

        # Precision-Recall curve for test set (chance = precision = N+ / N)
        PrecisionRecallDisplay.from_estimator(pipe, X_test, y_test, ax=axes[3])
        n_pos = np.sum(y_test == 1)
        n = len(y_test)
        baseline_pr = n_pos / n if n else 0.0
        axes[3].axhline(
            y=baseline_pr,
            linestyle="--",
            color="0.5",
            linewidth=1,
            label="Chance",
        )
        axes[3].legend(loc="upper right")
        axes[3].set_title("Test Precision-Recall Curve")

        # Only manage layout/display for a figure this function created;
        # caller-supplied axes belong to the caller's figure.
        if created_fig:
            fig.tight_layout()
            plt.show()

    # Return the computed pieces so plots can be recreated without refitting
    return {
        "probs_train": probs_train,
        "probs_test": probs_test,
        "y_pred_train": y_fit,
        "y_pred_test": y_pred,
        "tau": tau,
    }
