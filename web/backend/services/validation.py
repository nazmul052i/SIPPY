# -*- coding: utf-8 -*-
"""Training / validation split service."""

import numpy as np
import pandas as pd


def train_valid_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame chronologically into training and validation sets.

    Parameters
    ----------
    df : full dataset
    train_ratio : fraction of data to use for training (0.5–1.0)

    Returns
    -------
    (train_df, valid_df)
    """
    train_ratio = max(0.5, min(1.0, train_ratio))
    n = len(df)
    split_idx = int(n * train_ratio)
    split_idx = max(1, min(split_idx, n - 1))  # ensure both splits are non-empty
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def compute_split_metrics(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_valid: np.ndarray,
    y_valid_pred: np.ndarray,
) -> dict:
    """Compute comparative metrics for training and validation sets.

    Parameters
    ----------
    y_train, y_train_pred : (n_outputs, n_train_samples)
    y_valid, y_valid_pred : (n_outputs, n_valid_samples)

    Returns
    -------
    dict with train_metrics, valid_metrics, train_size, valid_size
    """
    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
        n_outputs = y_true.shape[0]
        rmse = []
        r_squared = []
        fit_percent = []
        for ch in range(n_outputs):
            residuals = y_true[ch] - y_pred[ch]
            ss_res = float(np.sum(residuals ** 2))
            ss_tot = float(np.sum((y_true[ch] - np.mean(y_true[ch])) ** 2))
            rmse_val = float(np.sqrt(np.mean(residuals ** 2)))
            rmse.append(rmse_val)
            r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
            r_squared.append(float(r2))
            fit_pct = max(0.0, r2 * 100.0)
            fit_percent.append(float(fit_pct))
        return {
            "rmse": rmse,
            "r_squared": r_squared,
            "fit_percent": fit_percent,
        }

    return {
        "train_metrics": _metrics(y_train, y_train_pred),
        "valid_metrics": _metrics(y_valid, y_valid_pred),
        "train_size": int(y_train.shape[1]),
        "valid_size": int(y_valid.shape[1]),
    }
