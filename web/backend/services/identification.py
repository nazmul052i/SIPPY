# -*- coding: utf-8 -*-
"""System identification service wrapping SIPPY methods."""

import numpy as np
import pandas as pd
import uuid
from pathlib import Path
import control
from sysidbox.subspace import system_identification, SS_METHODS, IO_METHODS
from sysidbox import functionsetSIM as fsim
from sysidbox.OLSims_methods import SS_model
from sysidbox.parsim import SS_PARSIM_model
from ..config import MODELS_DIR


def _prepare_arrays(
    df: pd.DataFrame, input_cols: list[str], output_cols: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Extract input and output arrays from a DataFrame.

    Drops rows with any NaN/Inf values in the selected columns, then
    returns arrays shaped ``(n_channels, n_samples)`` as expected by the
    SIPPY identification routines.
    """
    subset = df[input_cols + output_cols].copy()
    subset = subset.apply(pd.to_numeric, errors="coerce")
    subset = subset.replace([np.inf, -np.inf], np.nan).dropna()
    u = subset[input_cols].values.T.astype(float)
    y = subset[output_cols].values.T.astype(float)
    return y, u


def _metrics_to_serializable(metrics: dict) -> dict:
    """Convert numpy arrays inside a metrics dict to plain Python lists."""
    out = {}
    for key, val in metrics.items():
        if isinstance(val, np.ndarray):
            out[key] = val.tolist()
        elif isinstance(val, (np.floating, np.integer)):
            out[key] = float(val)
        elif val is None:
            out[key] = None
        else:
            out[key] = val
    return out


def _matrix_to_list(arr) -> list:
    """Safely convert a matrix (or empty list) to a nested Python list."""
    if isinstance(arr, np.ndarray):
        return arr.tolist()
    if isinstance(arr, list) and len(arr) == 0:
        return []
    return arr


def _is_ss_model(model) -> bool:
    """Check if a model is a state-space model (has A, B, C, D matrices)."""
    return hasattr(model, 'A') and hasattr(model, 'B') and hasattr(model, 'C')


def _is_io_model(model) -> bool:
    """Check if a model is an IO model (has G transfer function)."""
    return hasattr(model, 'G') and hasattr(model, 'Yid') and not hasattr(model, 'A')


def run_identification(
    df: pd.DataFrame,
    input_cols: list[str],
    output_cols: list[str],
    method: str,
    **kwargs,
) -> dict:
    """Run system identification and persist the resulting model.

    Supports both state-space methods (N4SID, MOESP, CVA, PARSIM-K/S/P)
    and IO methods (FIR, ARX, ARMAX).
    """
    y, u = _prepare_arrays(df, input_cols, output_cols)

    id_kwargs: dict = {}

    # SS parameters
    if "SS_f" in kwargs:
        id_kwargs["SS_f"] = int(kwargs["SS_f"])
    if "SS_p" in kwargs:
        id_kwargs["SS_p"] = int(kwargs["SS_p"])

    fixed_order = kwargs.get("SS_fixed_order")
    id_kwargs["SS_fixed_order"] = (
        int(fixed_order) if fixed_order is not None else np.nan
    )

    max_order = kwargs.get("SS_max_order")
    id_kwargs["SS_max_order"] = (
        int(max_order) if max_order is not None else np.nan
    )

    if "SS_threshold" in kwargs:
        id_kwargs["SS_threshold"] = float(kwargs["SS_threshold"])
    if "SS_D_required" in kwargs:
        id_kwargs["SS_D_required"] = bool(kwargs["SS_D_required"])
    if "SS_A_stability" in kwargs:
        id_kwargs["SS_A_stability"] = bool(kwargs["SS_A_stability"])
    if "SS_PK_B_reval" in kwargs:
        id_kwargs["SS_PK_B_reval"] = bool(kwargs["SS_PK_B_reval"])

    ic_value = kwargs.get("IC")
    id_kwargs["IC"] = ic_value if ic_value is not None else "None"

    if "SS_orders" in kwargs:
        id_kwargs["SS_orders"] = list(kwargs["SS_orders"])

    if "centering" in kwargs:
        id_kwargs["centering"] = str(kwargs["centering"])

    if "sampling_rate" in kwargs:
        id_kwargs["tsample"] = float(kwargs["sampling_rate"])

    # IO model parameters
    if "FIR_orders" in kwargs:
        id_kwargs["FIR_orders"] = list(kwargs["FIR_orders"])
    if "ARX_orders" in kwargs:
        id_kwargs["ARX_orders"] = list(kwargs["ARX_orders"])
    if "ARMAX_orders" in kwargs:
        id_kwargs["ARMAX_orders"] = list(kwargs["ARMAX_orders"])
    if "na_ord" in kwargs:
        id_kwargs["na_ord"] = list(kwargs["na_ord"])
    if "nb_ord" in kwargs:
        id_kwargs["nb_ord"] = list(kwargs["nb_ord"])
    if "nc_ord" in kwargs:
        id_kwargs["nc_ord"] = list(kwargs["nc_ord"])
    if "delays" in kwargs:
        id_kwargs["delays"] = list(kwargs["delays"])
    if "max_iterations" in kwargs:
        id_kwargs["max_iterations"] = int(kwargs["max_iterations"])

    # Run identification
    model = system_identification(y, u, id_method=method, **id_kwargs)

    # Extract results based on model type
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_filename = f"{uuid.uuid4().hex}_model.npz"
    model_filepath = str(MODELS_DIR / model_filename)

    if isinstance(model, (SS_model, SS_PARSIM_model)):
        # State-space model (N4SID, MOESP, CVA, PARSIM)
        _, y_predicted = fsim.SS_lsim_process_form(
            model.A, model.B, model.C, model.D, u, model.x0
        )
        metrics = fsim.model_quality(y, y_predicted, A=model.A)
        model.save(model_filepath)

        return {
            "model_filepath": model_filepath,
            "metrics": _metrics_to_serializable(metrics),
            "order": int(model.n),
            "matrices": {
                "A": _matrix_to_list(model.A),
                "B": _matrix_to_list(model.B),
                "C": _matrix_to_list(model.C),
                "D": _matrix_to_list(model.D),
                "K": _matrix_to_list(model.K),
            },
        }
    else:
        # IO model (FIR, ARX, ARMAX)
        y_predicted = model.Yid
        if y_predicted is not None:
            y_predicted = np.atleast_2d(y_predicted)
            metrics = fsim.model_quality(y, y_predicted)
        else:
            metrics = {"rmse": [0.0], "nrmse": [0.0], "r_squared": [0.0], "fit_percent": [0.0]}

        # Determine model order
        if hasattr(model, 'na') and hasattr(model, 'nb'):
            na_val = model.na if model.na is not None else 0
            nb_val = model.nb if model.nb is not None else 0
            if isinstance(na_val, (list, np.ndarray)):
                order = int(np.max(na_val) + np.max(nb_val))
            else:
                order = int(na_val) + int(nb_val)
        else:
            order = 0

        # Save IO model data
        save_data = {"model_type": method, "Vn": model.Vn, "ts": model.ts}
        if hasattr(model, 'NUMERATOR'):
            save_data["NUMERATOR"] = np.array(model.NUMERATOR, dtype=object)
        if hasattr(model, 'DENOMINATOR'):
            save_data["DENOMINATOR"] = np.array(model.DENOMINATOR, dtype=object)
        if model.Yid is not None:
            save_data["Yid"] = model.Yid
        np.savez(model_filepath, **save_data)

        return {
            "model_filepath": model_filepath,
            "metrics": _metrics_to_serializable(metrics),
            "order": order,
            "matrices": {},
        }


def simulate_model(
    model_path: str,
    df: pd.DataFrame,
    input_cols: list[str],
    output_cols: list[str],
) -> dict:
    """Load a saved model and simulate it against a dataset."""
    model = SS_model.load(model_path)
    y, u = _prepare_arrays(df, input_cols, output_cols)

    _, y_predicted = fsim.SS_lsim_process_form(
        model.A, model.B, model.C, model.D, u, model.x0
    )
    metrics = fsim.model_quality(y, y_predicted, A=model.A)

    y_actual_dict: dict[str, list[float]] = {}
    y_predicted_dict: dict[str, list[float]] = {}
    for idx, col_name in enumerate(output_cols):
        y_actual_dict[col_name] = y[idx].tolist()
        y_predicted_dict[col_name] = y_predicted[idx].tolist()

    return {
        "y_actual": y_actual_dict,
        "y_predicted": y_predicted_dict,
        "metrics": _metrics_to_serializable(metrics),
    }


def compare_models(
    model_paths: list[str],
    df: pd.DataFrame,
    input_cols: list[str],
    output_cols: list[str],
) -> list[dict]:
    """Load multiple models, simulate each, and return comparative metrics."""
    y, u = _prepare_arrays(df, input_cols, output_cols)
    results: list[dict] = []

    for model_path in model_paths:
        model = SS_model.load(model_path)
        _, y_predicted = fsim.SS_lsim_process_form(
            model.A, model.B, model.C, model.D, u, model.x0
        )
        metrics = fsim.model_quality(y, y_predicted, A=model.A)

        y_actual_dict: dict[str, list[float]] = {}
        y_predicted_dict: dict[str, list[float]] = {}
        for idx, col_name in enumerate(output_cols):
            y_actual_dict[col_name] = y[idx].tolist()
            y_predicted_dict[col_name] = y_predicted[idx].tolist()

        results.append({
            "model_path": model_path,
            "order": int(model.n),
            "y_actual": y_actual_dict,
            "y_predicted": y_predicted_dict,
            "metrics": _metrics_to_serializable(metrics),
        })

    return results


def compute_step_response(model_path: str, n_steps: int = 100) -> dict:
    """Load a saved model (.npz) and compute the unit step response.

    Supports both state-space models (A, B, C, D) and IO models
    (FIR/ARX/ARMAX with NUMERATOR/DENOMINATOR).

    Returns a dict with time, indexed responses, n_inputs, n_outputs, ts.
    """
    data = np.load(model_path, allow_pickle=True)
    keys = list(data.keys())

    # Determine sampling time
    if "ts" in keys:
        ts = float(data["ts"])
    else:
        ts = 1.0

    if ts <= 0:
        ts = 1.0

    T = np.arange(0, n_steps * ts, ts)

    if "A" in keys and "B" in keys and "C" in keys and "D" in keys:
        # State-space model
        A = np.array(data["A"], dtype=float)
        B = np.array(data["B"], dtype=float)
        C = np.array(data["C"], dtype=float)
        D = np.array(data["D"], dtype=float)
        sys = control.ss(A, B, C, D, ts)
        t_out, y_out = control.step_response(sys, T=T, squeeze=False)
        # y_out shape: (n_outputs, n_inputs, n_time) for MIMO
        n_outputs = C.shape[0]
        n_inputs = B.shape[1]
        responses: dict[int, dict[int, list[float]]] = {}
        for inp in range(n_inputs):
            responses[inp] = {}
            for out in range(n_outputs):
                responses[inp][out] = y_out[out][inp].tolist()

    elif "NUMERATOR" in keys and "DENOMINATOR" in keys:
        # IO model (FIR, ARX, ARMAX)
        num_array = data["NUMERATOR"]
        den_array = data["DENOMINATOR"]
        n_outputs = num_array.shape[0]
        n_inputs = num_array.shape[1]
        responses = {}
        for inp in range(n_inputs):
            responses[inp] = {}
            for out in range(n_outputs):
                num = np.array(num_array[out][inp], dtype=float).flatten().tolist()
                den = np.array(den_array[out][inp], dtype=float).flatten().tolist()
                tf_sys = control.tf(num, den, ts)
                t_out, y_single = control.step_response(tf_sys, T=T, squeeze=True)
                responses[inp][out] = np.asarray(y_single).flatten().tolist()
    else:
        raise ValueError(
            f"Unrecognised model format. Keys found: {keys}"
        )

    return {
        "time": T.tolist(),
        "responses": responses,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
        "ts": ts,
    }
