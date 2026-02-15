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


def _compute_settling_time(
    response: np.ndarray, time: np.ndarray, tolerance: float = 0.02
) -> float | None:
    """Compute the settling time for a single step response signal.

    Uses the 2% criterion: finds the last time the response is outside
    a tolerance band around the final (steady-state) value.

    Returns the settling time in seconds, 0.0 if the signal never leaves
    the band, or None if the response is all zeros / constant.
    """
    final_value = response[-1]
    abs_final = abs(final_value)

    if abs_final < 1e-12:
        # Final value is ~0; use absolute tolerance based on peak response
        peak = np.max(np.abs(response))
        if peak < 1e-12:
            return None  # trivial zero response
        band = tolerance * peak
    else:
        band = tolerance * abs_final

    outside = np.abs(response - final_value) >= band
    if not np.any(outside):
        return 0.0  # never left the band

    last_outside_idx = int(np.where(outside)[0][-1])
    if last_outside_idx + 1 < len(time):
        return float(time[last_outside_idx + 1])
    else:
        return float(time[-1])


def compute_step_response(
    model_path: str, max_steps: int = 500, settle_tolerance: float = 0.02
) -> dict:
    """Load a saved model (.npz) and compute the unit step response.

    Supports both state-space models (A, B, C, D) and IO models
    (FIR/ARX/ARMAX with NUMERATOR/DENOMINATOR).

    Simulates for a generous window, auto-detects settling time per
    MV→CV pair, and trims the time axis to max_settling_time * 1.2.

    Returns a dict with time, indexed responses, settling_times,
    n_inputs, n_outputs, ts.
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

    T = np.arange(0, max_steps * ts, ts)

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
        responses_raw: dict[int, dict[int, np.ndarray]] = {}
        for inp in range(n_inputs):
            responses[inp] = {}
            responses_raw[inp] = {}
            for out in range(n_outputs):
                arr = np.asarray(y_out[out][inp]).flatten()
                responses_raw[inp][out] = arr

    elif "NUMERATOR" in keys and "DENOMINATOR" in keys:
        # IO model (FIR, ARX, ARMAX)
        num_array = data["NUMERATOR"]
        den_array = data["DENOMINATOR"]
        n_outputs = num_array.shape[0]
        n_inputs = num_array.shape[1]
        responses = {}
        responses_raw = {}
        for inp in range(n_inputs):
            responses[inp] = {}
            responses_raw[inp] = {}
            for out in range(n_outputs):
                num = np.array(num_array[out][inp], dtype=float).flatten().tolist()
                den = np.array(den_array[out][inp], dtype=float).flatten().tolist()
                tf_sys = control.tf(num, den, ts)
                t_out, y_single = control.step_response(tf_sys, T=T, squeeze=True)
                arr = np.asarray(y_single).flatten()
                responses_raw[inp][out] = arr
    else:
        raise ValueError(
            f"Unrecognised model format. Keys found: {keys}"
        )

    # Compute settling times for each MV→CV pair
    settling_times: dict[int, dict[int, float | None]] = {}
    all_settling: list[float] = []
    for inp in range(n_inputs):
        settling_times[inp] = {}
        for out in range(n_outputs):
            st = _compute_settling_time(
                responses_raw[inp][out], T, tolerance=settle_tolerance
            )
            settling_times[inp][out] = st
            if st is not None and st > 0:
                all_settling.append(st)

    # Trim time axis: max settling * 1.2, minimum 20 steps
    if all_settling:
        trim_time = max(all_settling) * 1.2
    else:
        trim_time = 20 * ts  # fallback: 20 steps

    min_time = 20 * ts
    trim_time = max(trim_time, min_time)
    trim_idx = int(np.searchsorted(T, trim_time, side="right"))
    trim_idx = min(trim_idx, len(T))  # clamp to array length

    T_trimmed = T[:trim_idx]

    # Build trimmed response lists
    for inp in range(n_inputs):
        for out in range(n_outputs):
            responses[inp][out] = responses_raw[inp][out][:trim_idx].tolist()

    return {
        "time": T_trimmed.tolist(),
        "responses": responses,
        "settling_times": settling_times,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
        "ts": ts,
    }
