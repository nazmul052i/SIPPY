# -*- coding: utf-8 -*-
"""FOPDT / SOPDT transfer-function identification using scipy.optimize.

Replaces GEKKO-based identification from seeq-sysid with pure scipy.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lti, step as step_response_signal


def _fopdt_response(t: np.ndarray, Kp: float, tau: float, theta: float) -> np.ndarray:
    """Simulate FOPDT step response: G(s) = Kp * exp(-theta*s) / (tau*s + 1)."""
    y = np.zeros_like(t)
    mask = t > theta
    y[mask] = Kp * (1.0 - np.exp(-(t[mask] - theta) / max(tau, 1e-8)))
    return y


def _sopdt_response(t: np.ndarray, Kp: float, tau: float, theta: float, zeta: float) -> np.ndarray:
    """Simulate SOPDT step response: G(s) = Kp * exp(-theta*s) / (tau^2*s^2 + 2*zeta*tau*s + 1)."""
    y = np.zeros_like(t)
    mask = t > theta
    t_shifted = t[mask] - theta
    tau_sq = max(tau * tau, 1e-12)
    tau_safe = max(tau, 1e-8)

    if abs(zeta) < 1e-8:
        # Undamped: pure oscillation
        omega = 1.0 / tau_safe
        y[mask] = Kp * (1.0 - np.cos(omega * t_shifted))
    elif zeta >= 1.0:
        # Overdamped
        disc = zeta * zeta - 1.0
        sqrt_disc = np.sqrt(disc)
        s1 = (-zeta + sqrt_disc) / tau_safe
        s2 = (-zeta - sqrt_disc) / tau_safe
        if abs(s1 - s2) < 1e-12:
            # Critically damped
            s = -zeta / tau_safe
            y[mask] = Kp * (1.0 - (1.0 - s * t_shifted) * np.exp(s * t_shifted))
        else:
            y[mask] = Kp * (1.0 + (s1 * np.exp(s2 * t_shifted) - s2 * np.exp(s1 * t_shifted)) / (s2 - s1))
    else:
        # Underdamped
        omega_n = 1.0 / tau_safe
        omega_d = omega_n * np.sqrt(1.0 - zeta * zeta)
        phi = np.arctan2(zeta, np.sqrt(1.0 - zeta * zeta))
        y[mask] = Kp * (1.0 - np.exp(-zeta * omega_n * t_shifted) / np.sqrt(1.0 - zeta * zeta) * np.sin(omega_d * t_shifted + phi + np.pi / 2 - phi))

    # Fallback: use scipy lti simulation for better accuracy
    try:
        num = [Kp]
        den = [tau_sq, 2.0 * zeta * tau_safe, 1.0]
        sys = lti(num, den)
        _, y_lti = step_response_signal(sys, T=t_shifted)
        y[mask] = y_lti
    except Exception:
        pass  # keep analytical fallback

    return y


def _fopdt_cost(params: np.ndarray, t: np.ndarray, u: np.ndarray, y_meas: np.ndarray, dt: float) -> float:
    """Cost function for FOPDT identification from arbitrary input data."""
    Kp, tau, theta = params
    tau = max(tau, 1e-4)
    theta = max(theta, 0.0)

    # Simulate FOPDT response using convolution with impulse response
    n = len(t)
    h = np.zeros(n)
    t_imp = np.arange(n) * dt
    mask = t_imp > 0
    h[mask] = (Kp / max(tau, 1e-8)) * np.exp(-t_imp[mask] / max(tau, 1e-8))

    # Apply dead time by shifting
    delay_samples = int(round(theta / dt))
    if delay_samples > 0:
        h = np.concatenate([np.zeros(delay_samples), h[:n - delay_samples]])

    # Convolve input with impulse response
    y_pred = np.convolve(u, h * dt, mode='full')[:n]
    return float(np.sum((y_meas - y_pred) ** 2))


def _sopdt_cost(params: np.ndarray, t: np.ndarray, u: np.ndarray, y_meas: np.ndarray, dt: float) -> float:
    """Cost function for SOPDT identification from arbitrary input data."""
    Kp, tau, theta, zeta = params
    tau = max(tau, 1e-4)
    theta = max(theta, 0.0)

    n = len(t)
    tau_safe = max(tau, 1e-8)

    # Build impulse response for SOPDT
    try:
        num = [Kp]
        den = [tau_safe ** 2, 2.0 * zeta * tau_safe, 1.0]
        sys = lti(num, den)
        t_imp = np.arange(n) * dt
        _, h_step = step_response_signal(sys, T=t_imp)
        # Impulse response = derivative of step response
        h = np.diff(h_step, prepend=0.0) / dt
    except Exception:
        return 1e12

    # Apply dead time by shifting
    delay_samples = int(round(theta / dt))
    if delay_samples > 0:
        h = np.concatenate([np.zeros(delay_samples), h[:n - delay_samples]])

    y_pred = np.convolve(u, h * dt, mode='full')[:n]
    return float(np.sum((y_meas - y_pred) ** 2))


def identify_fopdt(
    y: np.ndarray,
    u: np.ndarray,
    ts: float,
    input_cols: list[str] | None = None,
    output_cols: list[str] | None = None,
) -> dict:
    """Identify FOPDT model for each input->output pair.

    Parameters
    ----------
    y : array (n_outputs, n_samples) — output data (deviation from initial value)
    u : array (n_inputs, n_samples) — input data (deviation from initial value)
    ts : float — sampling time

    Returns
    -------
    dict with keys: model_type, params, ts, tf_params
    """
    n_outputs = y.shape[0]
    n_inputs = u.shape[0]
    n_samples = y.shape[1]

    t = np.arange(n_samples) * ts
    params_all = {}

    for i_out in range(n_outputs):
        for i_in in range(n_inputs):
            y_meas = y[i_out] - y[i_out, 0]  # deviation variable
            u_meas = u[i_in] - u[i_in, 0]

            # Initial guesses
            if np.std(u_meas) > 1e-10 and np.std(y_meas) > 1e-10:
                Kp0 = (y_meas[-1] - y_meas[0]) / (u_meas.max() - u_meas.min() + 1e-10)
            else:
                Kp0 = 1.0
            tau0 = n_samples * ts / 4.0
            theta0 = ts

            result = minimize(
                _fopdt_cost,
                x0=[Kp0, tau0, theta0],
                args=(t, u_meas, y_meas, ts),
                method='Nelder-Mead',
                options={'maxiter': 5000, 'xatol': 1e-8, 'fatol': 1e-8},
            )

            Kp, tau, theta = result.x
            tau = max(tau, 1e-4)
            theta = max(theta, 0.0)

            mv_name = input_cols[i_in] if input_cols else f"MV{i_in}"
            cv_name = output_cols[i_out] if output_cols else f"CV{i_out}"
            pair_key = f"{mv_name}->{cv_name}"

            # Compute fit quality
            y_pred = np.convolve(
                u_meas,
                (Kp / max(tau, 1e-8)) * np.exp(-np.arange(n_samples) * ts / max(tau, 1e-8)) * ts,
                mode='full',
            )[:n_samples]
            delay_samples = int(round(theta / ts))
            if delay_samples > 0:
                y_pred = np.concatenate([np.zeros(delay_samples), y_pred[:n_samples - delay_samples]])

            ss_res = np.sum((y_meas - y_pred) ** 2)
            ss_tot = np.sum((y_meas - np.mean(y_meas)) ** 2)
            fit_pct = max(0.0, (1.0 - ss_res / max(ss_tot, 1e-12)) * 100.0)

            params_all[pair_key] = {
                "Kp": float(Kp),
                "tau": float(tau),
                "theta": float(theta),
                "fit_percent": float(fit_pct),
                "input_idx": i_in,
                "output_idx": i_out,
            }

    return {
        "model_type": "FOPDT",
        "params": params_all,
        "ts": ts,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
    }


def identify_sopdt(
    y: np.ndarray,
    u: np.ndarray,
    ts: float,
    input_cols: list[str] | None = None,
    output_cols: list[str] | None = None,
) -> dict:
    """Identify SOPDT model for each input->output pair.

    Same interface as identify_fopdt but with an additional zeta parameter.
    """
    n_outputs = y.shape[0]
    n_inputs = u.shape[0]
    n_samples = y.shape[1]

    t = np.arange(n_samples) * ts
    params_all = {}

    for i_out in range(n_outputs):
        for i_in in range(n_inputs):
            y_meas = y[i_out] - y[i_out, 0]
            u_meas = u[i_in] - u[i_in, 0]

            # Initial guesses
            if np.std(u_meas) > 1e-10 and np.std(y_meas) > 1e-10:
                Kp0 = (y_meas[-1] - y_meas[0]) / (u_meas.max() - u_meas.min() + 1e-10)
            else:
                Kp0 = 1.0
            tau0 = n_samples * ts / 4.0
            theta0 = ts
            zeta0 = 1.0

            result = minimize(
                _sopdt_cost,
                x0=[Kp0, tau0, theta0, zeta0],
                args=(t, u_meas, y_meas, ts),
                method='Nelder-Mead',
                options={'maxiter': 10000, 'xatol': 1e-8, 'fatol': 1e-8},
            )

            Kp, tau, theta, zeta = result.x
            tau = max(tau, 1e-4)
            theta = max(theta, 0.0)

            mv_name = input_cols[i_in] if input_cols else f"MV{i_in}"
            cv_name = output_cols[i_out] if output_cols else f"CV{i_out}"
            pair_key = f"{mv_name}->{cv_name}"

            # Compute fit quality using lti simulation
            try:
                num = [Kp]
                den = [max(tau, 1e-8) ** 2, 2.0 * zeta * max(tau, 1e-8), 1.0]
                sys = lti(num, den)
                t_imp = np.arange(n_samples) * ts
                _, h_step = step_response_signal(sys, T=t_imp)
                h = np.diff(h_step, prepend=0.0) / ts
                delay_samples = int(round(theta / ts))
                if delay_samples > 0:
                    h = np.concatenate([np.zeros(delay_samples), h[:n_samples - delay_samples]])
                y_pred = np.convolve(u_meas, h * ts, mode='full')[:n_samples]
            except Exception:
                y_pred = np.zeros(n_samples)

            ss_res = np.sum((y_meas - y_pred) ** 2)
            ss_tot = np.sum((y_meas - np.mean(y_meas)) ** 2)
            fit_pct = max(0.0, (1.0 - ss_res / max(ss_tot, 1e-12)) * 100.0)

            params_all[pair_key] = {
                "Kp": float(Kp),
                "tau": float(tau),
                "theta": float(theta),
                "zeta": float(zeta),
                "fit_percent": float(fit_pct),
                "input_idx": i_in,
                "output_idx": i_out,
            }

    return {
        "model_type": "SOPDT",
        "params": params_all,
        "ts": ts,
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
    }


def tf_step_response(
    model_type: str,
    params: dict,
    ts: float,
    max_steps: int = 500,
) -> dict:
    """Generate analytical step response from identified TF parameters.

    Returns dict compatible with compute_step_response() output format.
    """
    T = np.arange(0, max_steps * ts, ts)
    n_inputs = 0
    n_outputs = 0
    pair_map: dict[tuple[int, int], dict] = {}

    for pair_key, p in params.items():
        i_in = p["input_idx"]
        i_out = p["output_idx"]
        n_inputs = max(n_inputs, i_in + 1)
        n_outputs = max(n_outputs, i_out + 1)
        pair_map[(i_in, i_out)] = p

    responses_raw: dict[int, dict[int, np.ndarray]] = {}
    for inp in range(n_inputs):
        responses_raw[inp] = {}
        for out in range(n_outputs):
            p = pair_map.get((inp, out))
            if p is None:
                responses_raw[inp][out] = np.zeros(len(T))
                continue

            Kp = p["Kp"]
            tau = p["tau"]
            theta = p["theta"]

            if model_type == "FOPDT":
                responses_raw[inp][out] = _fopdt_response(T, Kp, tau, theta)
            else:
                zeta = p.get("zeta", 1.0)
                responses_raw[inp][out] = _sopdt_response(T, Kp, tau, theta, zeta)

    responses: dict[int, dict[int, list]] = {}
    for inp in range(n_inputs):
        responses[inp] = {}
        for out in range(n_outputs):
            responses[inp][out] = responses_raw[inp][out].tolist()

    return {
        "time": T.tolist(),
        "responses": responses,
        "settling_times": {},  # populated by caller
        "n_inputs": n_inputs,
        "n_outputs": n_outputs,
        "ts": ts,
    }
