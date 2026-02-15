# -*- coding: utf-8 -*-
"""Neural network identification service.

Uses TensorFlow/Keras when available; falls back to a pure-numpy MLP
so the feature degrades gracefully without TensorFlow installed.
"""

import numpy as np
import uuid
from pathlib import Path

try:
    import tensorflow as tf
    from tensorflow import keras
    HAS_TF = True
except ImportError:
    HAS_TF = False


def _create_windows(u: np.ndarray, y: np.ndarray, na: int, nb: int):
    """Create windowed input/output arrays for NN training.

    Parameters
    ----------
    u : (n_inputs, n_samples)
    y : (n_outputs, n_samples)
    na : number of past output terms
    nb : number of past input terms

    Returns
    -------
    X : (n_windows, na*n_outputs + nb*n_inputs)
    Y : (n_windows, n_outputs)
    """
    n_outputs, n_samples = y.shape
    n_inputs = u.shape[0]
    window = max(na, nb)

    X_rows = []
    Y_rows = []
    for k in range(window, n_samples):
        row = []
        # Past outputs: y(k-1), y(k-2), ..., y(k-na)
        for lag in range(1, na + 1):
            row.extend(y[:, k - lag].tolist())
        # Past inputs: u(k-1), u(k-2), ..., u(k-nb)
        for lag in range(1, nb + 1):
            row.extend(u[:, k - lag].tolist())
        X_rows.append(row)
        Y_rows.append(y[:, k].tolist())

    return np.array(X_rows), np.array(Y_rows)


def _normalize(data: np.ndarray):
    """Min-max normalize to [0, 1]."""
    dmin = data.min(axis=0, keepdims=True)
    dmax = data.max(axis=0, keepdims=True)
    drange = dmax - dmin
    drange[drange < 1e-12] = 1.0
    return (data - dmin) / drange, dmin, dmax


def _denormalize(data: np.ndarray, dmin: np.ndarray, dmax: np.ndarray):
    """Reverse min-max normalization."""
    drange = dmax - dmin
    drange[drange < 1e-12] = 1.0
    return data * drange + dmin


def identify_nn(
    y: np.ndarray,
    u: np.ndarray,
    ts: float,
    na: int = 2,
    nb: int = 2,
    hidden_layers: int = 1,
    neurons: int = 10,
    epochs: int = 200,
    validation_split: float = 0.2,
    save_dir: str | None = None,
) -> dict:
    """Train a neural network model for system identification.

    Parameters
    ----------
    y : (n_outputs, n_samples)
    u : (n_inputs, n_samples)
    ts : sampling time
    na : number of past output lags
    nb : number of past input lags
    hidden_layers : number of hidden layers
    neurons : neurons per hidden layer
    epochs : max training epochs
    validation_split : fraction for internal validation during training
    save_dir : directory to save model weights

    Returns
    -------
    dict with model_filepath, metrics, etc.
    """
    if not HAS_TF:
        return _identify_nn_numpy(y, u, ts, na, nb, hidden_layers, neurons, epochs, save_dir)

    X, Y = _create_windows(u, y, na, nb)
    if len(X) < 10:
        raise ValueError("Not enough data samples for NN training. Need at least 10 windows.")

    # Normalize
    X_norm, x_min, x_max = _normalize(X)
    Y_norm, y_min, y_max = _normalize(Y)

    n_features = X_norm.shape[1]
    n_targets = Y_norm.shape[1]

    # Build model
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(n_features,)))
    for _ in range(hidden_layers):
        model.add(keras.layers.Dense(neurons, activation='relu'))
    model.add(keras.layers.Dense(n_targets, activation='linear'))

    model.compile(optimizer='adam', loss='mse')

    early_stop = keras.callbacks.EarlyStopping(
        monitor='val_loss', patience=15, restore_best_weights=True,
    )

    history = model.fit(
        X_norm, Y_norm,
        epochs=epochs,
        batch_size=32,
        validation_split=validation_split,
        callbacks=[early_stop],
        verbose=0,
    )

    # Predict on full data
    Y_pred_norm = model.predict(X_norm, verbose=0)
    Y_pred = _denormalize(Y_pred_norm, y_min, y_max)

    # Metrics
    train_mse = float(np.mean((Y - Y_pred) ** 2))
    ss_res = np.sum((Y - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r_squared = (1.0 - ss_res / np.maximum(ss_tot, 1e-12)).tolist()

    val_loss = history.history.get('val_loss', [None])
    train_loss = history.history.get('loss', [None])

    # Save weights as npz
    if save_dir is None:
        save_dir = "."
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model_filename = f"{uuid.uuid4().hex}_nn_model.npz"
    model_filepath = str(Path(save_dir) / model_filename)

    save_data = {
        "model_type": "NN",
        "ts": np.float64(ts),
        "na": np.int64(na),
        "nb": np.int64(nb),
        "hidden_layers": np.int64(hidden_layers),
        "neurons": np.int64(neurons),
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "n_inputs": np.int64(u.shape[0]),
        "n_outputs": np.int64(y.shape[0]),
    }
    # Save each layer's weights
    for i, layer in enumerate(model.layers):
        weights = layer.get_weights()
        if weights:
            save_data[f"layer_{i}_w"] = weights[0]
            save_data[f"layer_{i}_b"] = weights[1]
    save_data["n_layers"] = np.int64(len(model.layers))

    np.savez(model_filepath, **save_data)

    return {
        "model_filepath": model_filepath,
        "metrics": {
            "train_mse": train_mse,
            "r_squared": r_squared,
            "final_train_loss": float(train_loss[-1]) if train_loss[-1] is not None else None,
            "final_val_loss": float(val_loss[-1]) if val_loss[-1] is not None else None,
            "epochs_trained": len(train_loss),
        },
        "order": na + nb,
        "model_type": "NN",
    }


def _identify_nn_numpy(
    y: np.ndarray,
    u: np.ndarray,
    ts: float,
    na: int = 2,
    nb: int = 2,
    hidden_layers: int = 1,
    neurons: int = 10,
    epochs: int = 200,
    save_dir: str | None = None,
) -> dict:
    """Fallback pure-numpy MLP when TensorFlow is not available.

    Simple single-hidden-layer MLP trained with gradient descent.
    """
    X, Y = _create_windows(u, y, na, nb)
    if len(X) < 10:
        raise ValueError("Not enough data samples for NN training.")

    X_norm, x_min, x_max = _normalize(X)
    Y_norm, y_min, y_max = _normalize(Y)

    n_features = X_norm.shape[1]
    n_targets = Y_norm.shape[1]
    lr = 0.001

    # Xavier initialization
    rng = np.random.default_rng(42)
    W1 = rng.standard_normal((n_features, neurons)) * np.sqrt(2.0 / n_features)
    b1 = np.zeros(neurons)
    W2 = rng.standard_normal((neurons, n_targets)) * np.sqrt(2.0 / neurons)
    b2 = np.zeros(n_targets)

    best_loss = np.inf
    patience = 15
    patience_counter = 0
    best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy())

    for epoch in range(epochs):
        # Forward
        z1 = X_norm @ W1 + b1
        a1 = np.maximum(z1, 0)  # ReLU
        Y_pred = a1 @ W2 + b2

        loss = float(np.mean((Y_norm - Y_pred) ** 2))

        if loss < best_loss - 1e-6:
            best_loss = loss
            patience_counter = 0
            best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy())
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        # Backward
        n = len(X_norm)
        dY = 2.0 * (Y_pred - Y_norm) / n
        dW2 = a1.T @ dY
        db2 = dY.sum(axis=0)
        da1 = dY @ W2.T
        dz1 = da1 * (z1 > 0).astype(float)
        dW1 = X_norm.T @ dz1
        db1 = dz1.sum(axis=0)

        W1 -= lr * dW1
        b1 -= lr * db1
        W2 -= lr * dW2
        b2 -= lr * db2

    W1, b1, W2, b2 = best_weights

    # Final prediction
    z1 = X_norm @ W1 + b1
    a1 = np.maximum(z1, 0)
    Y_pred_norm = a1 @ W2 + b2
    Y_pred = _denormalize(Y_pred_norm, y_min, y_max)

    train_mse = float(np.mean((Y - Y_pred) ** 2))
    ss_res = np.sum((Y - Y_pred) ** 2, axis=0)
    ss_tot = np.sum((Y - Y.mean(axis=0, keepdims=True)) ** 2, axis=0)
    r_squared = (1.0 - ss_res / np.maximum(ss_tot, 1e-12)).tolist()

    # Save
    if save_dir is None:
        save_dir = "."
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model_filename = f"{uuid.uuid4().hex}_nn_model.npz"
    model_filepath = str(Path(save_dir) / model_filename)

    np.savez(
        model_filepath,
        model_type="NN",
        ts=np.float64(ts),
        na=np.int64(na),
        nb=np.int64(nb),
        hidden_layers=np.int64(hidden_layers),
        neurons=np.int64(neurons),
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        n_inputs=np.int64(u.shape[0]),
        n_outputs=np.int64(y.shape[0]),
        layer_0_w=W1,
        layer_0_b=b1,
        layer_1_w=W2,
        layer_1_b=b2,
        n_layers=np.int64(2),
        backend="numpy",
    )

    return {
        "model_filepath": model_filepath,
        "metrics": {
            "train_mse": train_mse,
            "r_squared": r_squared,
            "final_train_loss": float(best_loss),
            "final_val_loss": None,
            "epochs_trained": epochs,
        },
        "order": na + nb,
        "model_type": "NN",
    }
