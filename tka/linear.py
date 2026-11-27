"""Deterministic multivariate linear residual forecasts with ridge regularization."""
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from .data import prepare, TARGET
from .experiment import original_units, save_json, score
from .reproducibility import environment


DEFAULT_ALPHAS = (0.1, 1., 10., 100., 1000.)


def design_matrix(dataset):
    """Flatten only observed context, using the same time-major feature order."""
    contexts, targets = zip(*(dataset[index] for index in range(len(dataset))))
    x = np.stack([item.numpy() for item in contexts]).astype(np.float64)
    y = np.stack([item.numpy() for item in targets]).astype(np.float64)
    return x.reshape(len(x), -1), y, x[:, -1, TARGET:TARGET + 1]


def linear_predictions(x, last, coefficients, intercept):
    return last + x @ coefficients.T + intercept


def fit_linear(csv, config, alphas, output):
    """Fit on training windows and choose alpha by validation MSE, never test."""
    if not alphas or len(set(alphas)) != len(alphas) or any(a <= 0 for a in alphas):
        raise ValueError("Provide distinct positive ridge regularization values")
    config = {key: config[key] for key in ("lookback", "horizon", "split", "train_start_offset")
              if key in config}
    sets, scaling, metadata, _ = prepare(csv, config)
    x_train, y_train, last_train = design_matrix(sets["train"])
    x_val, y_val, last_val = design_matrix(sets["val"])
    y_original = original_units(y_val, scaling)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows, best, best_state, best_prediction = [], float("inf"), None, None
    with threadpool_limits(limits=1):
        for alpha in alphas:
            started = time.perf_counter()
            estimator = Ridge(alpha=alpha, solver="cholesky", fit_intercept=True)
            estimator.fit(x_train, y_train - last_train)
            predicted = original_units(linear_predictions(
                x_val, last_val, estimator.coef_, estimator.intercept_), scaling)
            metrics = score(predicted, y_original)
            row = {"alpha": alpha, **metrics, "fit_seconds": time.perf_counter() - started,
                   "evaluation_split": "val"}
            rows.append(row)
            print(f"Ridge alpha={alpha:g}: validation MSE={row['mse']:.6f}, "
                  f"MAE={row['mae']:.6f}", flush=True)
            if metrics["mse"] < best:
                best = metrics["mse"]
                best_state = {"alpha": alpha, "coefficients": estimator.coef_,
                              "intercept": estimator.intercept_, "metrics": metrics}
                best_prediction = predicted
    pd.DataFrame(rows).to_csv(output / "alpha_search.csv", index=False)
    np.savez_compressed(output / "model.npz", coefficients=best_state["coefficients"],
                        intercept=best_state["intercept"])
    np.savez_compressed(output / "predictions.npz", prediction=best_prediction,
                        target=y_original, origins=sets["val"].origins)
    parameter_count = best_state["coefficients"].size + best_state["intercept"].size
    saved = {"config": config, "scaling": scaling, "dataset": metadata,
             "alpha": best_state["alpha"], "evaluation_split": "val",
             "forecast_mode": "residual",
             "method": "Ridge residual on flattened multivariate history",
             "parameters": parameter_count, "solver": "cholesky", "blas_threads": 1}
    save_json(output / "model.json", saved)
    save_json(output / "metrics.json", {**best_state["metrics"], "alpha": best_state["alpha"],
                                        "parameters": parameter_count, "evaluation_split": "val"})
    save_json(output / "environment.json", environment())
    return {**best_state["metrics"], "alpha": best_state["alpha"], "parameters": parameter_count}


def linear_forecasts(folder, csv, split):
    """Return forecast origins, predictions and targets in original units."""
    if split not in {"val", "test"}:
        raise ValueError("Evaluation split must be val or test")
    folder = Path(folder)
    saved = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    sets, scaling, metadata, _ = prepare(csv, saved["config"], scaling=saved["scaling"])
    # JSON stores bounds as lists rather than Python tuples; compare canonically.
    if json.loads(json.dumps(metadata)) != saved["dataset"]:
        raise ValueError("Dataset contents, schema, or split differ from the linear model")
    x, y, last = design_matrix(sets[split])
    with np.load(folder / "model.npz", allow_pickle=False) as model:
        with threadpool_limits(limits=1):
            predicted = original_units(linear_predictions(
                x, last, model["coefficients"], model["intercept"]), scaling)
    return sets[split].origins, predicted, original_units(y, scaling)


def evaluate_linear(folder, csv, split="val"):
    _, predicted, target = linear_forecasts(folder, csv, split)
    return score(predicted, target)
