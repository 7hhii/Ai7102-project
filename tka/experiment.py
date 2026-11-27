"""Training, held-out evaluation, and portable experiment artifacts."""
from copy import deepcopy
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import prepare, TARGET
from .model import ForecastModel, daily_profile
from .reproducibility import seed_everything, environment


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def make_model(config, fusion):
    return ForecastModel(channels=config["channels"], kernels=config["kernels"],
                         horizon=config["horizon"], fusion=fusion,
                         forecast_mode=config.get("forecast_mode", "direct"),
                         zero_init_head=config.get("zero_init_head", False),
                         temporal_pooling=config.get("temporal_pooling", "mean"),
                         profile_hours=config.get("profile_hours"),
                         attention_weights=config.get("attention_weights", "learned"))


def predictions(model, dataset, batch_size, device):
    predicted, actual = [], []
    if model is not None:
        model.eval()
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=batch_size, shuffle=False):
            p = x[:, -1, TARGET:TARGET + 1].expand(-1, y.shape[1]) if model is None else model(x.to(device)).cpu()
            predicted.append(p.numpy())
            actual.append(y.numpy())
    return np.concatenate(predicted), np.concatenate(actual)


def original_units(array, scaling):
    return array.astype(np.float64) * scaling["scale"][TARGET] + scaling["mean"][TARGET]


def profile_inputs(dataset, scaling, profile_hours=None):
    starts = dataset.origins[:, None]
    oil = dataset.values[:, TARGET]
    history = oil[starts + np.arange(-dataset.lookback, 0)]
    profile = daily_profile(history, dataset.horizon, profile_hours).numpy()
    target = oil[starts + np.arange(dataset.horizon)].numpy()
    return tuple(original_units(a, scaling) for a in (history[:, -1:].numpy(), profile, target))


def fit_profile_weight(last, typical, actual, max_weight):
    """Choose one validation-MSE-optimal weight within the neural model's range."""
    direction = typical - last
    energy = np.sum(direction ** 2)
    if energy == 0:
        return 0.
    weight = np.sum((actual - last) * direction) / energy
    return float(np.clip(weight, 0., max_weight))


def score(predicted, actual):
    error = np.asarray(predicted, dtype=np.float64) - actual
    return {"mse": float(np.mean(error ** 2)), "mae": float(np.mean(np.abs(error)))}


def calibrate_forecast(prediction, persistence, weight):
    """Scale a forecast's departure from persistence, preserving both endpoints."""
    if not 0 <= weight <= 1:
        raise ValueError("Correction weight must be between zero and one")
    if weight == 0:
        return np.broadcast_to(persistence, prediction.shape)
    if weight == 1:
        return prediction
    return persistence + weight * (prediction - persistence)


def evaluate_model(model, dataset, config, scaling, device, correction_weight=None):
    if correction_weight is None:
        correction_weight = config.get("correction_weight", 1.)
    p, y = predictions(model, dataset, config["batch_size"], device)
    p, y = original_units(p, scaling), original_units(y, scaling)
    if correction_weight != 1.:
        last = dataset.values[dataset.origins - 1, TARGET].numpy()[:, None]
        p = calibrate_forecast(p, original_units(last, scaling), correction_weight)
    return score(p, y), p, y


def train_one(sets, config, scaling, metadata, fusion, seed, destination, device,
              evaluation_split="test"):
    seed_everything(seed)
    model = make_model(config, fusion).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  weight_decay=config["weight_decay"])
    loader = DataLoader(sets["train"], batch_size=config["batch_size"], shuffle=True,
                        generator=torch.Generator().manual_seed(seed), num_workers=0)

    def validation_mse_scaled():
        metrics, _, _ = evaluate_model(model, sets["val"], config, scaling, device)
        return metrics["mse"] / scaling["scale"][TARGET] ** 2

    best, wait, history, best_epoch = float("inf"), 0, [], 0
    best_state = None
    started = time.perf_counter()
    initial_val_mse = None
    if config.get("select_initial_checkpoint", False):
        # Include epoch zero in validation selection.
        initial_val_mse = validation_mse_scaled()
        best = initial_val_mse
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append({"epoch": 0, "train_mse_scaled": None,
                        "val_mse_scaled": initial_val_mse})
        print(f"  {fusion} seed={seed}, epoch=0: validation scaled MSE={best:.6f}", flush=True)
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total, count = 0., 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite loss; inspect the data and learning rate.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * y.numel()
            count += y.numel()
        val_mse = validation_mse_scaled()
        history.append({"epoch": epoch, "train_mse_scaled": total / count,
                        "val_mse_scaled": val_mse})
        if epoch == 1 or epoch % 5 == 0:
            print(f"  {fusion} seed={seed}, epoch={epoch}: validation scaled MSE={val_mse:.6f}",
                  flush=True)
        if val_mse < best:
            best, wait, best_epoch = val_mse, 0, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= config["patience"]:
                break
    train_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    destination.mkdir(parents=True, exist_ok=False)
    # Only tensor weights and primitive metadata: weights_only=True can load this.
    torch.save({"state_dict": best_state, "config": config, "fusion": fusion,
                "seed": seed, "scaling": scaling, "dataset": metadata,
                "correction_weight": config.get("correction_weight", 1.),
                "best_epoch": best_epoch, "evaluation_split": evaluation_split},
               destination / "checkpoint.pt")
    pd.DataFrame(history).to_csv(destination / "history.csv", index=False)
    metrics, p, y = evaluate_model(model, sets[evaluation_split], config, scaling, device)
    metrics.update({"fusion": fusion, "seed": seed, "best_epoch": best_epoch,
                    "val_mse_scaled": best, "train_seconds": train_seconds,
                    "epochs_run": epoch, "initial_val_mse_scaled": initial_val_mse,
                    "parameters": sum(v.numel() for v in model.parameters()),
                    "evaluation_split": evaluation_split,
                    "evaluation_windows": len(sets[evaluation_split])})
    save_json(destination / "metrics.json", metrics)
    np.savez_compressed(destination / "predictions.npz", prediction=p, target=y,
                        origins=sets[evaluation_split].origins)
    return metrics, p, y


def validate_config(config):
    for key in ["lookback", "horizon", "channels", "batch_size", "epochs", "patience"]:
        if not isinstance(config[key], int) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if config["learning_rate"] <= 0 or config["weight_decay"] < 0:
        raise ValueError("Invalid optimizer settings")
    if config.get("head_l2", 0.) != 0.:
        raise ValueError("Training with a separate head_l2 penalty is no longer supported")
    if config.get("attention_weights", "learned") not in {"learned", "uniform"}:
        raise ValueError("attention_weights must be learned or uniform")
    weight = config.get("correction_weight", 1.)
    if type(weight) not in (int, float) or not 0 <= weight <= 1:
        raise ValueError("correction_weight must be a number between zero and one")
    if config.get("forecast_mode", "direct") not in {"direct", "residual", "daily_profile"}:
        raise ValueError("forecast_mode must be direct, residual or daily_profile")
    if config.get("forecast_mode") == "daily_profile" and config["lookback"] % 24:
        raise ValueError("Daily profiles require complete 24-hour input days")
    if config.get("temporal_pooling", "mean") not in {"mean", "mean_last"}:
        raise ValueError("temporal_pooling must be mean or mean_last")
    if "profile_hours" in config:
        hours = config["profile_hours"]
        if (config.get("forecast_mode") != "daily_profile" or type(hours) is not int
                or not 24 <= hours <= config["lookback"] or hours % 24):
            raise ValueError("profile_hours must specify complete days within a daily profile's lookback")
    for flag in ["zero_init_head", "select_initial_checkpoint"]:
        if not isinstance(config.get(flag, False), bool):
            raise ValueError(f"{flag} must be boolean")
    if not config["seeds"] or len(set(config["seeds"])) != len(config["seeds"]):
        raise ValueError("Provide nonempty, unique seeds")
    if not config["fusions"] or len(set(config["fusions"])) != len(config["fusions"]):
        raise ValueError("Provide nonempty, unique fusions")
    if set(config["fusions"]) - {"average", "gating", "attention"}:
        raise ValueError("Unsupported fusion method")
    if not config["kernels"] or any(not isinstance(k, int) or k < 1 for k in config["kernels"]):
        raise ValueError("Kernels must be positive integers")


def run_experiment(csv, config, output, device="cpu", label="ETTh1 experiment",
                   evaluation_split="test"):
    config = deepcopy(config)
    validate_config(config)
    if evaluation_split not in {"val", "test"}:
        raise ValueError("evaluation_split must be val or test")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    sets, scaling, metadata, _ = prepare(csv, config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    save_json(output / "config.json", config)
    save_json(output / "environment.json", environment())
    save_json(output / "dataset.json", metadata)
    save_json(output / "scaling.json", scaling)
    save_json(output / "run.json", {"label": label, "device": device,
                                    "evaluation_split": evaluation_split})
    rows, first_forecasts = [], {}
    persistence, p, truth = evaluate_model(None, sets[evaluation_split], config, scaling, device)
    save_json(output / "persistence.json", {**persistence, "evaluation_split": evaluation_split})
    first_forecasts["persistence"] = p[0]
    np.savez_compressed(output / "persistence_predictions.npz", prediction=p, target=truth,
                        origins=sets[evaluation_split].origins)
    for fusion in config["fusions"]:
        for seed in config["seeds"]:
            metrics, p, truth = train_one(sets, config, scaling, metadata, fusion, seed,
                                          output / f"{fusion}_seed{seed}", device,
                                          evaluation_split=evaluation_split)
            rows.append(metrics)
            if seed == config["seeds"][0]:
                first_forecasts[fusion] = p[0]
            print(f"{fusion:9} seed={seed}, {evaluation_split}: MSE={metrics['mse']:.6f}, "
                  f"MAE={metrics['mae']:.6f}, params={metrics['parameters']}", flush=True)
    results = pd.DataFrame(rows)
    split_name = "validation" if evaluation_split == "val" else "test"
    results.to_csv(output / f"{split_name}_results.csv", index=False)
    summary = results.groupby("fusion", sort=False).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", lambda x: x.std(ddof=1) if len(x)>1 else 0.),
        mae_mean=("mae", "mean"), mae_std=("mae", lambda x: x.std(ddof=1) if len(x)>1 else 0.),
        parameters=("parameters", "first"), runs=("seed", "count"))
    summary.to_csv(output / f"{split_name}_summary.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    hours = np.arange(1, config["horizon"] + 1)
    ax.plot(hours, truth[0], color="black", linewidth=2.5, label="Observed OT")
    for name, forecast in first_forecasts.items():
        ax.plot(hours, forecast, label=name, linestyle="--" if name == "persistence" else "-")
    ax.set(xlabel="Forecast lead (hours)", ylabel="Oil temperature (original units)",
           title=f"{label}: first {evaluation_split} window, seed {config['seeds'][0]}")
    ax.legend(ncol=3)
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "forecast.png", dpi=160)
    plt.close(fig)
    print(f"Persistence: MSE={persistence['mse']:.6f}, MAE={persistence['mae']:.6f}")
    print(f"Artifacts: {output.resolve()}")
    return results
