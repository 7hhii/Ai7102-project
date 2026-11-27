"""Chronological forecasting windows with train-only normalization."""
from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

FEATURES = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
TARGET = FEATURES.index("OT")


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_frame(path):
    frame = pd.read_csv(path)
    missing = {"date", *FEATURES} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("Dates must be valid, unique, and chronologically ordered.")
    if not (dates.diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Expected regularly spaced hourly data; do not silently bridge gaps.")
    values = frame[FEATURES].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("All feature values must be finite.")
    return frame, values


def split_bounds(n, protocol, *, dates=None):
    start = 0
    if protocol == "etth1_calendar":
        if dates is None or len(dates) != n or n == 0:
            raise ValueError("The ETTh1 calendar split requires a timestamp for every row")
        index = pd.DatetimeIndex(dates)
        # Each boundary starts a new period; June 26 includes its last available hour.
        boundaries = pd.to_datetime(["2016-07-01", "2017-10-25", "2018-02-22", "2018-06-27"])
        if index[0] > boundaries[0] or index[-1] < boundaries[-1] - pd.Timedelta(days=1):
            raise ValueError("ETTh1 calendar split requires data from July 1, 2016 through June 26, 2018")
        start, a, b, c = index.searchsorted(boundaries).tolist()
    elif protocol == "ett":
        # Explicit 30-day-month convention used by the original Informer loader.
        a, b, c = 12 * 30 * 24, 16 * 30 * 24, 20 * 30 * 24
        if n < c:
            raise ValueError(f"ETT protocol needs at least {c} rows; found {n}.")
    elif protocol == "ratio":
        a, b, c = int(n * .6), int(n * .8), n
    else:
        raise ValueError(f"Unknown split protocol: {protocol}")
    return {"train": (start, a), "val": (a, b), "test": (b, c)}


class Windows(Dataset):
    """A target stays in one split; its context may use earlier observed rows.

    Rolling evaluation observes the true past at every forecast origin. No future
    load values or future oil temperatures are included in model inputs.
    """
    def __init__(self, normalized, start, end, lookback, horizon):
        if lookback < 1 or horizon < 1 or not 0 <= start < end <= len(normalized):
            raise ValueError("Invalid window length or split bounds.")
        self.values = torch.as_tensor(normalized, dtype=torch.float32)
        self.lookback, self.horizon = lookback, horizon
        self.origins = np.arange(max(start, lookback), end - horizon + 1)
        if len(self.origins) == 0:
            raise ValueError("Split is too short for the requested context and horizon.")

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, index):
        origin = int(self.origins[index])
        return (self.values[origin - self.lookback:origin],
                self.values[origin:origin + self.horizon, TARGET])


def prepare(path, config, scaling=None):
    frame, values = read_frame(path)
    bounds = split_bounds(len(values), config["split"], dates=frame["date"])
    if scaling is None:
        start, end = bounds["train"]
        scaler = StandardScaler().fit(values[start:end])
        scaling = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    mean = np.array(scaling["mean"], dtype=np.float64)
    scale = np.array(scaling["scale"], dtype=np.float64)
    normalized = ((values - mean) / scale).astype(np.float32)
    sets = {name: Windows(normalized, *pair, config["lookback"], config["horizon"])
            for name, pair in bounds.items()}
    if "train_start_offset" in config:
        offset = config["train_start_offset"]
        if type(offset) is not int or offset < config["lookback"]:
            raise ValueError("train_start_offset must provide enough training history for the lookback")
        start, end = bounds["train"]
        sets["train"] = Windows(normalized, start + offset, end, config["lookback"], config["horizon"])
    metadata = {"sha256": file_hash(path), "rows": len(values), "bounds": bounds,
                "features": FEATURES, "target": "OT"}
    return sets, scaling, metadata, frame


def development_fold(path, config, period, plan):
    """Fit the scaler before the stopping block and keep scored targets inside the outer fold."""
    frame, values = read_frame(path)
    index = pd.DatetimeIndex(frame.date)
    score_start = pd.Timestamp(period["start"])
    cuts = [pd.Timestamp(plan["fit_start"]), score_start - pd.Timedelta(days=plan["inner_stop_days"]),
            score_start, pd.Timestamp(period["end_exclusive"])]
    a, b, c, d = [index.get_loc(cut) for cut in cuts]
    bounds = {"train": (a, b), "val": (b, c), "score": (c, d)}
    scaler = StandardScaler().fit(values[a:b])
    scaled = ((values[:d] - scaler.mean_) / scaler.scale_).astype(np.float32)
    sets = {name: Windows(scaled, *pair, config["lookback"], config["horizon"])
            for name, pair in bounds.items()}
    metadata = dict(bounds=bounds, features=FEATURES, target="OT", sha256=plan["dataset_sha256"])
    return sets, {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}, metadata
