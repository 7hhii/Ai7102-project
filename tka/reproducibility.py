"""Deterministic single-process training and environment capture."""
import importlib.metadata
import os
import platform
import random
import subprocess
import sys

import numpy as np
import torch


def seed_everything(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(1)


def environment():
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"],
                                            stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    return {"python": sys.version, "platform": platform.platform(), "git_commit": revision,
            "packages": {name: importlib.metadata.version(name) for name in
                         ["torch", "numpy", "pandas", "scikit-learn", "matplotlib"]},
            "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0)
            if torch.cuda.is_available() else "cpu"}
