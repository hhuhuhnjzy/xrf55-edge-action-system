
"""Shared experiment I/O and metrics for the MPS benchmarks."""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json
import os
import platform
import time

import numpy as np
import torch

from protocol import LABELS, SPLIT_SUBJECTS

LABEL_INDEX = {label: index for index, label in enumerate(LABELS)}


@dataclass
class Corpus:
    keys: np.ndarray
    label_ids: np.ndarray
    labels: np.ndarray
    subjects: np.ndarray
    features: np.ndarray

    @classmethod
    def load(cls, cache):
        with np.load(cache / "rf_features.npz", allow_pickle=False) as source:
            keys = source["keys"]
            subject = source["subjects"]
            label_ids = source["labels"]
            features = source["features"]
        labels = np.array([LABEL_INDEX[label] for label in label_ids], dtype=np.int64)
        if len(np.unique(keys)) != len(keys):
            raise ValueError("Duplicate corpus samples")
        if features.shape != (len(keys), 136):
            raise ValueError("Invalid corpus feature shape")
        for split, people in SPLIT_SUBJECTS.items():
            expected = len(people) * len(LABELS) * 20
            if np.isin(subject, people).sum() != expected:
                raise ValueError(f"Missing samples for {split}")
        return cls(keys, label_ids, labels, subject, features)

    def indices(self, split, labels=LABELS):
        return np.flatnonzero(np.isin(self.subjects, SPLIT_SUBJECTS[split]) & np.isin(self.label_ids, labels))


def cli(desc):
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results-rerun"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    return parser


def get_device(kind):
    if kind == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise ValueError("For a GPU benchmark, set PYTORCH_ENABLE_MPS_FALLBACK=0")
    if kind == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal GPU unavailable. Pass --device cpu for an explicit CPU run.")
    if kind == "cpu":
        torch.set_num_threads(min(os.cpu_count() or 1, 6))
    return torch.device(kind)


def environment(device):
    info = dict(device=device.type, torch=torch.__version__, os=platform.mac_ver()[0] or platform.platform(),
                architecture=platform.machine(), python=platform.python_version(),
                cpu_fallback=os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0"))
    if device.type == "mps":
        info["gpu"] = getattr(torch.backends.mps, "get_name", lambda: "Apple Metal")()
        info["gpu_cores"] = getattr(torch.backends.mps, "get_core_count", lambda: None)()
    return info


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def tick(device):
    synchronize(device)
    return time.perf_counter()


def tensor(array, device, dtype=None):
    return torch.as_tensor(array, device=device, dtype=dtype)


def normalize_features(x, reference):
    """Center and scale using only the designated training reference."""
    mean = x[reference].mean(axis=0)
    scale = np.maximum(x[reference].std(axis=0), 0.025)
    return (x - mean) / scale, mean, scale


def statistics(targets, predictions):
    if not len(targets):
        raise ValueError("An evaluation group is empty")
    correct = int(np.sum(targets == predictions))
    return dict(n=len(targets), correct=correct, accuracy=correct / len(targets))


def diagnostics(targets, predictions):
    return {str(int(label)): statistics(targets[targets == label], predictions[targets == label])
            for label in np.unique(targets)}


def summary(values):
    values = np.asarray(values)
    return dict(mean=float(values.mean()), sd=float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                count=len(values))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_suffix(".json.part")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)

