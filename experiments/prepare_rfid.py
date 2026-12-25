
"""Prepare official RFID phase windows and reuse the deployed feature extractor."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from protocol import BROWSER_LABELS, LABELS, RFID_VERSION, SPLIT_SUBJECTS, TRIALS, rfid_samples


def prepare(rfid, output, node):
    samples = rfid_samples()
    browser_hash = hashlib.sha256()
    phase = np.empty((len(samples), 23, 148), dtype=np.float32)
    data_hash = hashlib.sha256()
    for row, sample in enumerate(samples):
        source = rfid / (sample.key + ".npy")
        values = np.load(source, allow_pickle=False)
        if values.shape != (23, 148) or not np.isfinite(values).all():
            raise ValueError(f"Invalid RFID phase window {sample.key}")
        record = sample.key.encode() + b"\0" + source.read_bytes()
        data_hash.update(record)
        if sample.action in BROWSER_LABELS:
            browser_hash.update(record)
        phase[row] = values

    output.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        phase.astype("<f4", copy=False).tofile(path / "phase.f32")
        subprocess.run([node, str(Path(__file__).with_name("extract_features.mjs")),
                        path / "phase.f32", path / "features.f32"], check=True)
        features = np.fromfile(path / "features.f32", dtype="<f4").reshape(len(samples), -1)
    assert features.shape[1] == 136 and np.isfinite(features).all()
    keys = np.array([s.key for s in samples])
    subjects = np.array([s.subject for s in samples], dtype=np.int16)
    labels = np.array([s.action for s in samples], dtype=np.int16)
    np.savez_compressed(output / "rf_features.npz", keys=keys, subjects=subjects, labels=labels, features=features)
    np.save(output / "rf_phase.npy", phase, allow_pickle=False)
    metadata = dict(source=RFID_VERSION, shape=list(phase.shape), scene=1, window_seconds=5.0,
                    features=features.shape[1], labels=list(LABELS), split=SPLIT_SUBJECTS,
                    window_counts={name: len(people) * len(LABELS) * len(TRIALS)
                                   for name, people in SPLIT_SUBJECTS.items()},
                    ordered_source_sha256=data_hash.hexdigest(),
                    browser_source_sha256=browser_hash.hexdigest())
    (output / "rf_manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(samples)} official RFID windows with {features.shape[1]} features.", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cache", type=Path, default=Path("cache"))
    cli.add_argument("--node", default="node")
    options = cli.parse_args()
    prepare(options.cache / "rfid", options.cache, options.node)

