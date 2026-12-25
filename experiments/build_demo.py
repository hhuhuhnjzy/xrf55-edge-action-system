"""Build the same offline application with archived or locally regenerated experiment data."""
import argparse
import json
from pathlib import Path
import subprocess
import shutil
import tempfile

import numpy as np

from protocol import (ACTION, BROWSER_LABELS, DEMO_TRIALS, FOLDS, LABELS, PAPER, RFID_VERSION,
                      SEEDS, SPLIT_SUBJECTS, rfid_samples)

ROOT = Path(__file__).resolve().parent.parent


def load(output, name):
    return json.loads((output / (name + ".json")).read_text())


def evidence(output):
    zero = load(output, "zeroshot")
    cal = load(output, "calibration")
    data = dict(labels={key: name for key, (name, _) in ACTION.items()}, labelOrder=LABELS,
                zero=zero["aggregate"], calibration=cal["aggregate"]["fusion_paired"],
                incremental=load(output, "incremental")["aggregate"], distill=load(output, "distillation")["aggregate"])
    data["folds"] = [dict(unseen=fold) for fold in FOLDS]
    if not any((output / f"{name}_predictions.npz").exists() for name in ("zeroshot", "calibration")):
        return data
    with np.load(output / "zeroshot_predictions.npz", allow_pickle=False) as raw, \
         np.load(output / "calibration_predictions.npz", allow_pickle=False) as calibrated:
        mask_ids = raw["labels_test"]
        if not np.array_equal(raw["keys_test"], calibrated["test_keys"]):
            raise ValueError("Zero-shot results are not aligned")
        for i, unseen in enumerate(FOLDS, start=1):
            mask = np.flatnonzero(np.isin(mask_ids, unseen))
            raw_scores = raw[f"f{i}_s{SEEDS[0]}_fusion_paired_scores"]
            calibrated_scores = calibrated[f"fold{i}_s{SEEDS[0]}_fusion_paired_scores"]
            clips = [dict(key=str(raw["keys_test"][j]), actual=int(mask_ids[j]),
                          raw=raw_scores[j].tolist(), calibrated=calibrated_scores[j].tolist()) for j in mask]
            data["folds"][i - 1]["clips"] = clips
    return data


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")


def export_rfid(cache, target):
    """Select the 8-class application subset from the 12-class experiment cache."""
    meta = load(cache, "rf_manifest")
    if meta["source"] != RFID_VERSION or not meta.get("browser_source_sha256"):
        raise ValueError("Rebuild the RFID cache using prepare_rfid.py before exporting")
    samples = rfid_samples()
    split = {person: group for group, people in SPLIT_SUBJECTS.items() for person in people}
    indices = [i for i, sample in enumerate(samples) if sample.action in BROWSER_LABELS]
    entries = [dict(subject=s.subject, label=s.action, trial=s.trial, split=split[s.subject])
               for s in (samples[i] for i in indices)]
    replay = [i for i, row in enumerate(entries) if row["split"] == "test" and row["trial"] in DEMO_TRIALS]
    with np.load(cache / "rf_features.npz", allow_pickle=False) as raw:
        if (raw["keys"].tolist() != [s.key for s in samples]
                or raw["subjects"].tolist() != [s.subject for s in samples]
                or raw["labels"].tolist() != [s.action for s in samples]):
            raise ValueError("Unexpected RFID sample order or labels")
        if raw["features"].shape != (len(samples), 136):
            raise ValueError("Unexpected feature matrix size")
        features = raw["features"][indices].astype("<f4", copy=False)
    phase = np.load(cache / "rf_phase.npy", mmap_mode="r", allow_pickle=False)
    if phase.shape != (len(samples), 23, 148):
        raise ValueError("Unexpected phase matrix size")
    clips = phase[[indices[i] for i in replay]].astype("<f4", copy=False)
    if not np.isfinite(features).all() or not np.isfinite(clips).all():
        raise ValueError("Non-finite values in browser data")
    features.tofile(target / "features.f32")
    clips.tofile(target / "recordings.f32")
    write_json(target / "manifest.json", dict(
        paper=PAPER, source=RFID_VERSION, dataset="XRF55_1 v3 · Scene 1 · processed RFID phase",
        source_name_pattern="Scene1/Scene1/RFID/{subject:02d}_{label:02d}_{trial:02d}.npy",
        ordered_source_sha256=meta["browser_source_sha256"], label_ids=BROWSER_LABELS,
        signal_shape=[23, 148], window_seconds=5, feature_dimensions=136,
        entries=entries, demo=[entries[i] for i in replay]))


def build(results, target, node, cache=None, data_dir=None):
    with tempfile.TemporaryDirectory() as temp:
        directory = data_dir or Path(temp)
        if directory.resolve() == (ROOT / "data").resolve():
            raise ValueError("Use a separate directory to preserve the archived dataset")
        directory.mkdir(parents=True, exist_ok=True)
        if (directory / "browser-benchmark.json").exists():
            raise ValueError("Use a directory without an old browser benchmark")
        if cache is None:
            for name in ("manifest.json", "features.f32", "recordings.f32"):
                shutil.copyfile(ROOT / "data" / name, directory / name)
        else:
            export_rfid(cache, directory)
        write_json(directory / "gpu-evidence.json", evidence(results))
        subprocess.run([node, ROOT / "scripts/build.mjs", target, directory], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("XRF55三方向_离线演示.html"))
    parser.add_argument("--cache", type=Path, help="Rebuild the browser subset from the prepared RFID cache")
    parser.add_argument("--data-dir", type=Path, help="Keep the exported data in this directory")
    parser.add_argument("--node", default="node")
    args = parser.parse_args()
    build(args.results, args.output, args.node, args.cache, args.data_dir)
