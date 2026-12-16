
"""Verify reported accuracies against saved test predictions and export the comparison table."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from protocol import BATCHES, FOLDS, LABELS, SEEDS, SPLIT_SUBJECTS


def metadata(key):
    return tuple(map(int, key.split("_")))


def true_labels(keys):
    rows = list(map(metadata, keys))
    assert set(row[0] for row in rows) == set(SPLIT_SUBJECTS["test"])
    return np.array([row[1] for row in rows])


def verify_metric(expected, labels, predicted):
    assert len(labels) == len(predicted) == expected["n"]
    assert (labels == predicted).sum() == expected["correct"]
    assert math.isclose(float((labels == predicted).mean()), expected["accuracy"], abs_tol=1e-12)


def audit(cache, output):
    with np.load(cache / "rf_features.npz", allow_pickle=False) as corpus:
        keys = corpus["keys"]
        groups = {split: set(corpus["keys"][np.isin(corpus["subjects"], people)])
                  for split, people in SPLIT_SUBJECTS.items()}
        assert len(set(keys)) == len(keys) == 2640
        assert sorted(map(len, groups.values())) == [480, 720, 1440]
        assert not any(groups[a] & groups[b] for a, b in
                       (("train", "validation"), ("train", "test"), ("validation", "test")))
    with np.load(cache / "paired_media.npz", allow_pickle=False) as p:
        assert len(p["video_keys"]) == len(set(p["video_keys"])) == 600
        assert set(p["video_keys"]) <= groups["train"]
        assert list(p["label_ids"]) == list(LABELS)
        assert np.isfinite(p["text_embeddings"]).all() and np.isfinite(p["video_embeddings"]).all()
    with np.load(cache / "audio_embedding.npz", allow_pickle=False) as audio:
        assert np.array_equal(keys, audio["keys"]) and audio["embeddings"].shape == (2640, 512)
        assert np.isfinite(audio["embeddings"]).all()

    reports = {name: json.loads((output / (name + ".json")).read_text())
               for name in ("zeroshot", "calibration", "incremental", "distillation")}
    prediction_counts = {name: 0 for name in reports}
    with np.load(output / "zeroshot_predictions.npz", allow_pickle=False) as preds:
        truth = true_labels(preds["keys_test"])
        assert np.array_equal(truth, preds["labels_test"])
        for run in reports["zeroshot"]["records"]:
            assert set(run["seen"]).isdisjoint(run["unseen"])
            assert len(run["seen"]) == 9 and len(run["unseen"]) == 3
            assert run["matched_train_windows"] == 450 and run["validation_windows"] == 360
            unseen = np.isin(truth, run["unseen"])
            key = f"f{run['fold']}_s{run['seed']}_{run['method']}"
            restricted = preds[key + "_unseen"]
            generalized = preds[key + "_general"]
            verify_metric(run["test"]["unseen_only"], truth[unseen], restricted)
            verify_metric(run["test"]["generalized_all"], truth, generalized)
            verify_metric(run["test"]["generalized_seen"], truth[~unseen], generalized[~unseen])
            verify_metric(run["test"]["generalized_unseen"], truth[unseen], generalized[unseen])
            prediction_counts["zeroshot"] += len(restricted) + len(generalized)

    with np.load(output / "calibration_predictions.npz", allow_pickle=False) as preds:
        truth = true_labels(preds["test_keys"])
        for run in reports["calibration"]["records"]:
            mask = np.isin(truth, run["unseen"])
            assert all(set(point).isdisjoint(run["unseen"]) for point in run["surrogate_unseen"])
            key = f"fold{run['fold']}_s{run['seed']}_{run['method']}"
            for step, suffix in (("uncalibrated", "raw"), ("calibrated", "cal")):
                vals = preds[key + "_" + suffix]
                verify_metric(run[step]["generalized_seen"], truth[~mask], vals[~mask])
                verify_metric(run[step]["generalized_unseen"], truth[mask], vals[mask])
                prediction_counts["calibration"] += len(vals)

    with np.load(output / "incremental_predictions.npz", allow_pickle=False) as preds:
        for run in reports["incremental"]["records"]:
            stage, seed, mode = run["stage"], run["seed"], run["mode"]
            truth = true_labels(preds[f"keys_stage{stage}"])
            vals = preds[f"seed{seed}_{mode}_{stage}"]
            assert set(vals) <= set(run["tested_labels"])
            verify_metric(run["results"]["overall"], truth, vals)
            if stage > 1:
                new = np.isin(truth, BATCHES[stage - 1])
                verify_metric(run["results"]["old"], truth[~new], vals[~new])
                verify_metric(run["results"]["new"], truth[new], vals[new])
            prediction_counts["incremental"] += len(vals)

    with np.load(output / "distillation_predictions.npz", allow_pickle=False) as preds:
        truth = true_labels(preds["keys"])
        assert np.array_equal(preds["true_labels"], truth)
        for run in reports["distillation"]["records"]:
            vals = preds[f"{run['method']}_{run['per_class']}_{run['seed']}"]
            verify_metric(run["test"], truth, vals)
            prediction_counts["distillation"] += len(vals)
    with np.load(output / "distilled_feature_samples.npz", allow_pickle=False) as syn:
        for seed in SEEDS:
            for count in (1, 5, 10):
                x = syn[f"features_{count}_{seed}"]
                labels = syn[f"labels_{count}_{seed}"]
                assert x.shape == (count * 12, 136) and np.isfinite(x).all()
                assert all((labels == label).sum() == count for label in LABELS)
    references = {k: v["environment"] for k, v in reports.items()}
    assert len({environment["device"] for environment in references.values()}) == 1
    evidence = dict(corpus_samples=len(keys), splits={split: len(rows) for split, rows in groups.items()},
                    paired_rgb=600, observed_prediction_rows=prediction_counts,
                    environments=references)
    (output / "audit.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n")
    write_summary(output, reports, references["zeroshot"]["device"])
    print(json.dumps(evidence, ensure_ascii=False))


def write_summary(output, reports, device):
    rows = []
    def add(direction, setting, method, metric, measure, unit="%", factor=100):
        rows.append((direction, setting, method, metric, f"{measure['mean']*factor:.4f}",
                     f"{measure['sd']*factor:.4f}", measure["count"], unit, device))
    for method, data in reports["zeroshot"]["aggregate"].items():
        for key in ("unseen_only", "generalized_seen", "generalized_unseen", "hmean"):
            add("zero_shot", "4 folds x 3 seeds", method, key, data[key])
    for method, data in reports["calibration"]["aggregate"].items():
        for comparison, measure in data.items():
            for key, value in measure.items():
                add("zero_shot_calibration", comparison, method, key, value)
    for stage, data in reports["incremental"]["aggregate"].items():
        for method, measure in data.items():
            for key, value in measure.items():
                if key == "elapsed_seconds":
                    add("incremental", stage, method, key, value, "s", 1)
                else:
                    add("incremental", stage, method, key, value,
                        "percentage points" if key == "forgetting" else "%")
    for method, data in reports["distillation"]["aggregate"].items():
        for budget, measure in data.items():
            add("dataset_distillation", budget, method, "accuracy", measure["accuracy"])
            add("dataset_distillation", budget, method, "student_fit_seconds",
                measure["student_fit_seconds"], "s", 1)
    with (output / "experiment_summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        table = csv.writer(file)
        table.writerow(("direction", "setting", "method", "metric", "mean", "sample_sd", "runs", "unit", "device"))
        table.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("cache"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    options = parser.parse_args()
    audit(options.cache, options.output)

