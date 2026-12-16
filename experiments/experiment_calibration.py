
"""Calibrate generalized zero-shot scores on pseudo-unseen validation classes."""
import numpy as np
import torch

from common import Corpus, LABEL_INDEX, cli, environment, get_device, normalize_features, summary, tensor, write_json
from experiment_zeroshot import evaluate, media_caches, train_adapter
from protocol import FOLDS, LABELS, SEEDS

MODES = ("fusion_text", "fusion_paired")
GAMMA = np.arange(56) / 100


def fit_predict(corpus, device, features, pairs, rgb, texts, allowed, eval_rows, seed, paired):
    keep = np.isin(corpus.label_ids[pairs], allowed)
    training = pairs[keep]
    val_rows = corpus.indices("validation", allowed)
    remap = {label: i for i, label in enumerate(allowed)}
    train_labels = tensor(np.array([remap[label] for label in corpus.label_ids[training]]), device)
    val_labels = tensor(np.array([remap[label] for label in corpus.label_ids[val_rows]]), device)
    standardized, _, _ = normalize_features(features, training)
    standardized = np.clip(standardized, -6, 6)
    cls, _ = train_adapter(tensor(standardized[training], device), train_labels,
                           tensor(texts[[LABEL_INDEX[label] for label in allowed]], device),
                           tensor(rgb[keep], device) if paired else None,
                           tensor(standardized[val_rows], device), val_labels, seed, device)
    with torch.inference_mode():
        return (cls(tensor(standardized[eval_rows], device)) @ tensor(texts, device).T).cpu().numpy()


def harmonic(seen, unseen):
    return 2.0 * seen * unseen / (seen + unseen) if seen + unseen > 0 else 0.0


def validation_h(scores, actual, candidates, unseen, bias):
    local = [LABEL_INDEX[label] for label in candidates]
    adjusted = scores[:, local].copy()
    adjusted[:, ~np.isin(candidates, unseen)] -= bias
    best = np.asarray(candidates)[adjusted.argmax(1)]
    mask = np.isin(actual, unseen)
    return harmonic(float((best[~mask] == actual[~mask]).mean()),
                    float((best[mask] == actual[mask]).mean()))


def run(options):
    device = get_device(options.device)
    corpus = Corpus.load(options.cache)
    audio, pairs, rgb, texts = media_caches(options.cache, corpus)
    features = np.concatenate([corpus.features, audio], axis=1)
    test = corpus.indices("test")
    truth = corpus.label_ids[test]
    metrics = []
    predictions = dict(test_keys=corpus.keys[test], true_labels=truth)
    print(environment(device), flush=True)
    for fold, unseen in enumerate(FOLDS, start=1):
        seen = tuple(label for label in LABELS if label not in unseen)
        surrogate_folds = [(seen[0], seen[4]), (seen[2], seen[7])]
        validation = corpus.indices("validation", seen)
        for method in MODES:
            is_paired = method == "fusion_paired"
            signals = []
            for surrogate in surrogate_folds:
                simulated_seen = tuple(l for l in seen if l not in surrogate)
                for seed in SEEDS:
                    val_scores = fit_predict(corpus, device, features, pairs, rgb, texts, simulated_seen,
                                             validation, seed, is_paired)
                    # All rows and their labels here are from the validation participants.
                    signals.append([validation_h(val_scores, corpus.label_ids[validation], seen, surrogate, gamma)
                                    for gamma in GAMMA])
            validation_curve = np.mean(signals, axis=0)
            selected = int(validation_curve.argmax())
            gamma = float(GAMMA[selected])
            print(f"Fold {fold} {method}: gamma {gamma:.2f} from pseudo-unseen validation.", flush=True)

            for seed in SEEDS:
                scores = fit_predict(corpus, device, features, pairs, rgb, texts, seen, test, seed, is_paired)
                raw_metrics, _, raw = evaluate(scores, truth, unseen)
                calibrated = scores.copy()
                calibrated[:, [LABEL_INDEX[label] for label in seen]] -= gamma
                calibrated_metrics, _, selected_labels = evaluate(calibrated, truth, unseen)
                key = f"fold{fold}_s{seed}_{method}"
                predictions[key + "_raw"] = raw
                predictions[key + "_cal"] = selected_labels
                if seed == SEEDS[0]:
                    predictions[key + "_scores"] = calibrated.astype("f4")
                metrics.append(dict(method=method, fold=fold, seed=seed, unseen=list(unseen), gamma=gamma,
                                    calibration_validation_H=float(validation_curve[selected]),
                                    calibration_validation_H_uncalibrated=float(validation_curve[0]),
                                    surrogate_unseen=surrogate_folds,
                                    uncalibrated=raw_metrics, calibrated=calibrated_metrics))
                print(f"Seed {seed}: generalized H {raw_metrics['hmean']:.3f} -> "
                      f"{calibrated_metrics['hmean']:.3f}", flush=True)
    aggregate = {}
    for method in MODES:
        rows = [row for row in metrics if row["method"] == method]
        aggregate[method] = {}
        for case in ("uncalibrated", "calibrated"):
            aggregate[method][case] = dict(
                hmean=summary([row[case]["hmean"] for row in rows]),
                seen=summary([row[case]["generalized_seen"]["accuracy"] for row in rows]),
                unseen=summary([row[case]["generalized_unseen"]["accuracy"] for row in rows]))
    write_json(options.output / "calibration.json", dict(environment=environment(device), candidate_gamma=GAMMA.tolist(),
               procedure="H maximized across two pseudo-unseen folds and three seeds on validation subjects",
               records=metrics, aggregate=aggregate))
    np.savez_compressed(options.output / "calibration_predictions.npz", **predictions)


if __name__ == "__main__":
    run(cli(__doc__).parse_args())

