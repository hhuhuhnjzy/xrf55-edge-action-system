
"""Four-fold zero-shot RFID recognition with frozen RGB, text, and audio encoders."""
import copy
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (Corpus, LABEL_INDEX, cli, diagnostics, environment, get_device,
                    normalize_features, statistics, summary, tensor, tick, write_json)
from protocol import FOLDS, LABELS, SEEDS

METHODS = ("rf_text", "audio_text", "fusion_text", "fusion_shuffled", "fusion_paired")
TRAIN_STEPS = 140
BATCH_SIZE = 48
VISION_WEIGHT = 0.75


class Adapter(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs, 192), nn.LayerNorm(192),
                                    nn.GELU(), nn.Dropout(0.18), nn.Linear(192, 512))

    def forward(self, value):
        return F.normalize(self.layers(value), dim=-1)


def media_caches(cache, corpus):
    with np.load(cache / "audio_embedding.npz", allow_pickle=False) as audio:
        if not np.array_equal(audio["keys"], corpus.keys):
            raise ValueError("Audio feature index does not match RFID")
        audio_features = audio["embeddings"]
    with np.load(cache / "paired_media.npz", allow_pickle=False) as media:
        video_keys = media["video_keys"]
        vision = media["video_embeddings"]
        label_ids = media["label_ids"]
        text = media["text_embeddings"]
    if not np.array_equal(label_ids, LABELS) or len(set(video_keys)) != len(video_keys):
        raise ValueError("Invalid CLIP key/label index")
    if text.shape != (len(LABELS), 512) or vision.shape != (len(video_keys), 512):
        raise ValueError("Unexpected media dimensions")
    key_to_row = {key: index for index, key in enumerate(corpus.keys)}
    pairs = np.array([key_to_row[key] for key in video_keys])
    if not set(pairs) <= set(corpus.indices("train")):
        raise ValueError("Training pairs must come from training participants")
    return audio_features, pairs, vision, text


def shuffle_same_class(labels, random):
    order = np.empty(len(labels), dtype=np.int64)
    for label in np.unique(labels):
        subset = np.flatnonzero(labels == label)
        if len(subset) < 2:
            raise ValueError("Cannot derange a single-example class")
        shuffled = random.permutation(subset)
        order[shuffled] = np.roll(shuffled, 1)
    return order


def train_adapter(features, labels, seen_text, phase_vision, val_features, val_labels, seed, device):
    torch.manual_seed(seed)
    network = Adapter(features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.0015, weight_decay=0.025, foreach=False)
    rng = np.random.default_rng(seed)
    batches = tensor(rng.integers(0, len(features), size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int64), device)
    best_accuracy, best_state, best_step = -1.0, None, 0
    start = tick(device)
    for step, index in enumerate(batches, start=1):
        network.train()
        y = labels.index_select(0, index)
        rf = network(features.index_select(0, index))
        logits = 12.0 * rf @ seen_text.T
        semantic_loss = 1.0 - (rf * seen_text.index_select(0, y)).sum(1).mean()
        loss = F.cross_entropy(logits, y) + 0.25 * semantic_loss
        if phase_vision is not None:
            vision_loss = 1.0 - (rf * phase_vision.index_select(0, index)).sum(1).mean()
            loss = loss + VISION_WEIGHT * vision_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == TRAIN_STEPS:
            network.eval()
            with torch.no_grad():
                val_predictions = (network(val_features) @ seen_text.T).argmax(1)
                accuracy = float((val_labels == val_predictions).float().mean().item())
            if accuracy > best_accuracy:
                best_accuracy, best_state, best_step = accuracy, copy.deepcopy(network.state_dict()), step
    elapsed = tick(device) - start
    network.load_state_dict(best_state)
    return network.eval(), dict(steps=TRAIN_STEPS, checkpoint_step=best_step, seconds=elapsed,
                                validation_seen_only=best_accuracy,
                                trainable_parameters=sum(t.numel() for t in network.parameters()))


def evaluate(scores, labels, unseen_ids):
    label_list = np.asarray(LABELS)
    unseen_indices = [LABEL_INDEX[c] for c in unseen_ids]
    not_trained = np.isin(labels, unseen_ids)
    unseen_prediction = label_list[unseen_indices][scores[not_trained][:, unseen_indices].argmax(1)]
    generalized = label_list[scores.argmax(1)]
    unseen_general = statistics(labels[not_trained], generalized[not_trained])
    seen_general = statistics(labels[~not_trained], generalized[~not_trained])
    s, u = seen_general["accuracy"], unseen_general["accuracy"]
    measures = dict(unseen_only=statistics(labels[not_trained], unseen_prediction),
                    generalized_seen=seen_general, generalized_unseen=unseen_general,
                    hmean=2 * s * u / (s + u) if s + u else 0.0,
                    generalized_all=statistics(labels, generalized),
                    per_unseen_class=diagnostics(labels[not_trained], unseen_prediction))
    return measures, unseen_prediction, generalized


def run(options):
    device = get_device(options.device)
    corpus = Corpus.load(options.cache)
    audio, rf_pairs, vision, text = media_caches(options.cache, corpus)
    media = json.loads((options.cache / "media_manifest.json").read_text())
    data_by_method = {"rf_text": corpus.features, "audio_text": audio,
                      "fusion": np.concatenate([corpus.features, audio], axis=1)}
    test = corpus.indices("test")
    test_class = corpus.label_ids[test]
    predictions = {"keys_test": corpus.keys[test], "labels_test": test_class}
    records = []
    print(environment(device), flush=True)

    for fold, unseen in enumerate(FOLDS, start=1):
        seen = tuple(label for label in LABELS if label not in unseen)
        selected_pairs = np.isin(corpus.label_ids[rf_pairs], seen)
        matched = rf_pairs[selected_pairs]
        val = corpus.indices("validation", seen)
        if len(matched) != len(seen) * len(media["clip"]["participants"]) * 10:
            raise ValueError("Unexpected paired sample count in fold")
        if np.isin(corpus.label_ids[matched], unseen).any() or np.isin(corpus.label_ids[val], unseen).any():
            raise ValueError("Unseen class leaked into fitting")
        label_map = {label: i for i, label in enumerate(seen)}
        y = tensor(np.array([label_map[label] for label in corpus.label_ids[matched]]), device)
        y_val = tensor(np.array([label_map[label] for label in corpus.label_ids[val]]), device)
        clips = vision[selected_pairs]
        train_text = tensor(text[[LABEL_INDEX[label] for label in seen]], device)
        test_text = tensor(text, device)
        predictions[f"fold{fold}_unseen_keys"] = corpus.keys[test][np.isin(test_class, unseen)]
        print(f"Fold {fold}: unseen IDs {unseen}, training pairs {len(matched)}.", flush=True)

        for method in METHODS:
            descriptor = data_by_method.get(method, data_by_method["fusion"])
            standardized, _, _ = normalize_features(descriptor, matched)
            standardized = np.clip(standardized, -6.0, 6.0)
            train_features = tensor(standardized[matched], device)
            val_features = tensor(standardized[val], device)
            test_features = tensor(standardized[test], device)
            for seed in SEEDS:
                target = None
                if method == "fusion_paired":
                    target = tensor(clips, device)
                elif method == "fusion_shuffled":
                    scramble = shuffle_same_class(corpus.label_ids[matched], np.random.default_rng(seed))
                    target = tensor(clips[scramble], device)
                network, fit = train_adapter(train_features, y, train_text, target, val_features, y_val, seed, device)
                with torch.inference_mode():
                    scores = (network(test_features) @ test_text.T).cpu().numpy()
                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite test score")
                measures, restricted, generalized = evaluate(scores, test_class, unseen)
                key = f"f{fold}_s{seed}_{method}"
                predictions[key + "_unseen"] = restricted
                predictions[key + "_general"] = generalized
                if seed == SEEDS[0] and method in ("fusion_text", "fusion_paired"):
                    predictions[key + "_scores"] = scores.astype(np.float32)
                records.append(dict(fold=fold, seed=seed, method=method, seen=list(seen), unseen=list(unseen),
                                    matched_train_windows=len(matched), validation_windows=len(val),
                                    fit=fit, test=measures))
                print(f"Fold {fold} seed {seed} {method}: unseen {measures['unseen_only']['accuracy']:.3f}, "
                      f"generalized H {measures['hmean']:.3f}", flush=True)

    aggregate = {}
    for method in METHODS:
        items = [row for row in records if row["method"] == method]
        values = {key: summary([r["test"][key]["accuracy"] for r in items])
                  for key in ("unseen_only", "generalized_seen", "generalized_unseen", "generalized_all")}
        values["hmean"] = summary([r["test"]["hmean"] for r in items])
        values["train_seconds"] = summary([r["fit"]["seconds"] for r in items])
        values["per_fold_unseen"] = {
            str(i): summary([r["test"]["unseen_only"]["accuracy"] for r in items if r["fold"] == i])
            for i in range(1, len(FOLDS) + 1)
        }
        aggregate[method] = values
    write_json(options.output / "zeroshot.json", dict(environment=environment(device), folds=FOLDS, seeds=SEEDS,
               models=media, batch_size=BATCH_SIZE, train_steps=TRAIN_STEPS, records=records, aggregate=aggregate,
               random_unseen_only=1 / len(FOLDS[0]),
               generalized_label_count=len(LABELS)))
    np.savez_compressed(options.output / "zeroshot_predictions.npz", **predictions)


if __name__ == "__main__":
    run(cli(__doc__).parse_args())

