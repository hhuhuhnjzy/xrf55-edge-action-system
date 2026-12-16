
"""Compare class-incremental training, bounded replay, logit distillation and joint refit."""
from collections import defaultdict
import copy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import (Corpus, LABEL_INDEX, cli, diagnostics, environment, get_device,
                    normalize_features, statistics, summary, tensor, tick, write_json)
from protocol import BATCHES, SEEDS

MODES = ("new_only", "replay", "replay_kd", "joint")
BASE_STEPS = 140
UPDATE_STEPS = 100
PER_CLASS = 10
BATCH_SIZE = 64
TEMPERATURE = 2.0


def model(seed, dimension, device):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(dimension, 128), nn.GELU(), nn.Dropout(0.10),
                         nn.Linear(128, len(LABEL_INDEX))).to(device)


def choose_exemplars(features, pool, budget):
    points = features[pool]
    chosen = []
    target = points.mean(axis=0)
    total = np.zeros_like(target)
    for i in range(min(budget, len(pool))):
        distance = ((points - ((i + 1) * target - total)) ** 2).sum(axis=1)
        distance[chosen] = np.inf
        index = int(distance.argmin())
        chosen.append(index)
        total += points[index]
    return pool[chosen]


def draw_indices(pool, rows, count, seed, steps):
    groups = [pool[rows[pool] == label] for label in np.unique(rows[pool])]
    random = np.random.default_rng(seed)
    bucket = random.integers(0, len(groups), size=(steps, count))
    output = np.zeros_like(bucket)
    for i, group in enumerate(groups):
        mask = bucket == i
        output[mask] = random.choice(group, size=int(mask.sum()))
    return output


def indices_for_device(values, device):
    return tensor(np.asarray(values, dtype=np.int64), device)


def select_logits(network, inputs, logit_indices):
    return network(inputs).index_select(1, logit_indices)


def fit(network, x, y, class_remap, allowed, sampling, validation, device,
        replay_slots=0, teacher=None, old_labels=()):
    """Choose the saved checkpoint using the validation participants only."""
    allowed_gpu = indices_for_device([LABEL_INDEX[c] for c in allowed], device)
    validation_gpu = indices_for_device(validation, device)
    batches = indices_for_device(sampling, device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=0.003, weight_decay=0.012, foreach=False)
    old_gpu = indices_for_device([LABEL_INDEX[c] for c in old_labels], device)
    if teacher is not None:
        teacher.eval()
    best_accuracy, best_state, best_step = -1.0, None, 0
    started = tick(device)
    for step, indices in enumerate(batches, start=1):
        network.train()
        inputs = x.index_select(0, indices)
        labels = y.index_select(0, indices)
        logits = select_logits(network, inputs, allowed_gpu)
        targets = class_remap.index_select(0, labels)
        loss = F.cross_entropy(logits, targets)
        if teacher is not None:
            with torch.no_grad():
                target_log = F.log_softmax(select_logits(teacher, inputs[:replay_slots], old_gpu) /
                                           TEMPERATURE, dim=1)
            source_log = F.log_softmax(logits[:replay_slots, :len(old_labels)] / TEMPERATURE, dim=1)
            loss = loss + 0.65 * TEMPERATURE**2 * (target_log.exp() * (target_log - source_log)).sum(1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 20 == 0 or step == len(batches):
            network.eval()
            with torch.no_grad():
                outputs = select_logits(network, x.index_select(0, validation_gpu), allowed_gpu).argmax(1)
                expected = class_remap.index_select(0, y.index_select(0, validation_gpu))
                measured = float((outputs == expected).float().mean().item())
            if measured > best_accuracy:
                best_accuracy, best_state, best_step = measured, copy.deepcopy(network.state_dict()), step
    elapsed = tick(device) - started
    network.load_state_dict(best_state)
    return dict(validation_accuracy=best_accuracy, checkpoint_step=best_step, elapsed_seconds=elapsed)


def score(network, x, corpus, old, current, device):
    allowed = np.array([*old, *current])
    index = corpus.indices("test", allowed)
    network.eval()
    with torch.no_grad():
        logits = select_logits(network, x.index_select(0, indices_for_device(index, device)),
                               indices_for_device([LABEL_INDEX[c] for c in allowed], device))
        prediction = allowed[logits.argmax(1).cpu().numpy()]
    truth = corpus.label_ids[index]
    old_mask = np.isin(truth, old)
    result = dict(overall=statistics(truth, prediction), per_class=diagnostics(truth, prediction),
                  old=statistics(truth[old_mask], prediction[old_mask]) if len(old) else None,
                  new=statistics(truth[~old_mask], prediction[~old_mask]) if len(old) else None)
    return result, index, prediction


def remap(allowed, device):
    values = np.full(len(LABEL_INDEX), -1, dtype=np.int64)
    for i, label in enumerate(allowed):
        values[LABEL_INDEX[label]] = i
    return tensor(values, device)


def run(options):
    device = get_device(options.device)
    corpus = Corpus.load(options.cache)
    base_rows = corpus.indices("train", BATCHES[0])
    standardized, _, _ = normalize_features(corpus.features, base_rows)
    x = tensor(standardized, device)
    y = tensor(corpus.labels, device)
    output = options.output
    output.mkdir(parents=True, exist_ok=True)
    records, predictions = [], {}
    print(environment(device), flush=True)
    for seed in SEEDS:
        base_classes = BATCHES[0]
        network = model(seed, x.shape[1], device)
        base_sampling = draw_indices(base_rows, corpus.labels, BATCH_SIZE, seed, BASE_STEPS)
        base_fit = fit(network, x, y, remap(base_classes, device), base_classes, base_sampling,
                       corpus.indices("validation", base_classes), device)
        base_result, base_test, base_prediction = score(network, x, corpus, (), base_classes, device)
        base_state = copy.deepcopy(network.state_dict())
        records.append(dict(seed=seed, mode="shared_base", stage=1, tested_labels=list(base_classes),
                            training_fit=base_fit, results=base_result))
        predictions[f"seed{seed}_shared_base_1"] = base_prediction
        predictions["keys_stage1"] = corpus.keys[base_test]
        print(f"Seed {seed} base {base_result['overall']['accuracy']:.3f}", flush=True)

        exemplar_bank = {label: choose_exemplars(standardized, corpus.indices("train", [label]), PER_CLASS)
                         for label in base_classes}
        previous = {mode: base_state for mode in MODES}
        histories = {mode: {key: [value["accuracy"]] for key, value in base_result["per_class"].items()}
                     for mode in MODES}
        active = list(base_classes)

        for stage, incoming in enumerate(BATCHES[1:], start=2):
            available = [*active, *incoming]
            new_rows = corpus.indices("train", incoming)
            old_bank = np.concatenate([exemplar_bank[label] for label in active])
            all_rows = corpus.indices("train", available)
            validation = corpus.indices("validation", available)
            for mode in MODES:
                current_seed = seed + stage * 1000
                network = model(current_seed if mode != "joint" else seed, x.shape[1], device)
                if mode != "joint":
                    network.load_state_dict(previous[mode])
                replay_slots = BATCH_SIZE // 2 if mode in ("replay", "replay_kd") else 0
                if mode == "joint":
                    batches = draw_indices(all_rows, corpus.labels, BATCH_SIZE, current_seed, UPDATE_STEPS)
                else:
                    batches = draw_indices(new_rows, corpus.labels, BATCH_SIZE - replay_slots,
                                           current_seed, UPDATE_STEPS)
                if replay_slots:
                    historical = draw_indices(old_bank, corpus.labels, replay_slots, current_seed + 1, UPDATE_STEPS)
                    batches = np.concatenate([historical, batches], axis=1)
                teacher = copy.deepcopy(network) if mode == "replay_kd" else None
                training_fit = fit(network, x, y, remap(available, device), available, batches, validation, device,
                                   replay_slots, teacher, active)
                result, test, prediction = score(network, x, corpus, active, incoming, device)
                forget = np.mean([max(histories[mode][str(label)]) - result["per_class"][str(label)]["accuracy"]
                                  for label in active])
                for key, value in result["per_class"].items():
                    histories[mode].setdefault(key, []).append(value["accuracy"])
                records.append(dict(seed=seed, mode=mode, stage=stage, tested_labels=available[:],
                                    old_replay_windows=len(old_bank) if replay_slots else 0,
                                    available_training_windows=len(all_rows) if mode == "joint"
                                    else len(new_rows) + (len(old_bank) if replay_slots else 0),
                                    training_fit=training_fit, results=result, forgetting=float(forget)))
                previous[mode] = copy.deepcopy(network.state_dict())
                predictions[f"seed{seed}_{mode}_{stage}"] = prediction
                predictions[f"keys_stage{stage}"] = corpus.keys[test]
                print(f"Seed {seed} stage {stage} {mode}: all {result['overall']['accuracy']:.3f}, "
                      f"old {result['old']['accuracy']:.3f}, new {result['new']['accuracy']:.3f}", flush=True)
            for label in incoming:
                exemplar_bank[label] = choose_exemplars(standardized, corpus.indices("train", [label]), PER_CLASS)
            active = available

    aggregates = {}
    for stage in (1, 2, 3):
        aggregates[str(stage)] = {}
        for mode in ("shared_base",) if stage == 1 else MODES:
            values = [r for r in records if r["stage"] == stage and r["mode"] == mode]
            grouped = {key: summary([entry["results"][key]["accuracy"] for entry in values])
                       for key in (("overall",) if stage == 1 else ("overall", "old", "new"))}
            if stage > 1:
                grouped["forgetting"] = summary([entry["forgetting"] for entry in values])
            grouped["elapsed_seconds"] = summary([entry["training_fit"]["elapsed_seconds"] for entry in values])
            aggregates[str(stage)][mode] = grouped

    write_json(output / "incremental.json", dict(environment=environment(device), seeds=SEEDS, stages=BATCHES,
               base_steps=BASE_STEPS, update_steps=UPDATE_STEPS, per_class_budget=PER_CLASS,
               batch_size=BATCH_SIZE, records=records, aggregate=aggregates))
    np.savez_compressed(output / "incremental_predictions.npz", **predictions)


if __name__ == "__main__":
    run(cli(__doc__).parse_args())

