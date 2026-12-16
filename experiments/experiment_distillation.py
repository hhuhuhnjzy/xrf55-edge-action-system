
"""Distill RFID feature samples by matching real-data SGD training trajectories."""
import numpy as np
import torch
from torch.nn import functional as F

from common import Corpus, cli, diagnostics, environment, get_device, normalize_features
from common import statistics, summary, tensor, tick, write_json
from experiment_incremental import choose_exemplars
from protocol import LABELS, SEEDS

BUDGETS = (1, 5, 10)
TRAIN_STEPS = 90
EXPERT_COUNT = 6
EXPERT_STEPS = 58
EXPERT_BATCH_PER_CLASS = 8
EXPERT_HORIZON = 8
SYNTHETIC_HORIZON = 4
CHECKPOINT_ROUNDS = (100, 200, 300, 450)
EXPERT_LR = 0.12
SYNTHETIC_LR = 0.24
STUDENT_LR = 0.14
REG = 0.003


def add_bias(features):
    return torch.cat([features, torch.ones((len(features), 1), device=features.device)], dim=1)


def initial_weights(width, seed, device):
    return tensor(np.random.default_rng(seed).normal(0.0, 0.025, (width, len(LABELS))).astype("f"), device)


def update(weights, x, y, rate):
    prob = F.softmax(x @ weights, dim=-1)
    direction = x.T @ (prob - y) / x.shape[0]
    return weights - rate * (direction + REG * weights)


def expert_trajectories(x, y, train_groups, device):
    experts = []
    for seed in range(401, 401 + EXPERT_COUNT):
        rng = np.random.default_rng(seed)
        w = initial_weights(x.shape[1], seed, device)
        sequence = [w]
        for _ in range(EXPERT_STEPS):
            rows = np.concatenate([rng.choice(group, EXPERT_BATCH_PER_CLASS, replace=False) for group in train_groups])
            idx = tensor(rows, device)
            w = update(w, x.index_select(0, idx), y.index_select(0, idx), EXPERT_LR)
            sequence.append(w)
        experts.append(torch.stack(sequence))
    return torch.stack(experts)


def fit_student(features, targets, seed, device):
    weights = initial_weights(features.shape[1], seed, device)
    for _ in range(TRAIN_STEPS):
        weights = update(weights, features, targets, STUDENT_LR)
    return weights


def values(features, weights, ids, corpus, device):
    prediction = np.asarray(LABELS)[(features.index_select(0, tensor(ids, device)) @ weights).argmax(dim=1).cpu().numpy()]
    labels = corpus.label_ids[ids]
    return statistics(labels, prediction), prediction


def optimized_samples(x, y, init_rows, experts, corpus, val, rng, seed, device):
    rows = tensor(init_rows, device)
    initial = x.index_select(0, rows)[:, :-1].detach()
    labels = y.index_select(0, rows)
    learned = torch.nn.Parameter(initial.clone())
    optimizer = torch.optim.Adam([learned], lr=0.045, foreach=False)
    best = None
    validation_history = []
    start_time = tick(device)
    for step in range(1, CHECKPOINT_ROUNDS[-1] + 1):
        # All expert endpoints were trained exclusively on the real training people.
        expert = int(rng.integers(0, len(experts)))
        start = int(rng.integers(0, 1 + EXPERT_STEPS - EXPERT_HORIZON))
        begin = experts[expert, start]
        goal = experts[expert, start + EXPERT_HORIZON]
        synthetic = add_bias(learned)
        end = begin
        for _ in range(SYNTHETIC_HORIZON):
            end = update(end, synthetic, labels, SYNTHETIC_LR)
        loss = (end - goal).square().sum() / (begin - goal).square().sum().clamp_min(1e-8)
        loss = loss + 0.0015 * (initial - learned).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            learned.clamp_(-6.0, 6.0)
            if step in CHECKPOINT_ROUNDS:
                validation_values = []
                for validation_seed in (seed + 501, seed + 502):
                    weights = fit_student(add_bias(learned), labels, validation_seed, device)
                    measurement, _ = values(x, weights, val, corpus, device)
                    validation_values.append(measurement["accuracy"])
                accuracy = float(np.mean(validation_values))
                validation_history.append(dict(round=step, accuracy=accuracy, matching_loss=float(loss.item())))
                if best is None or accuracy > best[0]:
                    best = accuracy, step, learned.detach().clone()
    elapsed = tick(device) - start_time
    return add_bias(best[2]), labels, dict(selected_round=best[1], validation=validation_history, seconds=elapsed)


def run(args):
    device = get_device(args.device)
    corpus = Corpus.load(args.cache)
    train = corpus.indices("train")
    val = corpus.indices("validation")
    test = corpus.indices("test")
    x_scaled, _, _ = normalize_features(corpus.features, train)
    x_scaled = np.clip(x_scaled, -6.0, 6.0)
    x = add_bias(tensor(x_scaled, device))
    y = tensor(np.eye(len(LABELS), dtype=np.float32)[corpus.labels], device)
    train_groups = [corpus.indices("train", [label]) for label in LABELS]
    args.output.mkdir(parents=True, exist_ok=True)
    print(environment(device), flush=True)
    start = tick(device)
    experts = expert_trajectories(x, y, train_groups, device)
    expert_seconds = tick(device) - start
    print(f"{len(experts)} expert trajectories collected in {expert_seconds:.2f}s.", flush=True)
    records = []
    predictions = dict(keys=corpus.keys[test], true_labels=corpus.label_ids[test])
    learned_samples = {}

    def evaluate(mode, budget, support_x, support_y, seed, meta=None):
        # Warm the exact training shape before timing, then restart from the same deterministic seed.
        with torch.no_grad():
            fit_student(support_x, support_y, seed + 101, device)
            start = tick(device)
            weights = fit_student(support_x, support_y, seed + 101, device)
            elapsed = tick(device) - start
            outcome, prediction = values(x, weights, test, corpus, device)
        predictions[f"{mode}_{budget}_{seed}"] = prediction
        records.append(dict(method=mode, per_class=budget, sample_count=len(support_x), seed=seed,
                            test=outcome, per_test_class=diagnostics(corpus.label_ids[test], prediction),
                            fit_seconds=elapsed, trajectory_match=meta,
                            feature_bytes=int(len(support_x) * corpus.features.shape[1] * 4)))
        print(f"Seed {seed} {mode} {budget} per class: {outcome['accuracy']:.3f} [{elapsed:.3f}s]", flush=True)

    for seed in SEEDS:
        train_gpu = tensor(train, device)
        evaluate("full", len(train_groups[0]), x.index_select(0, train_gpu), y.index_select(0, train_gpu), seed)
        for budget in BUDGETS:
            rng = np.random.default_rng(seed * 100 + budget)
            random_rows = np.concatenate([rng.choice(group, budget, replace=False) for group in train_groups])
            herded = np.concatenate([choose_exemplars(x_scaled, group, budget) for group in train_groups])
            for method, rows in (("random", random_rows), ("herding", herded)):
                target = tensor(rows, device)
                evaluate(method, budget, x.index_select(0, target), y.index_select(0, target), seed)
            distill_x, distill_y, meta = optimized_samples(
                x, y, random_rows, experts, corpus, val, rng, seed, device)
            learned_samples[f"features_{budget}_{seed}"] = distill_x[:, :-1].cpu().numpy()
            learned_samples[f"labels_{budget}_{seed}"] = corpus.label_ids[random_rows]
            evaluate("trajectory", budget, distill_x, distill_y, seed, meta)

    metrics = {}
    for method in ("full", "random", "herding", "trajectory"):
        metrics[method] = {}
        for budget in (len(train_groups[0]),) if method == "full" else BUDGETS:
            group = [r for r in records if r["method"] == method and r["per_class"] == budget]
            report = dict(accuracy=summary([r["test"]["accuracy"] for r in group]),
                          student_fit_seconds=summary([r["fit_seconds"] for r in group]),
                          training_windows=group[0]["sample_count"], feature_bytes=group[0]["feature_bytes"])
            if method == "trajectory":
                report["distillation_seconds"] = summary([r["trajectory_match"]["seconds"] for r in group])
            metrics[method][str(budget)] = report
    write_json(args.output / "distillation.json", dict(environment=environment(device), seeds=SEEDS, budgets=BUDGETS,
               feature_width=corpus.features.shape[1], student_steps=TRAIN_STEPS, expert_count=EXPERT_COUNT,
               expert_steps=EXPERT_STEPS, expert_seconds=expert_seconds, expert_horizon=EXPERT_HORIZON,
               synthetic_horizon=SYNTHETIC_HORIZON, selection_rounds=CHECKPOINT_ROUNDS,
               records=records, aggregate=metrics))
    np.savez_compressed(args.output / "distillation_predictions.npz", **predictions)
    np.savez_compressed(args.output / "distilled_feature_samples.npz", **learned_samples)


if __name__ == "__main__":
    run(cli(__doc__).parse_args())

