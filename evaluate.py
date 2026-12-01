from contextlib import contextmanager
from pathlib import Path
from pickle import UnpicklingError

import numpy as np
import torch

from MLdateset import ArgumentParser, add_data_arguments, make_loaders, probability_weight
from MLdateset import resolve_device, run_cli


def ranking_loss(scores, positive):
    total = 0.0
    for row, observed in zip(scores, positive):
        positive_scores = row[observed]
        negative_scores = np.sort(row[~observed])
        if positive_scores.size and negative_scores.size:
            lower = np.searchsorted(negative_scores, positive_scores, side="left")
            total += (1 - lower / negative_scores.size).mean()
    return total / len(scores)


def multilabel_auc(ranked_positive):
    positives = ranked_positive.sum()
    negatives = ranked_positive.size - positives
    if not positives or not negatives:
        return float("nan")

    true_positives = ranked_positive.sum(axis=0).cumsum()
    false_positives = (~ranked_positive).sum(axis=0).cumsum()
    tpr = true_positives / positives
    fpr = false_positives / negatives
    span = fpr[-1] - fpr[0]
    if span == 0:
        return float("nan")
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) * 0.5) / span)


def compute_metrics(scores, labels):
    positive = labels > 0.5
    predicted = scores > 0.5
    order = np.argsort(scores, axis=1)[:, ::-1]
    ranked_positive = np.take_along_axis(positive, order, axis=1)
    ranks = np.arange(1, scores.shape[1] + 1)
    max_positive_rank = (ranked_positive * ranks).max(axis=1)
    coverage = (max_positive_rank.mean() - 1) / scores.shape[1]
    correct_at_rank = ranked_positive.cumsum(axis=1)
    total_positive = correct_at_rank[:, -1]
    precision = (ranked_positive * correct_at_rank / ranks).sum(axis=1)
    sample_ap = precision / np.maximum(total_positive, 1)
    top_label = positive[np.arange(len(scores)), scores.argmax(axis=1)]
    return {
        "1-Hamming": float((predicted == positive).mean()),
        "1-OneError": float(top_label.mean()),
        "1-Coverage": float(1 - coverage),
        "1-RL": float(1 - ranking_loss(scores, positive)),
        "AP": float(sample_ap.mean()),
        "AUC": multilabel_auc(ranked_positive),
    }


@contextmanager
def evaluation_rng(device, seed):
    if seed is None:
        yield
        return
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        yield


@torch.inference_mode()
def evaluate(model, loader, device, seed=None, samples=1, neighbor_weight=0.0,
             recovered_weight=1.0):
    model.eval()
    scores = []
    targets = []
    with evaluation_rng(device, seed):
        for views, labels, mask, _ in loader:
            views = [view.to(device) for view in views]
            view_mask = mask.to(device) if recovered_weight != 1.0 else None
            prediction = model.predict(views, view_mask, recovered_weight)
            for _ in range(1, samples):
                prediction.add_(model.predict(views, view_mask, recovered_weight))
            scores.append((prediction / samples).cpu().numpy())
            targets.append(labels.numpy())
    probabilities = np.concatenate(scores)
    if neighbor_weight:
        evidence = loader.dataset.neighbor_evidence.numpy()
        probabilities = np.exp((1 - neighbor_weight) * np.log(np.maximum(probabilities, 1e-7))
                               + neighbor_weight * np.log(np.maximum(evidence, 1e-7)))
    return compute_metrics(probabilities, np.concatenate(targets))


def format_metrics(results):
    return " ".join(f"{name}={value:.6f}" for name, value in results.items())


def main():
    from model import ADRL

    parser = ArgumentParser()
    add_data_arguments(parser)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--neighbor-weight", type=probability_weight)
    parser.add_argument("--recovered-weight", type=probability_weight)
    parser.set_defaults(batch_size=None)
    args = parser.parse_args()
    device = resolve_device(args.device)
    try:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    except (EOFError, IndexError, UnpicklingError) as error:
        raise ValueError(f"invalid checkpoint: {args.checkpoint}") from error
    if args.batch_size is None:
        args.batch_size = checkpoint["batch_size"]
    args.neighbors = checkpoint["neighbors"]
    args.temperature = checkpoint["temperature"]
    args.threshold = checkpoint["threshold"]
    if args.neighbor_weight is None:
        args.neighbor_weight = checkpoint.get("neighbor_weight", 0.0)
    if args.recovered_weight is None:
        args.recovered_weight = checkpoint.get("recovered_weight", 1.0)
    loaders = make_loaders(args, train=False, recovery_device=device)
    dataset = loaders.test.dataset
    model = ADRL(dataset.d_list, dataset.classes_num, checkpoint["z_dim"],
                 graph_heads=checkpoint["graph_heads"],
                 classifier_scale=checkpoint["classifier_scale"]).to(device)
    model.load_state_dict(checkpoint["model"])
    results = evaluate(model, loaders.test, device, seed=args.seed,
                       samples=checkpoint["eval_samples"], neighbor_weight=args.neighbor_weight,
                       recovered_weight=args.recovered_weight)
    print(format_metrics(results))


if __name__ == "__main__":
    run_cli(main)
