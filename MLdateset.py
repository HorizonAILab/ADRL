import argparse
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from typing import NamedTuple

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"Error: {' '.join(message.split())}\n")


def run_cli(main):
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError, IndexError, TypeError,
            ArithmeticError, ImportError, EOFError, MatReadError) as error:
        message = " ".join(str(error).split()) or type(error).__name__
        raise SystemExit(f"Error: {message}") from None


def missing_rate(value):
    try:
        rate = Decimal(value)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("missing rate must be between 0 and 1") from None
    if not rate.is_finite() or not 0 <= rate <= 1:
        raise argparse.ArgumentTypeError("missing rate must be between 0 and 1")
    return rate


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return number


def probability_weight(value):
    weight = float(value)
    if not 0 <= weight <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return weight


def add_data_arguments(parser):
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--label-missing-rate", required=True, type=missing_rate)
    parser.add_argument("--feature-missing-rate", required=True, type=missing_rate)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--device", default="auto", metavar="cpu|auto|cuda:N")
    parser.add_argument("--root-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--batch-size", type=positive_int, default=128)
    parser.add_argument("--workers", type=nonnegative_int, default=0)


def resolve_device(value):
    if value == "cpu":
        return torch.device("cpu")
    if value == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if not re.fullmatch(r"cuda:[0-9]+", value):
        raise ValueError("--device must be cpu, auto, or cuda:N")
    device_index = int(value.split(":")[1])
    if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
        raise RuntimeError(f"CUDA device {value} is unavailable")
    return torch.device("cuda", device_index)


def find_files(args):
    dataset = args.dataset
    if Path(dataset).name != dataset or dataset in ("", ".", ".."):
        raise ValueError("--dataset must be a dataset name")
    data_path = args.root_dir / "data" / f"{dataset}.mat"
    if not data_path.is_file():
        raise FileNotFoundError(f"dataset file not found: {data_path}")
    index_dir = args.root_dir / "Index" / dataset
    pattern = re.compile(
        rf"{re.escape(dataset)}_label_missing_rate_([^_]+)"
        r"_feature_missing_rate_([^_]+)_seed_(-?[0-9]+)\.mat"
    )
    targets = (args.label_missing_rate, args.feature_missing_rate, args.seed)
    matches = []
    for path in index_dir.glob("*.mat"):
        match = pattern.fullmatch(path.name)
        if match is None or not path.is_file():
            continue
        label_rate, feature_rate, seed = match.groups()
        try:
            selection = (Decimal(label_rate), Decimal(feature_rate), int(seed))
        except InvalidOperation:
            continue
        if selection == targets:
            matches.append(path)
    if len(matches) != 1:
        label_rate, feature_rate, seed = targets
        selection = f"{dataset} (label rate {label_rate}, feature rate {feature_rate}, seed {seed})"
        if not matches:
            raise FileNotFoundError(f"Index not found for {selection} in {index_dir}")
        raise ValueError(f"multiple Index files found for {selection} in {index_dir}")
    return data_path, matches[0]


class IncDataset(Dataset):
    def __init__(self, views, labels, view_mask, label_mask):
        self.views = views
        self.cur_labels = torch.from_numpy(labels)
        self.view_mask = torch.from_numpy(view_mask.astype(np.int32))
        self.label_mask = torch.from_numpy(label_mask.astype(np.int32))
        self.d_list = [view.shape[1] for view in self.views]
        self.classes_num = self.cur_labels.shape[1]
        self.neighbor_evidence = None

    def __len__(self):
        return len(self.cur_labels)

    def __getitem__(self, index):
        views = [view[index] for view in self.views]
        return views, self.cur_labels[index], self.view_mask[index], self.label_mask[index]


class Loaders(NamedTuple):
    train: DataLoader | None
    val: DataLoader | None
    test: DataLoader
    index_path: Path


def standardize_views(features, train_rows, train_mask):
    views = []
    for column, view in enumerate(features.flat):
        array = np.array(view, dtype=np.float32, copy=True)
        available = train_rows[train_mask[:, column]]
        if available.size:
            observed = array[available]
            mean = observed.mean(axis=0, dtype=np.float64)
            scale = observed.std(axis=0, dtype=np.float64)
            scale = np.where(scale > 0, scale, 1.0)
            for start in range(0, len(array), 512):
                rows = slice(start, start + 512)
                array[rows] = (array[rows] - mean) / scale
        else:
            array.fill(0)
        views.append(torch.from_numpy(array))
    return views


@torch.inference_mode()
def recover_views(views, view_mask, references, reference_mask, args, device):
    result = [view.clone() for view in views]
    query_rows = (~view_mask.all(dim=1)).nonzero(as_tuple=True)[0]
    if not query_rows.numel():
        return result

    threshold = args.threshold * math.exp(-1 / args.temperature)
    result_sizes = [view.shape[1] for view in views]
    reference_mask = reference_mask.to(device)
    references = [view.to(device) for view in references]
    reference_units = [F.normalize(view, dim=1) for view in references]
    donors = [reference_mask[:, column].nonzero(as_tuple=True)[0]
              for column in range(len(views))]
    donor_means = [view[rows].mean(dim=0) if rows.numel() else view.new_zeros(size)
                   for view, rows, size in zip(references, donors, result_sizes)]

    for rows in query_rows.split(256):
        available = view_mask[rows].to(device)
        pair_shape = (len(rows), len(reference_mask))
        score_sum = torch.zeros(pair_shape, device=device)
        common = torch.zeros(pair_shape, device=device)
        for column, (view, ref) in enumerate(zip(views, reference_units)):
            shared = available[:, column, None] & reference_mask[None, :, column]
            cosine = F.normalize(view[rows].to(device), dim=1) @ ref.T
            scores = ((cosine.clamp(-1, 1) - 1) / args.temperature).exp()
            score_sum += scores.masked_fill(~shared | (scores <= threshold), 0)
            common += shared
        affinity = score_sum / common.clamp_min_(1)
        scale = affinity.sum(dim=1, keepdim=True)
        for column, reference in enumerate(references):
            unknown = (~available[:, column]).nonzero(as_tuple=True)[0]
            candidate_rows = donors[column]
            if not unknown.numel():
                continue
            positions = rows[unknown.cpu()]
            if not candidate_rows.numel():
                result[column][positions] = donor_means[column].cpu()
                continue
            weight, nearest = affinity[unknown][:, candidate_rows].topk(
                min(args.neighbors, len(candidate_rows)), dim=1)
            values = reference[candidate_rows[nearest]]
            total = scale[unknown]
            restored = (values * weight.unsqueeze(-1)).sum(dim=1) / total.clamp_min(1e-30)
            restored = torch.where(weight.sum(dim=1, keepdim=True) > 0,
                                   restored, donor_means[column])
            result[column][positions] = restored.cpu()
    return result


@torch.inference_mode()
def neighbor_evidence(features, train_rows, query_rows, training_labels, label_mask,
                      train_view_mask, query_view_mask, device, neighbors=35,
                      temperature=0.04, smoothing=0.4):
    labels = torch.as_tensor(training_labels, device=device, dtype=torch.float32)
    annotation_mask = torch.as_tensor(label_mask, device=device, dtype=torch.float32)
    labels = labels * annotation_mask
    prior = (labels.sum(dim=0) + 0.5) / (annotation_mask.sum(dim=0) + 1)
    evidence = prior.new_zeros((len(query_rows), len(prior)))
    available_views = prior.new_zeros((len(query_rows), 1))
    for column, feature in enumerate(features.flat):
        train_available = np.flatnonzero(train_view_mask[:, column])
        query_available = np.flatnonzero(query_view_mask[:, column])
        if not train_available.size or not query_available.size:
            continue
        donor_labels = labels[train_available]
        donor_mask = annotation_mask[train_available]
        reference = rooted_features(feature[train_rows[train_available]], device)
        for start in range(0, len(query_available), 128):
            rows = query_available[start:start + 128]
            target = rooted_features(feature[query_rows[rows]], device)
            similarities = target @ reference.T
            top, indices = similarities.topk(min(neighbors, len(reference)), dim=1)
            weights = ((top - top[:, :1]) / temperature).exp().unsqueeze(1)
            positives = torch.bmm(weights, donor_labels[indices]).squeeze(1)
            observed = torch.bmm(weights, donor_mask[indices]).squeeze(1)
            evidence[rows] += (positives + smoothing * prior) / (observed + smoothing)
            available_views[rows] += 1
    return torch.where(available_views > 0, evidence / available_views.clamp_min(1), prior).cpu()


def rooted_features(feature, device):
    return F.normalize(signed_root_features(feature, device), dim=1)


def signed_root_features(feature, device):
    values = torch.as_tensor(feature.astype(np.float32, copy=False), device=device)
    return values.sign() * values.abs().sqrt()


@torch.inference_mode()
def centered_neighbor_evidence(features, train_rows, query_rows, training_labels, label_mask,
                               train_view_mask, query_view_mask, device,
                               neighbors=80, temperature=1.0, smoothing=0.4):
    labels = torch.as_tensor(training_labels, device=device, dtype=torch.float32)
    annotation_mask = torch.as_tensor(label_mask, device=device, dtype=torch.float32)
    labels = labels * annotation_mask
    prior = (labels.sum(dim=0) + 0.5) / (annotation_mask.sum(dim=0) + 1)
    evidence = []
    references = []
    for column, feature in enumerate(features.flat):
        donor_rows = np.flatnonzero(train_view_mask[:, column])
        donors = torch.as_tensor(donor_rows, device=device)
        reference = signed_root_features(feature[train_rows[donor_rows]], device)
        mean = reference.sum(0) / max(1, len(donor_rows))
        references.append((donors, F.normalize(reference - mean, dim=1), mean))
    for start in range(0, len(query_rows), 128):
        rows = query_rows[start:start + 128]
        present = query_view_mask[start:start + 128]
        scores = prior.new_zeros((len(rows), len(train_rows)))
        counts = torch.zeros_like(scores)
        for column, (feature, (donors, reference, mean)) in enumerate(zip(features.flat, references)):
            positions = np.flatnonzero(present[:, column])
            if not positions.size or not donors.numel():
                continue
            query = F.normalize(signed_root_features(feature[rows[positions]], device) - mean, dim=1)
            cosine = query @ reference.T
            mean_cosine = cosine.mean(dim=1, keepdim=True)
            scale = (cosine.square().mean(dim=1, keepdim=True) - mean_cosine.square()).clamp_min(1e-6).sqrt()
            similarity = (cosine - mean_cosine) / scale
            idx = torch.as_tensor(positions, device=device)[:, None]
            scores[idx, donors] += similarity
            counts[idx, donors] += 1
        scores = scores / counts.clamp_min(1).sqrt()
        scores.masked_fill_(counts == 0, -torch.inf)
        top, rank = scores.topk(min(neighbors, len(train_rows)), dim=1)
        valid = top.isfinite()
        top = top.masked_fill(~valid, -1e9)
        weight = ((((top - top[:, :1]) / temperature).exp()) * valid).unsqueeze(1)
        positives = torch.bmm(weight, labels[rank]).squeeze(1)
        observed = torch.bmm(weight, annotation_mask[rank]).squeeze(1)
        evidence.append((positives + smoothing * prior) / (observed + smoothing))
    return torch.cat(evidence, dim=0).cpu()


def make_loaders(args, train=True, recovery_device=None):
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        raise ValueError("--temperature must be positive and finite")
    if not math.isfinite(args.threshold) or args.threshold < 0:
        raise ValueError("--threshold must be nonnegative and finite")
    data_path, index_path = find_files(args)
    data = loadmat(data_path, variable_names=["X", "label"])
    features = data.get("X")
    if features is None:
        features = loadmat(data_path, variable_names=["features"])["features"]
    index = loadmat(index_path)
    train_rows = index["train_indices"].reshape(-1)
    train_mask = index["mask_train"].astype(bool)
    labels = data["label"].astype(np.float32)
    views = standardize_views(features, train_rows, train_mask)
    raw_features = features if getattr(args, "neighbor_weight", 0.0) else None
    del data, features
    references = [view[train_rows] for view in views]
    reference_mask = torch.from_numpy(train_mask)
    device = recovery_device or torch.device("cpu")

    def make_loader(split):
        rows = index[f"{split}_indices"].reshape(-1)
        split_labels = labels[rows]
        view_mask = index[f"mask_{split}"]
        label_mask = index["label_M"] if split == "train" else np.ones_like(split_labels)
        completed = recover_views(
            [view[rows] for view in views], torch.from_numpy(view_mask.astype(bool)),
            references, reference_mask, args, device,
        )
        dataset = IncDataset(completed, (split_labels * label_mask).astype(np.float32, copy=False),
                             view_mask, label_mask)
        if split == "test" and raw_features is not None:
            evidence_args = (
                raw_features, train_rows, rows, labels[train_rows], index["label_M"],
                train_mask, view_mask.astype(bool), device,
            )
            local = neighbor_evidence(*evidence_args)
            joint = centered_neighbor_evidence(*evidence_args)
            dataset.neighbor_evidence = .6 * local + .4 * joint
        return DataLoader(dataset, batch_size=args.batch_size, shuffle=split == "train",
                          num_workers=args.workers)

    train_loader = make_loader("train") if train else None
    val_loader = make_loader("val") if train else None
    return Loaders(train_loader, val_loader, make_loader("test"), index_path)
