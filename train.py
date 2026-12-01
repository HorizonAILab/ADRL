import math
from pathlib import Path

import torch

from evaluate import evaluate, format_metrics
from MLdateset import ArgumentParser, add_data_arguments, make_loaders, nonnegative_int
from MLdateset import positive_int, probability_weight, resolve_device, run_cli
from model import ADRL
from myloss import ADRLLoss, tempered_positive_weights


def mask_fragments(views, length):
    if not length:
        return views
    masked = []
    for view in views:
        width = view.shape[1]
        span = min(length, max(width - 1, 0))
        start = torch.randint(width - span + 1, (view.shape[0], 1), device=view.device)
        position = torch.arange(width, device=view.device)
        masked.append(view.masked_fill((position >= start) & (position < start + span), 0))
    return masked


def train_epoch(model, loader, objective, optimizer, device, mask_length):
    model.train()
    total_loss = 0.0
    for views, labels, _, label_mask in loader:
        views = mask_fragments([view.to(device) for view in views], mask_length)
        labels = labels.to(device)
        label_mask = label_mask.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model(views), views, labels, label_mask)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise RuntimeError("training loss became non-finite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        total_loss += value
    return total_loss / len(loader)


def make_optimizer(model, lr, momentum, weight_decay):
    weights, biases = [], []
    for parameter in model.parameters():
        (weights if parameter.ndim > 1 else biases).append(parameter)
    return torch.optim.SGD([{"params": weights, "weight_decay": weight_decay},
                            {"params": biases}], lr=lr, momentum=momentum)


def main():
    parser = ArgumentParser()
    add_data_arguments(parser)
    parser.add_argument("--epochs", type=positive_int, default=40)
    parser.add_argument("--patience", type=nonnegative_int, default=8)
    parser.add_argument("--z-dim", type=positive_int, default=128)
    parser.add_argument("--graph-heads", type=positive_int, default=4)
    parser.add_argument("--classifier-scale", type=float)
    parser.add_argument("--neighbors", type=positive_int, default=10)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--mask-length", type=nonnegative_int, default=10)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lambda-reconstruction", type=float, default=0.05)
    parser.add_argument("--lambda-prediction", type=float, default=0.05)
    parser.add_argument("--positive-temper", type=float, default=0.0)
    parser.add_argument("--neighbor-weight", type=probability_weight, default=0.0)
    parser.add_argument("--recovered-weight", type=probability_weight, default=1.0)
    parser.add_argument("--eval-samples", type=positive_int, default=4)
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()

    if args.classifier_scale is not None and (
        not math.isfinite(args.classifier_scale) or args.classifier_scale <= 0
    ):
        raise ValueError("--classifier-scale must be positive and finite")
    if not math.isfinite(args.positive_temper) or args.positive_temper < 0:
        raise ValueError("--positive-temper must be nonnegative and finite")
    device = resolve_device(args.device)
    loaders = make_loaders(args, recovery_device=device)
    checkpoint = args.checkpoint or Path("checkpoints") / f"{loaders.index_path.stem}.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    dataset = loaders.train.dataset
    torch.manual_seed(args.seed)
    model = ADRL(dataset.d_list, dataset.classes_num, args.z_dim, graph_heads=args.graph_heads,
                 classifier_scale=args.classifier_scale, dropout=args.dropout)
    model.initialize_labels(dataset.cur_labels, dataset.label_mask)
    model.to(device)
    positive_weight = tempered_positive_weights(
        dataset.cur_labels, dataset.label_mask, args.positive_temper
    )
    objective = ADRLLoss(args.alpha, args.lambda_reconstruction, args.lambda_prediction,
                         positive_weight=positive_weight).to(device)
    optimizer = make_optimizer(model, args.lr, args.momentum, args.weight_decay)

    best_score = float("-inf")
    best_state = None
    best_epoch = 0
    print(f"Index {loaders.index_path.name} | Device {device}", flush=True)
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, loaders.train, objective, optimizer, device, args.mask_length)
        metrics = evaluate(model, loaders.val, device, seed=args.seed, samples=args.eval_samples)
        score = metrics["AP"]
        if score > best_score:
            best_score = score
            best_state = {name: value.detach().to("cpu", copy=True)
                          for name, value in model.state_dict().items()}
            best_epoch = epoch
        print(f"Epoch {epoch}/{args.epochs} | Loss {loss:.6f} | "
              f"Val AP {metrics['AP']:.6f} | Val AUC {metrics['AUC']:.6f}", flush=True)
        if args.patience and epoch - best_epoch >= args.patience:
            break

    model.load_state_dict(best_state)
    results = evaluate(model, loaders.test, device, seed=args.seed, samples=args.eval_samples,
                       neighbor_weight=args.neighbor_weight,
                       recovered_weight=args.recovered_weight)
    torch.save({"model": best_state, "z_dim": args.z_dim, "epoch": best_epoch,
                "graph_heads": args.graph_heads, "neighbors": args.neighbors,
                "temperature": args.temperature, "threshold": args.threshold,
                "classifier_scale": model.classifier_scale, "eval_samples": args.eval_samples,
                "batch_size": args.batch_size, "positive_temper": args.positive_temper,
                "neighbor_weight": args.neighbor_weight, "recovered_weight": args.recovered_weight},
               checkpoint)
    print(f"Best epoch {best_epoch} | Checkpoint {checkpoint}")
    print(f"Test {format_metrics(results)}")


if __name__ == "__main__":
    run_cli(main)
