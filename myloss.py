import torch
from torch import nn
from torch.nn import functional as F


def manifold_loss(features, probabilities):
    batch_size = features.shape[0]
    if batch_size < 2:
        return features.new_zeros(())

    features = F.normalize(features, dim=-1)
    labels = F.normalize(probabilities, dim=-1)
    eps = torch.finfo(features.dtype).eps
    similarity = (0.5 * (features @ features.T + 1)).clamp(eps, 1 - eps)
    target = (labels @ labels.T).clamp(0, 1)
    loss = -target * similarity.log() - (1 - target) * torch.log1p(-similarity)
    return loss.fill_diagonal_(0).sum() / (batch_size * (batch_size - 1))


def tempered_positive_weights(labels, label_mask, positive_temper):
    if not positive_temper:
        return None
    positives = (labels * label_mask).sum(dim=0)
    negatives = label_mask.sum(dim=0) - positives
    return ((negatives + 1) / (positives + 1)).pow(positive_temper).clamp(1, 6)


def masked_prediction_loss(logits, labels, label_mask, positive_weight=None):
    if positive_weight is not None:
        logits = logits + positive_weight.log()
    loss = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none", pos_weight=positive_weight,
    )
    return (loss * label_mask).sum() / label_mask.sum().clamp_min(1)


def reconstruction_loss(shared, private, targets):
    losses = [
        F.mse_loss(shared_view, target) + F.mse_loss(private_view, target)
        for shared_view, private_view, target in zip(shared, private, targets)
    ]
    return torch.stack(losses).mean()


def private_dependence_loss(features, means, variances):
    count = len(features)
    features = torch.stack(features).float().unsqueeze(0)
    means = torch.stack(means).float().unsqueeze(1)
    variances = torch.stack(variances).float().unsqueeze(1).clamp_min(torch.finfo(features.dtype).eps)
    log_ratios = 0.5 * (features.square() - variances.log()
                        - (features - means).square() / variances)
    pair_scores = log_ratios.clamp_min(-10.0).mean(dim=(2, 3))
    return (pair_scores.sum() - pair_scores.diagonal().sum()) / (count * (count - 1))


class ADRLLoss(nn.Module):
    def __init__(self, alpha, lambda_reconstruction, lambda_prediction, positive_weight=None):
        super().__init__()
        self.alpha = alpha
        self.lambda_reconstruction = lambda_reconstruction
        self.lambda_prediction = lambda_prediction
        self.register_buffer("positive_weight", positive_weight)

    def forward(self, output, targets, labels, label_mask):
        classification = masked_prediction_loss(
            output.final_logits, labels, label_mask, self.positive_weight,
        )
        branch_predictions = (*output.shared_logits, *output.private_logits)
        auxiliary = torch.stack([
            masked_prediction_loss(logits, labels, label_mask, self.positive_weight)
            for logits in branch_predictions
        ]).mean()
        reconstruction = reconstruction_loss(
            output.shared_reconstructions, output.private_reconstructions, targets
        )
        loss = (self.alpha * classification + self.lambda_reconstruction * reconstruction
                + self.lambda_prediction * auxiliary + 0.05 * output.manifold_losses.mean())
        if output.shared_critic_positive:
            positive = torch.stack(output.shared_critic_positive)
            negative = torch.stack(output.shared_critic_negative)
            shared = (F.softplus(-positive) + F.softplus(negative)).mean()
            loss = loss + 0.01 * shared
        if len(output.private_features) > 1:
            private = private_dependence_loss(
                output.private_features, output.private_means, output.private_variances
            )
            loss = loss + 0.01 * private
        return loss
