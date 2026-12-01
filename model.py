from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F

from myloss import manifold_loss


class ADRLOutput(NamedTuple):
    final_logits: torch.Tensor
    shared_logits: tuple[torch.Tensor, ...]
    private_logits: tuple[torch.Tensor, ...]
    manifold_losses: torch.Tensor
    shared_reconstructions: tuple[torch.Tensor, ...]
    private_reconstructions: tuple[torch.Tensor, ...]
    shared_critic_positive: tuple[torch.Tensor, ...]
    shared_critic_negative: tuple[torch.Tensor, ...]
    private_features: tuple[torch.Tensor, ...]
    private_means: tuple[torch.Tensor, ...]
    private_variances: tuple[torch.Tensor, ...]


class ChannelFeatures(NamedTuple):
    features: tuple[torch.Tensor, ...]
    means: tuple[torch.Tensor, ...]
    variances: tuple[torch.Tensor, ...]


def sample_gaussian(mean, variance):
    return mean + variance.sqrt() * torch.randn_like(mean)


class VariationalEncoder(nn.Module):
    def __init__(self, input_dim, latent_dim, dropout):
        super().__init__()
        self.stem = nn.Sequential(nn.Linear(input_dim, latent_dim), nn.LayerNorm(latent_dim),
                                  nn.GELU(), nn.Dropout(dropout))
        self.embedding = nn.Sequential(nn.Linear(latent_dim, latent_dim),
                                       nn.LayerNorm(latent_dim))
        self.mean = nn.Linear(latent_dim, latent_dim)
        self.variance = nn.Linear(latent_dim, latent_dim)
        nn.init.constant_(self.variance.bias, 3.0)
        nn.init.normal_(self.variance.weight, std=0.01)

    def forward(self, view):
        stem = self.stem(view)
        mean = self.mean(stem)
        variance = 1.0 + F.softplus(self.variance(stem))
        sample = sample_gaussian(mean, variance)
        weight = variance.reciprocal()
        features = weight * sample + (1.0 - weight) * self.embedding(stem)
        return features, mean, variance


class LabelGraphAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.projections = nn.Parameter(torch.empty(heads, dim, dim))
        self.source_scores = nn.Parameter(torch.empty(heads, dim, 1))
        self.target_scores = nn.Parameter(torch.empty(heads, dim, 1))
        for head in range(heads):
            nn.init.xavier_uniform_(self.projections[head])
            nn.init.xavier_uniform_(self.source_scores[head])
            nn.init.xavier_uniform_(self.target_scores[head])

    def forward(self, parameters, adjacency):
        projected = torch.matmul(parameters, self.projections)
        source = torch.bmm(projected, self.source_scores)
        target = torch.bmm(projected, self.target_scores).transpose(1, 2)
        scores = F.leaky_relu(source + target, negative_slope=0.2)
        weights = scores.masked_fill(~adjacency, -torch.inf).softmax(dim=-1)
        aggregated = torch.bmm(weights, projected).mean(dim=0)
        return F.leaky_relu(aggregated, negative_slope=0.2)


class SharedCritic(nn.Module):
    def __init__(self, view_dims, latent_dim):
        super().__init__()
        width = min(latent_dim, 128)
        self.inputs = nn.ModuleList(nn.Linear(dim, width) for dim in view_dims)
        self.representation = nn.Linear(latent_dim, width, bias=False)
        self.score = nn.Linear(width, 1)

    def forward(self, views, shared_features):
        if len(views) < 2 or views[0].shape[0] < 2:
            return (), ()
        positives = []
        negatives = []
        representations = [self.representation(features) for features in shared_features]
        for source_index, (view, projection) in enumerate(zip(views, self.inputs)):
            source = projection(view)
            for target_index, representation in enumerate(representations):
                if source_index == target_index:
                    continue
                permutation = torch.randperm(source.shape[0], device=source.device)
                aligned = self.score(F.gelu(source + representation)).squeeze(-1)
                permuted = self.score(F.gelu(source[permutation] + representation)).squeeze(-1)
                positives.append(aligned)
                negatives.append(permuted)
        return tuple(positives), tuple(negatives)


def encode_views(encoders, views):
    features, means, variances = zip(*(encoder(view) for encoder, view in zip(encoders, views)))
    return ChannelFeatures(features, means, variances)


class LabelClassifier(nn.Linear):
    def __init__(self, latent_dim, num_classes, scale):
        super().__init__(latent_dim, num_classes)
        self.scale = scale
        with torch.no_grad():
            self.weight.div_(self.scale)

    def forward(self, features, gates):
        return F.linear(features, self.weight * gates * self.scale, self.bias)


def fuse_views(features, consistency, quality=None):
    weights = consistency.clamp_min(1e-6).reciprocal()
    weights = weights / weights.sum()
    weights = weights[:, None, None]
    if quality is None:
        return (torch.stack(features) * weights).sum(dim=0)
    weights = weights * quality
    return (torch.stack(features) * weights).sum(dim=0) / weights.sum(dim=0).clamp_min(1e-8)


class ADRL(nn.Module):
    def __init__(self, view_dims, num_classes, z_dim, graph_heads=4, classifier_scale=None,
                 dropout=0.0):
        super().__init__()
        self.classifier_scale = num_classes ** 0.5 if classifier_scale is None else classifier_scale
        self.shared_encoders = nn.ModuleList(
            VariationalEncoder(dim, z_dim, dropout) for dim in view_dims
        )
        self.private_encoders = nn.ModuleList(
            VariationalEncoder(dim, z_dim, dropout) for dim in view_dims
        )
        self.shared_decoders = nn.ModuleList(nn.Linear(z_dim, dim) for dim in view_dims)
        self.private_decoders = nn.ModuleList(nn.Linear(z_dim, dim) for dim in view_dims)
        self.label_codes = nn.Parameter(torch.eye(num_classes))
        self.register_buffer("label_adjacency", torch.eye(num_classes, dtype=torch.bool))
        self.label_embedding = nn.Sequential(nn.Linear(num_classes, z_dim), nn.GELU())
        self.label_mean = nn.Linear(z_dim, z_dim)
        self.label_variance = nn.Linear(z_dim, z_dim)
        self.mean_attention = LabelGraphAttention(z_dim, graph_heads)
        self.variance_attention = LabelGraphAttention(z_dim, graph_heads)
        self.shared_classifiers = nn.ModuleList(
            LabelClassifier(z_dim, num_classes, self.classifier_scale) for _ in view_dims
        )
        self.private_classifiers = nn.ModuleList(
            LabelClassifier(z_dim, num_classes, self.classifier_scale) for _ in view_dims
        )
        self.final_classifier = LabelClassifier(z_dim, num_classes, self.classifier_scale)
        self.shared_critic = SharedCritic(view_dims, z_dim)

    @torch.no_grad()
    def initialize_labels(self, labels, label_mask):
        self.label_adjacency.copy_((labels.T @ labels) > 0)
        positives = labels.sum(dim=0)
        negatives = label_mask.sum(dim=0) - positives
        bias = (positives + 1).log() - (negatives + 1).log()
        for classifier in (*self.shared_classifiers, *self.private_classifiers,
                           self.final_classifier):
            classifier.bias.copy_(bias)

    def _label_gates(self):
        support = self.label_adjacency
        diagonal = torch.eye(support.shape[0], dtype=torch.bool, device=support.device)
        support = support | (diagonal & ~support.any(dim=1, keepdim=True))
        label_features = self.label_embedding(self.label_codes)
        mean = self.mean_attention(self.label_mean(label_features), support)
        variance = F.softplus(self.label_variance(label_features))
        variance = F.softplus(self.variance_attention(variance, support)) + 1e-6
        return sample_gaussian(mean, variance).sigmoid()

    def _classify_branch(self, features, gates, classifiers, quality=None):
        logits = tuple(head(view, gates) for view, head in zip(features, classifiers))
        consistency = torch.stack([manifold_loss(view, logit.sigmoid())
                                   for view, logit in zip(features, logits)])
        return fuse_views(features, consistency, quality), logits, consistency

    def _predict(self, shared, private, quality=None):
        gates = self._label_gates()
        shared_fused, shared_logits, shared_consistency = self._classify_branch(
            shared, gates, self.shared_classifiers, quality,
        )
        private_fused, private_logits, private_consistency = self._classify_branch(
            private, gates, self.private_classifiers, quality,
        )
        fused = shared_fused * private_fused.sigmoid()
        final_logits = self.final_classifier(fused, gates)
        return final_logits, shared_logits, private_logits, torch.cat((shared_consistency, private_consistency))

    def forward(self, views):
        shared = encode_views(self.shared_encoders, views)
        private = encode_views(self.private_encoders, views)
        prediction, shared_logits, private_logits, consistency = self._predict(shared.features, private.features)
        shared_reconstructed = tuple(decoder(view) for decoder, view in zip(self.shared_decoders, shared.features))
        private_reconstructed = tuple(decoder(view) for decoder, view in zip(self.private_decoders, private.features))
        positive, negative = self.shared_critic(views, shared.features)
        return ADRLOutput(
            prediction, shared_logits, private_logits, consistency, shared_reconstructed,
            private_reconstructed, positive, negative, private.features, private.means, private.variances,
        )

    def predict(self, views, view_mask=None, recovered_weight=1.0):
        shared = encode_views(self.shared_encoders, views)
        private = encode_views(self.private_encoders, views)
        quality = None
        if view_mask is not None and recovered_weight != 1.0:
            quality = recovered_weight + (1 - recovered_weight) * view_mask.T.unsqueeze(-1)
        prediction, *_ = self._predict(shared.features, private.features, quality)
        return prediction.sigmoid()
