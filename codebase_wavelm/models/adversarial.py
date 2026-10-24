"""
Domain-adversarial training (Ganin et al., JMLR 2016) against a nuisance label.

A domain classifier predicts the nuisance label (here: the ASVspoof 2019 PA simulated
environment, 27 room-size x reverberation x talker-distance combinations) from the utterance
embedding. The gradient reversal layer flips its gradient into the embedding network, so the
network learns embeddings from which the environment cannot be predicted while the main loss
keeps them discriminative for bonafide vs spoof.
"""
import math
import torch
import torch.nn as nn


class _GradientReversal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, coeff):
        ctx.coeff = coeff
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.coeff * grad_output, None


def grl_coefficient(progress):
    """Ganin et al. ramp from 0 to 1 over training: 2 / (1 + exp(-10 p)) - 1."""
    return 2.0 / (1.0 + math.exp(-10.0 * progress)) - 1.0


class DomainAdversary(nn.Module):
    """Gradient reversal followed by a small MLP domain classifier."""
    def __init__(self, emb_dim, num_domains, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, num_domains),
        )

    def forward(self, emb, coeff):
        return self.net(_GradientReversal.apply(emb, coeff))
