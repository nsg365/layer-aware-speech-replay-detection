"""
Bi-resolution processing (Muralikrishna, Ch. 4-5) adapted to replay detection on CQT.

Two LCNN embedding extractors with separate weights see the same CQT window at two temporal
resolutions: branch 1 every frame, branch 2 every (skip+1)-th frame. Their embeddings e1, e2
are fused by self-attention (thesis Eq. 4.2-4.5) into one utterance embedding.

The within-sample similarity loss (WSSL) is computed outside the model from (e1, e2):
  - "minimize": thesis WSSL, alpha * cos(e1, e2), suppresses what both resolutions share.
    For replay the shared, utterance-constant part is the channel, i.e. the replay cue itself.
  - "maximize": reversed WSSL, alpha * (1 - cos(e1, e2)), keeps what both resolutions share
    and discards fast-varying speech content.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .classifiers import LCNN


class AttentionFusion(nn.Module):
    """Self-attention over branch embeddings: two tanh layers, softmax across branches."""
    def __init__(self, emb_dim, hidden=128):
        super().__init__()
        self.dense = nn.Linear(emb_dim, hidden)
        self.score = nn.Linear(hidden, 1)

    def forward(self, embs):
        # embs: (B, n_branches, emb_dim)
        gamma = torch.tanh(self.score(torch.tanh(self.dense(embs)))).squeeze(-1)  # (B, n)
        alpha = torch.softmax(gamma, dim=1)
        return torch.sum(embs * alpha.unsqueeze(-1), dim=1), alpha


def lcnn_embedder(emb_dim):
    """LCNN-9 with its classification head replaced by an embedding projection."""
    net = LCNN(num_classes=2)
    net.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(32 * 13 * 7, emb_dim),
        nn.BatchNorm1d(emb_dim),
        nn.ReLU()
    )
    return net


class BiResolutionLCNN(nn.Module):
    """
    Two-branch LCNN on CQT at full and reduced temporal resolution, with attention fusion.
    Input: (B, 1, 432, T). Branch 2 sees frames 0, skip+1, 2(skip+1), ...
    """
    def __init__(self, emb_dim=256, skip=1, num_classes=2):
        super().__init__()
        self.skip = skip
        self.branch1 = lcnn_embedder(emb_dim)
        self.branch2 = lcnn_embedder(emb_dim)
        self.fusion = AttentionFusion(emb_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(emb_dim, num_classes)
        )

    def forward(self, cqt_x, return_embeddings=False):
        e1 = self.branch1(cqt_x)
        e2 = self.branch2(cqt_x[..., ::self.skip + 1])
        u, alpha = self.fusion(torch.stack([e1, e2], dim=1))
        out = self.classifier(u)
        if return_embeddings:
            return out, e1, e2, alpha
        return out


def wss_loss(e1, e2, mode):
    """Within-sample similarity term (mean over batch); 0 for mode 'none'."""
    if mode == "none":
        return e1.new_zeros(())
    cos = F.cosine_similarity(e1, e2, dim=1)
    if mode == "minimize":
        return cos.mean()
    if mode == "maximize":
        return (1.0 - cos).mean()
    raise ValueError(f"Unknown WSS mode: {mode}")
