"""
Fusion Model Architectures for Layer-Aware Audio Replay Detection.
Supports cached multi-layer WavLM pooled features (13, 1536) + CQT spectrograms (1, 432, 250).
"""
import torch
import torch.nn as nn
from .classifiers import LCNN


class BranchBalanceMixin:
    """
    Optional tools against modality laziness (the fusion leaning on the CQT branch):
      - standardize_wavlm: z-score the (13, 1536) WavLM input with fixed 2019-train statistics
      - aux_heads: per-branch linear classifiers, trained with an auxiliary loss
      - modality_dropout: during training, zero one branch's embedding for this fraction of samples
    All are off by default, so legacy checkpoints load unchanged.
    """
    def _init_balance(self, emb_dims, num_layers, wavlm_feat_dim, num_classes,
                      standardize_wavlm, aux_heads, modality_dropout):
        self.standardize_wavlm = standardize_wavlm
        self.modality_dropout = modality_dropout
        if standardize_wavlm:
            self.register_buffer("wavlm_mean", torch.zeros(num_layers, wavlm_feat_dim))
            self.register_buffer("wavlm_std", torch.ones(num_layers, wavlm_feat_dim))
        self.aux_heads = None
        if aux_heads:
            self.aux_heads = nn.ModuleList([nn.Linear(d, num_classes) for d in emb_dims])

    def set_wavlm_stats(self, mean, std):
        self.wavlm_mean.copy_(mean)
        self.wavlm_std.copy_(std)

    def _prep_wavlm(self, wavlm_layers_x):
        if self.standardize_wavlm:
            return (wavlm_layers_x - self.wavlm_mean) / self.wavlm_std
        return wavlm_layers_x

    def _drop_modality(self, cqt_emb, wavlm_emb):
        """Zero exactly one branch (chosen at random) for a modality_dropout fraction of samples."""
        if not self.training or self.modality_dropout <= 0:
            return cqt_emb, wavlm_emb
        B = cqt_emb.size(0)
        drop = torch.rand(B, device=cqt_emb.device) < self.modality_dropout
        drop_cqt = drop & (torch.rand(B, device=cqt_emb.device) < 0.5)
        drop_wavlm = drop & ~drop_cqt
        cqt_emb = cqt_emb * (~drop_cqt).float().unsqueeze(1)
        wavlm_emb = wavlm_emb * (~drop_wavlm).float().unsqueeze(1)
        return cqt_emb, wavlm_emb

    def _aux_logits(self, cqt_emb, wavlm_emb):
        return self.aux_heads[0](cqt_emb), self.aux_heads[1](wavlm_emb)

class CachedEarlyFusionConcat(BranchBalanceMixin, nn.Module):
    """
    Early Concatenation Fusion using pre-cached WavLM pooled features (13 layers * 1536 dim)
    and CQT spectrograms.
    """
    def __init__(self, wavlm_feat_dim=1536, cqt_emb_dim=256, num_layers=13, num_classes=2,
                 standardize_wavlm=False, aux_heads=False, modality_dropout=0.0):
        super().__init__()
        self._init_balance((cqt_emb_dim, 256), num_layers, wavlm_feat_dim, num_classes,
                           standardize_wavlm, aux_heads, modality_dropout)
        # 1. CQT Branch (LCNN with modified classification head)
        self.cqt_branch = LCNN(num_classes=num_classes)
        self.cqt_branch.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * 13 * 7, cqt_emb_dim),
            nn.BatchNorm1d(cqt_emb_dim),
            nn.ReLU()
        )

        # 2. Layer-Weighted WavLM branch (SUPERB style softmax weighting over 13 layers)
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        self.wavlm_proj = nn.Sequential(
            nn.Linear(wavlm_feat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU()
        )

        # 3. Concatenation Classifier Head
        self.fusion_head = nn.Sequential(
            nn.Linear(cqt_emb_dim + 256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, cqt_x, wavlm_layers_x, return_aux=False):
        """
        cqt_x: (Batch, 1, 432, 250)
        wavlm_layers_x: (Batch, 13, 1536)
        return_aux: also return per-branch logits (requires aux_heads=True)
        """
        # CQT branch embedding
        cqt_emb = self.cqt_branch(cqt_x) # (Batch, 256)

        # Softmax-weighted layer combination
        wavlm_layers_x = self._prep_wavlm(wavlm_layers_x)
        weights = torch.softmax(self.layer_weights, dim=0) # (13,)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1) # (Batch, 1536)
        wavlm_emb = self.wavlm_proj(wavlm_weighted) # (Batch, 256)

        # Concatenate and classify
        fused = torch.cat(self._drop_modality(cqt_emb, wavlm_emb), dim=1)
        out = self.fusion_head(fused)
        if return_aux:
            return (out, *self._aux_logits(cqt_emb, wavlm_emb))
        return out


class CachedGatedFusion(BranchBalanceMixin, nn.Module):
    """
    Gated Fusion: Learns dynamic routing weights (Sigmoid gating)
    between CQT spectral cues and Layer-weighted WavLM foundation representations.
    """
    def __init__(self, wavlm_feat_dim=1536, emb_dim=256, num_layers=13, num_classes=2,
                 standardize_wavlm=False, aux_heads=False, modality_dropout=0.0):
        super().__init__()
        self._init_balance((emb_dim, emb_dim), num_layers, wavlm_feat_dim, num_classes,
                           standardize_wavlm, aux_heads, modality_dropout)
        # CQT branch
        self.cqt_branch = LCNN(num_classes=num_classes)
        self.cqt_branch.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * 13 * 7, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )

        # Layer-weighted WavLM branch
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        self.wavlm_proj = nn.Sequential(
            nn.Linear(wavlm_feat_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )

        # Gating network
        self.gate = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim),
            nn.Sigmoid()
        )

        # Fusion Head
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(emb_dim, num_classes)
        )

    def forward(self, cqt_x, wavlm_layers_x, return_aux=False):
        cqt_emb = self.cqt_branch(cqt_x) # (B, emb_dim)

        wavlm_layers_x = self._prep_wavlm(wavlm_layers_x)
        weights = torch.softmax(self.layer_weights, dim=0)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1)
        wavlm_emb = self.wavlm_proj(wavlm_weighted) # (B, emb_dim)
        aux_inputs = (cqt_emb, wavlm_emb)
        cqt_emb, wavlm_emb = self._drop_modality(cqt_emb, wavlm_emb)

        # Compute gate: dynamic weighting between modalities
        combined = torch.cat([cqt_emb, wavlm_emb], dim=1)
        g = self.gate(combined) # (B, emb_dim) in [0, 1]

        # Gated combination: g * cqt + (1 - g) * wavlm
        fused = g * cqt_emb + (1.0 - g) * wavlm_emb
        out = self.classifier(fused)
        if return_aux:
            return (out, *self._aux_logits(*aux_inputs))
        return out


class CachedWavLMOnly(BranchBalanceMixin, nn.Module):
    """
    WavLM-only baseline: the same layer-weighted WavLM branch and head as CachedGatedFusion,
    with no CQT input. Takes (cqt_x, wavlm_layers_x) like the fusion models and ignores cqt_x,
    so the same training and evaluation code applies.
    """
    def __init__(self, wavlm_feat_dim=1536, emb_dim=256, num_layers=13, num_classes=2,
                 standardize_wavlm=False):
        super().__init__()
        self._init_balance((), num_layers, wavlm_feat_dim, num_classes,
                           standardize_wavlm, aux_heads=False, modality_dropout=0.0)
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        self.wavlm_proj = nn.Sequential(
            nn.Linear(wavlm_feat_dim, emb_dim),
            nn.BatchNorm1d(emb_dim),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(emb_dim, num_classes)
        )

    def forward(self, cqt_x, wavlm_layers_x):
        wavlm_layers_x = self._prep_wavlm(wavlm_layers_x)
        weights = torch.softmax(self.layer_weights, dim=0)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1)
        return self.classifier(self.wavlm_proj(wavlm_weighted))


class CachedCrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion: Uses Layer-weighted WavLM embedding as Query,
    attending over spatial CQT feature tokens (Keys and Values).
    """
    def __init__(self, wavlm_feat_dim=1536, attn_dim=128, num_layers=13, num_classes=2):
        super().__init__()
        # CQT Feature extractor (spatial maps)
        self.cqt_branch = LCNN(num_classes=num_classes)
        self.cqt_branch.classifier = nn.Identity()
        self.cqt_branch.pool = nn.Identity()
        # Features output: (B, 32, H, W). We project 32 channels to attn_dim
        self.cqt_token_proj = nn.Linear(32, attn_dim)

        # Layer-weighted WavLM branch
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        self.wavlm_q_proj = nn.Linear(wavlm_feat_dim, attn_dim)

        # Multi-Head Cross-Attention (1 query token attending to H*W key/value tokens)
        self.cross_attn = nn.MultiheadAttention(embed_dim=attn_dim, num_heads=4, batch_first=True)

        self.classifier = nn.Sequential(
            nn.Linear(attn_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, num_classes)
        )

    def forward(self, cqt_x, wavlm_layers_x):
        # 1. Spatial CQT representations: (B, 32, H, W)
        cqt_spatial = self.cqt_branch.features(cqt_x)
        B, C, H, W = cqt_spatial.shape
        cqt_tokens = cqt_spatial.view(B, C, H * W).permute(0, 2, 1) # (B, Seq=H*W, 32)
        cqt_kv = self.cqt_token_proj(cqt_tokens) # (B, Seq, attn_dim)

        # 2. WavLM Query Token: (B, 1, attn_dim)
        weights = torch.softmax(self.layer_weights, dim=0)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1) # (B, 1536)
        query = self.wavlm_q_proj(wavlm_weighted).unsqueeze(1) # (B, 1, attn_dim)

        # 3. Cross Attention (Q: WavLM, K,V: CQT)
        attn_out, _ = self.cross_attn(query=query, key=cqt_kv, value=cqt_kv) # (B, 1, attn_dim)
        out = attn_out.squeeze(1)

        return self.classifier(out)
