"""
Fusion Model Architectures for Layer-Aware Audio Replay Detection.
Supports cached multi-layer WavLM pooled features (13, 1536) + CQT spectrograms (1, 432, 250).
"""
import torch
import torch.nn as nn
from .classifiers import LCNN

class CachedEarlyFusionConcat(nn.Module):
    """
    Early Concatenation Fusion using pre-cached WavLM pooled features (13 layers * 1536 dim)
    and CQT spectrograms.
    """
    def __init__(self, wavlm_feat_dim=1536, cqt_emb_dim=256, num_layers=13, num_classes=2):
        super().__init__()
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

    def forward(self, cqt_x, wavlm_layers_x):
        """
        cqt_x: (Batch, 1, 432, 250)
        wavlm_layers_x: (Batch, 13, 1536)
        """
        # CQT branch embedding
        cqt_emb = self.cqt_branch(cqt_x) # (Batch, 256)

        # Softmax-weighted layer combination
        weights = torch.softmax(self.layer_weights, dim=0) # (13,)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1) # (Batch, 1536)
        wavlm_emb = self.wavlm_proj(wavlm_weighted) # (Batch, 256)

        # Concatenate and classify
        fused = torch.cat([cqt_emb, wavlm_emb], dim=1)
        return self.fusion_head(fused)


class CachedGatedFusion(nn.Module):
    """
    Gated Fusion: Learns dynamic routing weights (Sigmoid gating)
    between CQT spectral cues and Layer-weighted WavLM foundation representations.
    """
    def __init__(self, wavlm_feat_dim=1536, emb_dim=256, num_layers=13, num_classes=2):
        super().__init__()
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

    def forward(self, cqt_x, wavlm_layers_x):
        cqt_emb = self.cqt_branch(cqt_x) # (B, emb_dim)

        weights = torch.softmax(self.layer_weights, dim=0)
        wavlm_weighted = torch.sum(wavlm_layers_x * weights.view(1, -1, 1), dim=1)
        wavlm_emb = self.wavlm_proj(wavlm_weighted) # (B, emb_dim)

        # Compute gate: dynamic weighting between modalities
        combined = torch.cat([cqt_emb, wavlm_emb], dim=1)
        g = self.gate(combined) # (B, emb_dim) in [0, 1]

        # Gated combination: g * cqt + (1 - g) * wavlm
        fused = g * cqt_emb + (1.0 - g) * wavlm_emb
        return self.classifier(fused)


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
