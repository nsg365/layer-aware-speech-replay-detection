import torch
import torch.nn as nn
from .classifiers import LCNN
from .ssl_backbone import WavLMFeatureExtractor, LearnableWeightedSSL

class EarlyFusionConcat(nn.Module):
    """
    Early Fusion: Concatenates the flattened CQT embeddings with the 
    weighted WavLM embeddings, then passes through a Linear head.
    """
    def __init__(self, wavlm_dim=768, cqt_dim=256, num_classes=2):
        super().__init__()
        # LCNN has .features, .pool (AdaptiveAvgPool2d to 13, 7), .classifier
        self.cqt_branch = LCNN(num_classes=num_classes)
        # Replace classifier with embedding projection: 32 channels * 13 * 7 = 2912
        self.cqt_branch.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * 13 * 7, cqt_dim),
            nn.ReLU()
        )
        
        # WavLM branch
        self.wavlm_extractor = WavLMFeatureExtractor(freeze=True)
        self.wavlm_weighted = LearnableWeightedSSL(num_layers=13, hidden_dim=wavlm_dim, num_classes=wavlm_dim)
        
        # Fusion Head
        self.fusion_head = nn.Sequential(
            nn.Linear(wavlm_dim + cqt_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, cqt_x, raw_audio_x):
        # 1. CQT Branch
        cqt_emb = self.cqt_branch(cqt_x) # (Batch, cqt_dim)
        
        # 2. WavLM Branch
        wavlm_hidden = self.wavlm_extractor(raw_audio_x) # (Batch, 13, Time, 768)
        wavlm_emb = self.wavlm_weighted(wavlm_hidden)    # (Batch, wavlm_dim)
        
        # 3. Concat Fusion
        fused = torch.cat([wavlm_emb, cqt_emb], dim=1)
        return self.fusion_head(fused)


class GatedFusion(nn.Module):
    """
    Gated Fusion: Learns to dynamically weight the CQT and WavLM embeddings
    using a sigmoid gate before combining them.
    """
    def __init__(self, wavlm_dim=768, cqt_dim=256, num_classes=2):
        super().__init__()
        self.cqt_branch = LCNN(num_classes=num_classes)
        self.cqt_branch.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * 13 * 7, cqt_dim),
            nn.ReLU()
        )
        
        self.wavlm_extractor = WavLMFeatureExtractor(freeze=True)
        self.wavlm_weighted = LearnableWeightedSSL(num_layers=13, hidden_dim=wavlm_dim, num_classes=wavlm_dim)
        
        # Gate mechanism
        self.gate = nn.Sequential(
            nn.Linear(wavlm_dim + cqt_dim, wavlm_dim + cqt_dim),
            nn.Sigmoid()
        )
        
        self.fusion_head = nn.Linear(wavlm_dim + cqt_dim, num_classes)

    def forward(self, cqt_x, raw_audio_x):
        cqt_emb = self.cqt_branch(cqt_x)
        wavlm_hidden = self.wavlm_extractor(raw_audio_x)
        wavlm_emb = self.wavlm_weighted(wavlm_hidden)
        
        concat_feats = torch.cat([wavlm_emb, cqt_emb], dim=1)
        
        # Apply gate
        gate_weights = self.gate(concat_feats)
        gated_feats = concat_feats * gate_weights
        
        return self.fusion_head(gated_feats)


class CrossAttentionFusion(nn.Module):
    """
    Cross-Attention Fusion: Uses the WavLM embeddings as Queries, 
    and CQT embeddings as Keys/Values to attend to specific channel artifacts.
    """
    def __init__(self, wavlm_dim=768, num_classes=2):
        super().__init__()
        self.cqt_branch = LCNN(num_classes=num_classes)
        self.cqt_branch.classifier = nn.Identity()
        self.cqt_branch.pool = nn.Identity()
        
        self.cqt_proj = nn.Linear(32, wavlm_dim)
        
        self.wavlm_extractor = WavLMFeatureExtractor(freeze=True)
        self.layer_weights = nn.Parameter(torch.ones(13))
        
        self.cross_attn = nn.MultiheadAttention(embed_dim=wavlm_dim, num_heads=8, batch_first=True)
        self.classifier = nn.Linear(wavlm_dim, num_classes)

    def forward(self, cqt_x, raw_audio_x):
        # 1. Spatial CQT representations from features: (B, 32, H, W)
        cqt_spatial = self.cqt_branch.features(cqt_x)
        B, C, H, W = cqt_spatial.shape
        cqt_seq = cqt_spatial.view(B, C, H * W).permute(0, 2, 1) # (B, Seq=H*W, Channels=32)
        cqt_seq = self.cqt_proj(cqt_seq) # (B, Seq, wavlm_dim)
        
        # 2. WavLM Temporal Sequence
        wavlm_hidden = self.wavlm_extractor(raw_audio_x) # (B, 13, Time, 768)
        weights = torch.softmax(self.layer_weights, dim=0)
        wavlm_seq = torch.sum(wavlm_hidden * weights.view(1, -1, 1, 1), dim=1) # (B, Time, 768)
        
        # 3. Cross Attention (Q: WavLM, K/V: CQT)
        attn_out, _ = self.cross_attn(query=wavlm_seq, key=cqt_seq, value=cqt_seq)
        
        # Pool temporal dimension
        pooled_out = attn_out.mean(dim=1)
        
        return self.classifier(pooled_out)
