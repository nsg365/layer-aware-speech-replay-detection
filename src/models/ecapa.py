"""
ECAPA-TDNN on frame-level WavLM features from early layers.

Pipeline: waveform -> frozen WavLM-Base+ truncated after the last needed transformer layer
-> learnable softmax-weighted sum of the selected hidden states (frame level)
-> ECAPA-TDNN (Desplanques et al., Interspeech 2020) with attentive statistics pooling
-> utterance embedding -> bonafide/spoof classifier.

Only the layer weights, ECAPA-TDNN and classifier are trained; WavLM stays frozen and is
kept out of the saved checkpoints.
"""
import torch
import torch.nn as nn
from transformers import WavLMModel


class WavLMEarlyLayers(nn.Module):
    """
    Frozen WavLM returning hidden states for the requested layers (0 = input to the first
    transformer block). Transformer blocks after max(layers) are dropped, which gives identical
    outputs for those layers at a fraction of the cost.
    """
    def __init__(self, layers, model_name="microsoft/wavlm-base-plus"):
        super().__init__()
        self.layers = list(layers)
        self.wavlm = WavLMModel.from_pretrained(model_name)
        # Keep at least one block: with none, WavLM returns no hidden states (layer 0 is its input)
        n_blocks = max(max(self.layers), 1)
        self.wavlm.encoder.layers = nn.ModuleList(list(self.wavlm.encoder.layers)[:n_blocks])
        self.wavlm.eval()
        for p in self.wavlm.parameters():
            p.requires_grad = False

    def train(self, mode=True):
        # Stays in eval mode: frozen feature extractor, no dropout
        return super().train(False)

    @torch.no_grad()
    def forward(self, wav):
        return self.forward_grad(wav)

    def forward_grad(self, wav):
        """As forward, but differentiable with respect to the waveform (weights stay frozen; revision P12)."""
        hidden = self.wavlm(wav, output_hidden_states=True).hidden_states
        return torch.stack([hidden[i] for i in self.layers], dim=1).float()  # (B, L, T, 768)


class SEModule(nn.Module):
    def __init__(self, channels, bottleneck=128):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.se(x)


class SERes2Block(nn.Module):
    """1x1 conv -> Res2 dilated convs over `scale` channel groups -> 1x1 conv -> SE, with residual."""
    def __init__(self, channels, kernel_size, dilation, scale=8):
        super().__init__()
        width = channels // scale
        self.scale, self.width = scale, width
        self.conv1 = nn.Conv1d(channels, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        pad = (kernel_size // 2) * dilation
        self.convs = nn.ModuleList([nn.Conv1d(width, width, kernel_size, dilation=dilation, padding=pad)
                                    for _ in range(scale - 1)])
        self.bns = nn.ModuleList([nn.BatchNorm1d(width) for _ in range(scale - 1)])
        self.conv3 = nn.Conv1d(width * scale, channels, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.se = SEModule(channels)

    def forward(self, x):
        out = self.bn1(self.relu(self.conv1(x)))
        chunks = torch.split(out, self.width, dim=1)
        outs, sp = [], None
        for i in range(self.scale - 1):
            sp = chunks[i] if i == 0 else sp + chunks[i]
            sp = self.bns[i](self.relu(self.convs[i](sp)))
            outs.append(sp)
        outs.append(chunks[self.scale - 1])
        out = self.bn3(self.relu(self.conv3(torch.cat(outs, dim=1))))
        return self.se(out) + x


class AttentiveStatsPool(nn.Module):
    """Channel-dependent attentive statistics pooling with global context (ECAPA-TDNN)."""
    def __init__(self, channels, attn_dim=256):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels * 3, attn_dim, kernel_size=1),
            nn.ReLU(),
            nn.BatchNorm1d(attn_dim),
            nn.Tanh(),
            nn.Conv1d(attn_dim, channels, kernel_size=1),
            nn.Softmax(dim=2),
        )

    def forward(self, x):
        t = x.size(-1)
        mean = x.mean(dim=2, keepdim=True).expand(-1, -1, t)
        std = torch.sqrt(x.var(dim=2, keepdim=True, unbiased=False).clamp(min=1e-4)).expand(-1, -1, t)
        w = self.attention(torch.cat([x, mean, std], dim=1))
        mu = torch.sum(x * w, dim=2)
        sg = torch.sqrt((torch.sum(x * x * w, dim=2) - mu * mu).clamp(min=1e-4))
        return torch.cat([mu, sg], dim=1)


class ECAPATDNN(nn.Module):
    """ECAPA-TDNN: (B, in_dim, T) -> (B, emb_dim)."""
    def __init__(self, in_dim=768, channels=512, emb_dim=192):
        super().__init__()
        self.conv1 = nn.Conv1d(in_dim, channels, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(channels)
        self.relu = nn.ReLU()
        self.layer1 = SERes2Block(channels, kernel_size=3, dilation=2)
        self.layer2 = SERes2Block(channels, kernel_size=3, dilation=3)
        self.layer3 = SERes2Block(channels, kernel_size=3, dilation=4)
        self.mfa = nn.Conv1d(3 * channels, 1536, kernel_size=1)
        self.pool = AttentiveStatsPool(1536)
        self.bn_pool = nn.BatchNorm1d(3072)
        self.fc = nn.Linear(3072, emb_dim)
        self.bn_emb = nn.BatchNorm1d(emb_dim)

    def forward(self, x):
        x = self.bn1(self.relu(self.conv1(x)))
        x1 = self.layer1(x)
        x2 = self.layer2(x + x1)
        x3 = self.layer3(x + x1 + x2)
        x = self.relu(self.mfa(torch.cat([x1, x2, x3], dim=1)))
        return self.bn_emb(self.fc(self.bn_pool(self.pool(x))))


def build_ecapa(backend, in_dim, channels, emb_dim):
    """ECAPA-TDNN of the chosen implementation with matching channel and embedding sizes."""
    if backend == "speechbrain":
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        return ECAPA_TDNN(in_dim, channels=[channels] * 4 + [1536], lin_neurons=emb_dim)
    if backend == "ours":
        return ECAPATDNN(in_dim, channels, emb_dim)
    raise ValueError(f"Unknown ECAPA backend: {backend}")


def ecapa_embed(ecapa, backend, x):
    """Embed a (B, T, D) frame sequence."""
    if backend == "speechbrain":
        return ecapa(x).squeeze(1)          # SpeechBrain takes (B, T, D), returns (B, 1, E)
    return ecapa(x.transpose(1, 2))         # ours takes (B, D, T)


class WavLMECAPA(nn.Module):
    """
    Learnable layer weighting over frame-level WavLM features, ECAPA-TDNN, classifier.
    backend="ours" uses ECAPATDNN above; backend="speechbrain" uses SpeechBrain's reference
    ECAPA_TDNN with the same channel and embedding sizes.
    """
    def __init__(self, num_layers, in_dim=768, channels=512, emb_dim=192, num_classes=2, backend="ours"):
        super().__init__()
        self.backend = backend
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.ecapa = build_ecapa(backend, in_dim, channels, emb_dim)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, layer_feats, return_embedding=False):
        # layer_feats: (B, L, T, D) -> weighted sum over layers -> (B, T, D)
        w = torch.softmax(self.layer_weights, dim=0)
        x = torch.sum(layer_feats * w.view(1, -1, 1, 1), dim=1)
        emb = ecapa_embed(self.ecapa, self.backend, x)
        out = self.classifier(emb)
        if return_embedding:
            return out, emb
        return out


class WavLMBiResECAPA(nn.Module):
    """
    Bi-resolution processing (Muralikrishna, Ch. 4) on frame-level WavLM features.
    The layer-weighted frame sequence feeds two ECAPA-TDNNs with separate weights: branch 1
    sees every frame, branch 2 every (skip+1)-th frame (skip=0 gives two full-resolution
    branches, the capacity control). Embeddings are fused by self-attention.
    """
    def __init__(self, num_layers, in_dim=768, channels=512, emb_dim=192, num_classes=2,
                 backend="ours", skip=1):
        super().__init__()
        from .biresolution import AttentionFusion
        self.backend, self.skip = backend, skip
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.branch1 = build_ecapa(backend, in_dim, channels, emb_dim)
        self.branch2 = build_ecapa(backend, in_dim, channels, emb_dim)
        self.fusion = AttentionFusion(emb_dim)
        self.classifier = nn.Linear(emb_dim, num_classes)

    def forward(self, layer_feats, return_embeddings=False):
        w = torch.softmax(self.layer_weights, dim=0)
        x = torch.sum(layer_feats * w.view(1, -1, 1, 1), dim=1)          # (B, T, D)
        e1 = ecapa_embed(self.branch1, self.backend, x)
        e2 = ecapa_embed(self.branch2, self.backend, x[:, ::self.skip + 1])
        u, alpha = self.fusion(torch.stack([e1, e2], dim=1))
        out = self.classifier(u)
        if return_embeddings:
            return out, e1, e2, alpha
        return out
