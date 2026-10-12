import torch
import torch.nn as nn
from transformers import WavLMModel

class WavLMFeatureExtractor(nn.Module):
    """
    Loads WavLM-Base+ and extracts hidden states from all 13 layers (embedding + 12 transformer layers).
    """
    def __init__(self, model_name="microsoft/wavlm-base-plus", freeze=True):
        super().__init__()
        self.wavlm = WavLMModel.from_pretrained(model_name)
        
        if freeze:
            for param in self.wavlm.parameters():
                param.requires_grad = False

    def forward(self, x):
        # x shape: (Batch, Time) -> 1D raw waveform
        # return_dict=True, output_hidden_states=True
        outputs = self.wavlm(x, output_hidden_states=True)
        
        # Tuple of 13 tensors, each shape: (Batch, Seq_len, 768)
        # Stack into (Batch, 13, Seq_len, 768)
        hidden_states = torch.stack(outputs.hidden_states, dim=1)
        return hidden_states

class LearnableWeightedSSL(nn.Module):
    """
    Learns a softmax-weighted sum of all layers (SUPERB style).
    """
    def __init__(self, num_layers=13, hidden_dim=768, num_classes=2):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.ones(num_layers))
        
        # Simple projection and classification head
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, hidden_states):
        # hidden_states: (Batch, num_layers, Seq_len, hidden_dim)
        weights = torch.softmax(self.layer_weights, dim=0)
        
        # Weighted sum across layers: (Batch, Seq_len, hidden_dim)
        weighted_sum = torch.sum(hidden_states * weights.view(1, -1, 1, 1), dim=1)
        
        # Temporal pooling (mean across Seq_len)
        pooled = weighted_sum.mean(dim=1)
        
        # Classification
        out = self.head(pooled)
        return out
