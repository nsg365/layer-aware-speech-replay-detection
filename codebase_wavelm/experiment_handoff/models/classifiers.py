import torch
import torch.nn as nn
import torch.nn.functional as F

class MFM(nn.Module):
    """
    Max-Feature-Map activation.
    Splits the feature channels in half and takes the element-wise maximum.
    """
    def forward(self, x):
        c = x.size(1) // 2
        return torch.max(x[:, :c], x[:, c:])

class LCNN(nn.Module):
    """
    Light CNN (LCNN-9) for ASVspoof, using Max-Feature-Map (MFM).
    Input shape expected: (Batch, 1, Freq, Time)
    """
    def __init__(self, num_classes=2):
        super(LCNN, self).__init__()
        
        self.features = nn.Sequential(
            # 1. Conv + MFM + MaxPool
            nn.Conv2d(1, 64, kernel_size=5, stride=1, padding=2),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            
            # 2. Conv + MFM + Conv + MFM + MaxPool
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0),
            MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 96, kernel_size=3, stride=1, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            nn.BatchNorm2d(48),
            
            # 3. Conv + MFM + Conv + MFM + MaxPool
            nn.Conv2d(48, 96, kernel_size=1, stride=1, padding=0),
            MFM(),
            nn.BatchNorm2d(48),
            nn.Conv2d(48, 128, kernel_size=3, stride=1, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0),
            
            # 4. Conv + MFM + Conv + MFM
            nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0),
            MFM(),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            MFM(),
            nn.BatchNorm2d(32),
            
            # 5. Conv + MFM + MaxPool
            nn.Conv2d(32, 64, kernel_size=1, stride=1, padding=0),
            MFM(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            MFM(),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0)
        )
        
        # Pool to a fixed spatial size so the Linear layer always works
        self.pool = nn.AdaptiveAvgPool2d((13, 7))
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(32 * 13 * 7, 160),
            MFM(),
            nn.Dropout(0.5),
            nn.Linear(80, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

if __name__ == "__main__":
    model = LCNN()
    # Dummy input: Batch=2, Channels=1, Freq=432 (from CQT), Time=250 (~4 sec)
    dummy_in = torch.randn(2, 1, 432, 250)
    out = model(dummy_in)
    print(f"LCNN Output shape: {out.shape}")
