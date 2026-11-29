import torch
import torch.nn as nn

class TrafficSignCNN(nn.Module):
    """CNN pentru clasificarea imaginilor RGB 32x32 în 43 de clase."""
    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            # 3x32x32 -> 32x32x32
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            # -> 32x16x16
            nn.MaxPool2d(2),

            # -> 64x16x16
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            # -> 64x8x8
            nn.MaxPool2d(2),

            # -> 128x8x8
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            # -> 128x4x4
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),              # 128*4*4 = 2048 caracteristici
            nn.Linear(2048, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.4),
            nn.Linear(256, num_classes) # logits pentru cele 43 de clase
        )

    def forward(self, x):
        return self.classifier(self.features(x))
