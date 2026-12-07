"""CNN for traffic sign classification.

The network is VGG-style: three conv stages that each halve the image size,
then global average pooling and a small classifier head. Batch norm and
dropout keep it stable on small, imbalanced sign datasets. With the default
48x48 input it has about 330K parameters and trains quickly on a laptop
(MPS/CUDA/CPU).
"""
import torch
from torch import nn


def conv_block(in_ch, out_ch, dropout):
    """Two 3x3 convs with BN + ReLU, then 2x2 max-pool (halves H and W)."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
        nn.Dropout2d(dropout),
    )


class TrafficSignCNN(nn.Module):
    def __init__(self, num_classes, in_channels=3, widths=(32, 64, 128), dropout=0.3):
        super().__init__()
        stages = []
        ch = in_channels
        for i, w in enumerate(widths):
            # Less dropout early (low-level edges), more later.
            stages.append(conv_block(ch, w, dropout * (i + 1) / len(widths)))
            ch = w
        self.features = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)  # works with any input size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(ch, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    # Quick shape check: python model.py
    m = TrafficSignCNN(num_classes=43)  # 43 = number of GTSRB classes
    x = torch.randn(8, 3, 48, 48)
    print(m(x).shape, f"{count_params(m):,} params")
