import torch
import torch.nn as nn
import torch.nn.functional as F

class PEA(nn.Module):
    """
    PEA: Position-Enhancement Attention Module (from APNet)
    Purpose:
      - Strengthens positional cues using depthwise 3×3 convolution
      - Adds lightweight channel attention
      - Designed for UAV/small-object features
    """

    def __init__(self, channels):
        super(PEA, self).__init__()

        # Position enhancement (depthwise conv)
        self.pos_conv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )

        # Channel attention (GAP + 1x1 conv)
        self.channel_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),            # B, C, 1, 1
            nn.Conv2d(channels, channels, 1),   # B, C, 1, 1
            nn.Sigmoid()
        )

    def forward(self, x):
        # Positional feature
        pos = self.pos_conv(x)

        # Channel weighting
        ch = self.channel_fc(x)

        # Enhance features
        out = x + pos * ch

        return out
