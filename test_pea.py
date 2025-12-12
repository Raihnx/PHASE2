from models.PEA import PEA
import torch

# Create module for 64 channels
pea = PEA(64)

# Random tensor that looks like a YOLO feature map
x = torch.randn(1, 64, 80, 80)

# Forward pass
y = pea(x)

print("Input shape :", x.shape)
print("Output shape:", y.shape)
