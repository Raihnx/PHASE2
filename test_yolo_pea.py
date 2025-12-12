from models.common import *
from models.yolo import Model
import torch

model = Model('models/yolov5s.yaml')
x = torch.randn(1, 3, 640, 640)
y = model(x)

print("Model loaded and forward pass successful!")
