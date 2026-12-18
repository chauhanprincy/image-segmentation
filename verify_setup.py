import torch
import torchvision
import numpy as np
import matplotlib
import PIL
import cv2

print("torch       :", torch.__version__)
print("torchvision :", torchvision.__version__)
print("numpy       :", np.__version__)
print("matplotlib  :", matplotlib.__version__)
print("pillow      :", PIL.__version__)
print("opencv      :", cv2.__version__)
print("CUDA GPU available:", torch.cuda.is_available())