import torch
from unet import UNet_ZL, UNet, AttU_Net, AttU_Net_ZL

# 创建一个 U-Net 实例
unet = AttU_Net_ZL(n_channels=3, n_classes=1)

# unet = UNet_ZL(3, 1)
# 生成一个随机的输入张量
input_tensor = torch.rand(1, 3, 256, 256)  # (batch_size, channels, height, width)

# 进行前向传播
output = unet(input_tensor)
