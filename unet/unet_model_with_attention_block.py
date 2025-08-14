

from .unet_parts import *


class Attention_block(nn.Module):
    """
    Attention Block
    """

    def __init__(self, F_g, F_l, F_int):
        super(Attention_block, self).__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        out = x * psi
        return out

# 作用：
# 当 bilinear=False 时（使用转置卷积上采样），factor=1，网络保持原有的通道数。
# 当 bilinear=True 时（使用双线性插值上采样），factor=2，网络的最深层和上采样层的通道数减半。
#
#
# 目的：
# 在使用双线性插值时，减少网络参数和计算量。因为双线性插值本身不包含可学习参数，所以可以通过减少通道数来平衡模型的复杂度。
# 这种设计可以在保持模型性能的同时，减少模型大小和计算开销。

class AttentionUNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(AttentionUNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.att1 = Attention_block(F_g=512 // factor, F_l=512 // factor, F_int=256 // factor)
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.att2 = Attention_block(F_g=256 // factor, F_l=256 // factor, F_int=128 // factor)
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.att3 = Attention_block(F_g=128 // factor, F_l=128 // factor, F_int=64 // factor)
        self.up4 = (Up(128, 64, bilinear))
        self.att4 = Attention_block(F_g=64, F_l=64, F_int=32)
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x4 = self.att1(g=x5, x=x4)
        x = self.up1(x5, x4)
        x3 = self.att2(g=x, x=x3)
        x = self.up2(x, x3)
        x2 = self.att3(g=x, x=x2)
        x = self.up3(x, x2)
        x1 = self.att4(g=x, x=x1)
        x = self.up4(x, x1)
        logits = self.outc(x)


        # x = self.up1(x5, x4)
        # x = self.up2(x, x3)
        # x = self.up3(x, x2)
        # x = self.up4(x, x1)
        # logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)