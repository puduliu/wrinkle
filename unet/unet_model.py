""" Full assembly of the parts to form the complete network """

from .unet_parts import *


class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet, self).__init__()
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
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        # print(f'x.shape----{x.shape}')
        x1 = self.inc(x)
        # print(f'x1.shape----{x1.shape}')
        x2 = self.down1(x1)
        # print(f'x2.shape----{x2.shape}')
        x3 = self.down2(x2)
        # print(f'x3.shape----{x3.shape}')
        x4 = self.down3(x3)
        # print(f'x4.shape----{x4.shape}')
        x5 = self.down4(x4)
        # print(f'x5.shape----{x5.shape}')
        x = self.up1(x5, x4)
        # print(f'x1.shape----{x1.shape}')
        x = self.up2(x, x3)
        # print(f'x1.shape----{x1.shape}')
        x = self.up3(x, x2)
        # print(f'x1.shape----{x1.shape}')
        x = self.up4(x, x1)
        # print(f'x1.shape----{x1.shape}')
        logits = self.outc(x)
        # print(f'x1.shape----{x1.shape}')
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

class UNet_ZL(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet_ZL, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)

        self.Att4 = Attention_block(F_g=256, F_l=256, F_int=128)  # 256 , 256 , 128

        # 去掉 Down 4 层
        self.up1 = Up(512, 256, bilinear)
        self.up2 = Up(256, 128, bilinear)
        self.up3 = Up(128, 64, bilinear)
        # 去掉 Up 4 层
        self.outc = OutConv(64, n_classes)

        # d5 = self.Up5(e5)
        # print(f'd5.shape1----{d5.shape}')
        # x4 = self.Att5(g=d5, x=e4)
        # print(f'x4 = self.Att5(g=d5, x=e4)----x4.shape:{x4.shape}----d5.shape:{d5.shape}----e4.shape:{e4.shape}')
        # d5 = torch.cat((x4, d5), dim=1)

    def forward(self, x):
        print(f'input.shape----{x.shape}-----',self.bilinear)
        x1 = self.inc(x)
        print(f'x1.shape----{x1.shape}')
        x2 = self.down1(x1)
        print(f'x2.shape----{x2.shape}')
        x3 = self.down2(x2)
        print(f'x3.shape----{x3.shape}')
        x4 = self.down3(x3)
        print(f'x4.shape----{x4.shape}')
        # 去掉 down4 和 up4



        x = self.up1(x4, x3)
        print(f'up1.shape----{x.shape}')
        x = self.up2(x, x2)
        print(f'up2.shape----{x.shape}')
        x = self.up3(x, x1)
        print(f'up3.shape----{x.shape}')
        logits = self.outc(x)
        print(f'logits.shape----{logits.shape}')
        return logits


class UNet_Mobile(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=False):
        super(UNet_Mobile, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        # 去掉 Down 4 层
        factor = 2 if bilinear else 1
        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64, bilinear)
        # 去掉 Up 4 层
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        print(f'input.shape----{x.shape}')
        x1 = self.inc(x)
        print(f'x1.shape----{x1.shape}')
        x2 = self.down1(x1)
        print(f'x2.shape----{x2.shape}')
        x3 = self.down2(x2)
        print(f'x3.shape----{x3.shape}')
        x4 = self.down3(x3)
        print(f'x4.shape----{x4.shape}')
        # 去掉 down4 和 up4
        x = self.up1(x4, x3)
        print(f'up1.shape----{x.shape}')
        x = self.up2(x, x2)
        print(f'up2.shape----{x.shape}')
        x = self.up3(x, x1)
        print(f'up3.shape----{x.shape}')
        logits = self.outc(x)
        print(f'logits.shape----{logits.shape}')
        return logits


# 多尺度UNet
class MultiScaleUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=1):
        super().__init__()
        # 多尺度输入处理
        self.scale1 = UNet(n_channels, n_classes)  # 原始尺度
        self.scale2 = UNet(n_channels, n_classes)  # 0.5倍尺度
        self.scale3 = UNet(n_channels, n_classes)  # 2倍尺度
        
        self.fusion = nn.Conv2d(n_classes * 3, n_classes, 1)
    
    def forward(self, x):
        # 多尺度处理
        out1 = self.scale1(x)
        out2 = F.interpolate(self.scale2(F.interpolate(x, scale_factor=0.5)), 
                           size=x.shape[-2:])
        out3 = F.interpolate(self.scale3(F.interpolate(x, scale_factor=2.0)), 
                           size=x.shape[-2:])
        
        # 特征融合
        fused = torch.cat([out1, out2, out3], dim=1)
        return self.fusion(fused)