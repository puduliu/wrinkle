import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data
import torch

class conv_block(nn.Module):
    """
    Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(conv_block, self).__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True))

    def forward(self, x):
        x = self.conv(x)
        return x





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
        print("---------------------------g1.shape = ", g1.shape)
        x1 = self.W_x(x)
        print("---------------------------x1.shape = ", x1.shape)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        out = x * psi
        return out

class up_conv(nn.Module):
    """
    Up Convolution Block
    """

    def __init__(self, in_ch, out_ch):
        super(up_conv, self).__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2),
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=True),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.up(x)
        return x

class AttU_Net(nn.Module):
    """
    Attention Unet implementation
    Paper: https://arxiv.org/abs/1804.03999
    """

    def __init__(self, n_channels=3, n_classes=1):
        super(AttU_Net, self).__init__()

        n1 = 64
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]

        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(n_channels, filters[0])
        self.Conv2 = conv_block(filters[0], filters[1])
        self.Conv3 = conv_block(filters[1], filters[2])
        self.Conv4 = conv_block(filters[2], filters[3])
        self.Conv5 = conv_block(filters[3], filters[4])

        self.Up5 = up_conv(filters[4], filters[3])
        self.Att5 = Attention_block(F_g=filters[3], F_l=filters[3], F_int=filters[2])
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Up_conv2 = conv_block(filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], n_classes, kernel_size=1, stride=1, padding=0)

        # self.active = torch.nn.Sigmoid()

    def forward(self, x):
        e1 = self.Conv1(x)
        print(f'e1.shape----{e1.shape}')
        e2 = self.Maxpool1(e1)
        e2 = self.Conv2(e2)
        print(f'e2.shape----{e2.shape}')
        e3 = self.Maxpool2(e2)
        e3 = self.Conv3(e3)
        print(f'e3.shape----{e3.shape}')
        e4 = self.Maxpool3(e3)
        e4 = self.Conv4(e4)
        print(f'e4.shape----{e4.shape}')
        e5 = self.Maxpool4(e4)
        e5 = self.Conv5(e5)
        print(f'e5.shape----{e5.shape}')


        d5 = self.Up5(e5)
        print(f'd5.shape1----{d5.shape}')

        x4 = self.Att5(g=d5, x=e4)
        print(f'x4 = self.Att5(g=d5, x=e4)----x4.shape:{x4.shape}----d5.shape:{d5.shape}----e4.shape:{e4.shape}')

        d5 = torch.cat((x4, d5), dim=1)
        print(f'd5 = torch.cat((x4, d5)----{d5.shape}')
        d5 = self.Up_conv5(d5)
        print(f'd5.shape2----{d5.shape}')

        # d5 = self.Up5(e5)
        # print(f'd5.shape1----{d5.shape}')

        # d5 = torch.cat((e4, d5), dim=1)
        # print(f'torch.cat((e4, d5)----{d5.shape}')
        # d5 = self.Up_conv5(d5)
        # print(f'd5.shape2----{d5.shape}')





        d4 = self.Up4(d5)
        print(f'd4.shape1----{d4.shape}')
        d4 = torch.cat((e3, d4), dim=1)
        d4 = self.Up_conv4(d4)
        print(f'd4.shape2----{d4.shape}')

        d3 = self.Up3(d4)
        print(f'd3.shape1----{d3.shape}')
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)
        print(f'd3.shape2----{d3.shape}')

        d2 = self.Up2(d3)
        print(f'd2.shape1----{d2.shape}')
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)
        print(f'd2.shape2----{d2.shape}')

        out = self.Conv(d2)
        print(f'out.shape----{out.shape}')

        return out


class Multi_Scale_Attention_block(nn.Module):
    """
    Attention Block
    """

    def __init__(self, F_g, F_l, F_int):
        super(Multi_Scale_Attention_block, self).__init__()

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
        # 多尺度卷积
        self.scale1 = nn.Conv2d(F_int, F_int, kernel_size=3, stride=1, padding=1)
        self.scale2 = nn.Conv2d(F_int, F_int, kernel_size=5, stride=1, padding=2)
        self.scale3 = nn.Conv2d(F_int, F_int, kernel_size=7, stride=1, padding=3)

    def forward(self, g, x):
        print("-------------------------------x.shape = ", x.shape)
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi1 = self.scale1(psi)
        print("-------------------------------psi1.shape = ", psi1.shape)
        psi2 = self.scale2(psi)
        print("-------------------------------psi2.shape = ", psi2.shape)
        psi3 = self.scale3(psi)
        print("-------------------------------psi3.shape = ", psi3.shape)

        # 合并多尺度注意力图
        psi = (psi1 + psi2 + psi3) / 3
        print("-------------------------------psi devide3.shape = ", psi.shape)
        psi = self.psi(psi)
        print("-------------------------------psi devide3.shape = ", psi.shape)
        out = x * psi
        return out


class AttU_Net_ZL(nn.Module):
    """
    Attention Unet implementation
    Paper: https://arxiv.org/abs/1804.03999
    """

    def __init__(self, n_channels=3, n_classes=1):
        super(AttU_Net_ZL, self).__init__()

        n1 = 64
        filters = [n1, n1 * 2, n1 * 4, n1 * 8, n1 * 16]

        self.Maxpool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.Maxpool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.Conv1 = conv_block(n_channels, filters[0])
        self.Conv2 = conv_block(filters[0], filters[1])
        self.Conv3 = conv_block(filters[1], filters[2])
        self.Conv4 = conv_block(filters[2], filters[3])
        self.Conv5 = conv_block(filters[3], filters[4])

        self.Up5 = up_conv(filters[4], filters[3])
        self.Att5 = Attention_block(F_g=filters[3], F_l=filters[3], F_int=filters[2]) # 512 , 512 , 256
        self.Up_conv5 = conv_block(filters[4], filters[3])

        self.Up4 = up_conv(filters[3], filters[2])
        self.Att4 = Attention_block(F_g=filters[2], F_l=filters[2], F_int=filters[1]) # 256 , 256 , 128
        self.Att4_multi = Multi_Scale_Attention_block(F_g=filters[2], F_l=filters[2], F_int=filters[1])  # 256 , 256 , 128
        print("---------------filters[2] = ",filters[2] ,"----filters[1] = ", filters[1])
        self.Up_conv4 = conv_block(filters[3], filters[2])

        self.Up3 = up_conv(filters[2], filters[1])
        self.Att3 = Attention_block(F_g=filters[1], F_l=filters[1], F_int=filters[0]) # 128 , 128 , 64
        self.Up_conv3 = conv_block(filters[2], filters[1])

        self.Up2 = up_conv(filters[1], filters[0])
        self.Att2 = Attention_block(F_g=filters[0], F_l=filters[0], F_int=32) # 64 , 64 , 32
        self.Up_conv2 = conv_block(filters[1], filters[0])

        self.Conv = nn.Conv2d(filters[0], n_classes, kernel_size=1, stride=1, padding=0)

        # self.active = torch.nn.Sigmoid()

    def forward(self, x):
        e1 = self.Conv1(x)
        print(f'e1.shape----{e1.shape}')
        e2 = self.Maxpool1(e1)
        e2 = self.Conv2(e2)
        print(f'e2.shape----{e2.shape}')
        e3 = self.Maxpool2(e2)
        e3 = self.Conv3(e3)
        print(f'e3.shape----{e3.shape}')
        e4 = self.Maxpool3(e3)
        e4 = self.Conv4(e4)
        print(f'e4.shape----{e4.shape}')


        d4 = self.Up4(e4)
        print(f'd4.shape1----{d4.shape}')

        # x3 = self.Att4(g=d4, x=e3)
        x3 = self.Att4_multi(g=d4, x=e3)

        print(f'x3 = self.Att4(g=d4, x=e3)----x3.shape:{x3.shape}----d5.shape:{d4.shape}----e4.shape:{e3.shape}')
        d4 = torch.cat((x3, d4), dim=1)
        d4 = self.Up_conv4(d4)
        print(f'd4.shape2----{d4.shape}')

        d3 = self.Up3(d4)
        print(f'd3.shape1----{d3.shape}')
        d3 = torch.cat((e2, d3), dim=1)
        d3 = self.Up_conv3(d3)
        print(f'd3.shape2----{d3.shape}')

        d2 = self.Up2(d3)
        print(f'd2.shape1----{d2.shape}')
        d2 = torch.cat((e1, d2), dim=1)
        d2 = self.Up_conv2(d2)
        print(f'd2.shape2----{d2.shape}')

        out = self.Conv(d2)
        print(f'out.shape----{out.shape}')

        return out