"""U-Net baselines.

unet       the original encoder-decoder of Ronneberger et al. (2015), with padding and BatchNorm,
           trained from scratch.
unet_r34   U-Net decoder on an ImageNet-pretrained ResNet-34 encoder
           (segmentation_models_pytorch), the usual strong baseline in building extraction.
"""
import torch
import torch.nn as nn


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=1, base=64, depth=4):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)]
        self.downs = nn.ModuleList([conv_block(in_ch, chs[0])])
        self.downs.extend(conv_block(chs[i], chs[i + 1]) for i in range(depth))
        self.pool = nn.MaxPool2d(2)
        self.ups = nn.ModuleList(nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2)
                                 for i in reversed(range(depth)))
        self.dec = nn.ModuleList(conv_block(chs[i] * 2, chs[i]) for i in reversed(range(depth)))
        self.head = nn.Conv2d(chs[0], n_classes, 1)

    def forward(self, x):
        skips = []
        for i, down in enumerate(self.downs):
            x = down(x if i == 0 else self.pool(x))
            skips.append(x)
        skips.pop()
        for up, dec in zip(self.ups, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], dim=1))
        return self.head(x)


def build_model(arch):
    if arch == "unet":
        return UNet()
    if arch == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1)
    raise ValueError(f"unknown arch {arch}")
