"""U-Net baselines.

unet       the original encoder-decoder of Ronneberger et al. (2015), with padding and BatchNorm,
           trained from scratch. Four 2x poolings, channels 64 -> 1024.
unet_nods  the same topology without any downsampling: every level runs at full resolution with
           64 channels, and level i uses dilation 2^i so the receptive field matches unet's.
           Per-level compute equals unet's (area x4, channels^2 /4), so the two cost about the same.
unet_flat  no downsampling and no dilation: full resolution, receptive field 37 px. Shows what
           the context gained by downsampling is worth.
unet_r34   U-Net decoder on an ImageNet-pretrained ResNet-34 encoder
           (segmentation_models_pytorch), the usual strong baseline in building extraction.

Transformer models (segmentation_models_pytorch with timm encoders, all pretrained):
segformer_b2    SegFormer (Xie et al., 2021): MiT-B2 encoder, all-MLP decoder.
upernet_swin_t  UPerNet (Xiao et al., 2018) on a Swin-T encoder (Liu et al., 2021).
dpt_dinov2_b    DPT decoder (Ranftl et al., 2021) on a DINOv2 ViT-B with registers
                (Oquab et al., 2024; Darcet et al., 2024), self-supervised on LVD-142M. Patch
                embedding resampled from 14 to 16 px, so a 512 tile gives 32 x 32 tokens.
"""
import torch
import torch.nn as nn


def conv_block(cin, cout, dilation=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=dilation, dilation=dilation, bias=False),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    def __init__(self, in_ch=3, n_classes=1, base=64, depth=4, downsample=True, dilate=False):
        super().__init__()
        chs = [base * 2**i for i in range(depth + 1)] if downsample else [base] * (depth + 1)
        dil = [2**i if dilate else 1 for i in range(depth + 1)]
        self.downs = nn.ModuleList([conv_block(in_ch, chs[0], dil[0])])
        self.downs.extend(conv_block(chs[i], chs[i + 1], dil[i + 1]) for i in range(depth))
        self.pool = nn.MaxPool2d(2) if downsample else nn.Identity()
        if downsample:
            ups = (nn.ConvTranspose2d(chs[i + 1], chs[i], 2, stride=2) for i in reversed(range(depth)))
        else:
            ups = (nn.Conv2d(chs[i + 1], chs[i], 1) for i in reversed(range(depth)))
        self.ups = nn.ModuleList(ups)
        self.dec = nn.ModuleList(conv_block(chs[i] * 2, chs[i], dil[i]) for i in reversed(range(depth)))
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


CNN_ARCHS = ["unet_r34", "unet", "unet_nods", "unet_flat"]
TRANSFORMER_ARCHS = ["segformer_b2", "upernet_swin_t", "dpt_dinov2_b"]
ARCHS = CNN_ARCHS + TRANSFORMER_ARCHS


def build_model(arch, pretrained=True):
    """pretrained=False skips the weight download when a checkpoint is loaded right after."""
    w = "imagenet" if pretrained else None
    if arch == "unet":
        return UNet()
    if arch == "unet_nods":
        return UNet(downsample=False, dilate=True)
    if arch == "unet_flat":
        return UNet(downsample=False, dilate=False)
    if arch == "unet_r34":
        import segmentation_models_pytorch as smp
        return smp.Unet("resnet34", encoder_weights=w, in_channels=3, classes=1)
    if arch in TRANSFORMER_ARCHS:
        import segmentation_models_pytorch as smp
        if arch == "segformer_b2":
            return smp.Segformer("mit_b2", encoder_weights=w, classes=1)
        if arch == "upernet_swin_t":
            return smp.UPerNet("tu-swin_tiny_patch4_window7_224", encoder_weights=w, classes=1, img_size=512)
        if arch == "dpt_dinov2_b":
            # smp's DPT needs 16 px patches; timm resamples the 14 px patch embedding on load (FlexiViT)
            return smp.DPT("tu-vit_base_patch14_reg4_dinov2.lvd142m", encoder_weights=w, classes=1,
                           patch_size=16, img_size=512)
    raise ValueError(f"unknown arch {arch}")
