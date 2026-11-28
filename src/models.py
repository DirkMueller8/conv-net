"""Two models to compare.

SignNet  : a compact CNN built from scratch, to see what convolutions learn.
ResNet-18: an ImageNet-pretrained network fine-tuned on traffic signs (transfer learning).
"""
import torch.nn as nn
from torchvision import models

from config import NUM_CLASSES


class ConvBlock(nn.Sequential):
    """Two 3x3 convolutions (+BatchNorm, ReLU), then 2x2 max-pool halves the resolution."""

    def __init__(self, c_in, c_out, p_drop):
        super().__init__(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(p_drop),
        )


class SignNet(nn.Module):
    """48x48x3 -> 24x24x32 -> 12x12x64 -> 6x6x128 -> 256 -> 43 classes."""

    def __init__(self, num_classes=NUM_CLASSES, img_size=48):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 32, 0.1),     # edges, colours
            ConvBlock(32, 64, 0.1),    # corners, curves, rims
            ConvBlock(64, 128, 0.2),   # digits, pictograms, shapes
        )
        side = img_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * side * side, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_resnet18(num_classes=NUM_CLASSES, pretrained=True):
    m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    # Our images are only 48 px. Removing the first max-pool keeps more spatial detail
    # (final feature map 3x3 instead of 2x2). The pretrained weights are unaffected.
    m.maxpool = nn.Identity()
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def build_model(name: str, img_size=48, pretrained=True):
    if name == "signnet":
        return SignNet(img_size=img_size)
    if name == "resnet18":
        return build_resnet18(pretrained=pretrained)
    raise ValueError(f"unknown model {name!r}")


def gradcam_layer(model, name: str):
    """The last convolutional stage, which is what Grad-CAM looks at."""
    return model.features[-1] if name == "signnet" else model.layer4[-1]


def load_checkpoint(path, device="cuda"):
    """Rebuild a trained model from a checkpoint written by train.py. Returns (model, ckpt)."""
    import torch
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["img_size"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
