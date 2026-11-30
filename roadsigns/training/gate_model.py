"""The binary "is there a road sign in this frame?" gate (PyTorch definition, used for training and export).

Deployment I/O: input is RGB float32 in [0, 1], NCHW, shape ``(1, 3, H, W)`` with ``(W, H) = checkpoint["input_wh"]``
(the whole frame resized, no crop). Output is the probability ``(1, 1)``. ImageNet mean/std normalisation is part of
the model, so the app does not have to implement it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

ARCHITECTURES = {
    "mobilenet_v3_small": torchvision.models.mobilenet_v3_small,
    "mobilenet_v3_large": torchvision.models.mobilenet_v3_large,
    "mobilenet_v2": torchvision.models.mobilenet_v2,
}


class GateNet(nn.Module):
    """ImageNet-pretrained MobileNet whose classifier is replaced by a single logit."""

    def __init__(self, arch: str = "mobilenet_v3_small", pretrained: bool = True):
        super().__init__()
        net = ARCHITECTURES[arch](weights="DEFAULT" if pretrained else None)
        net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, 1)
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x``: RGB in [0, 1] -> logit."""
        return self.net((x - self.mean) / self.std)


class GateExport(nn.Module):
    """Export wrapper that outputs a probability instead of a logit."""

    def __init__(self, gate: GateNet):
        super().__init__()
        self.gate = gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(x))


def load_gate(path, device: str | torch.device = "cpu") -> tuple[GateNet, dict]:
    """Load a gate checkpoint. Returns ``(model in eval mode, checkpoint dict)``."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    gate = GateNet(checkpoint["arch"], pretrained=False)
    gate.load_state_dict(checkpoint["state_dict"])
    return gate.to(device).eval(), checkpoint
