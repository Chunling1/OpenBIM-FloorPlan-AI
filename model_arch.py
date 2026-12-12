"""Inference-only U-Net definitions for the v1.5 model manifest."""
import segmentation_models_pytorch as smp
import torch
from torch import nn


class FloorNet(smp.Unet):
    def __init__(self, spec):
        super().__init__(encoder_name=spec["encoder"], encoder_weights=None, classes=4)
        if spec["thresholds"]:
            self.aux_head = nn.Sequential(
                nn.Conv2d(19, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.Conv2d(32, 32, 3, padding=1), nn.GroupNorm(8, 32), nn.ReLU(),
                nn.Conv2d(32, 2, 1),
            )

    def forward(self, image):
        decoded = self.decoder(self.encoder(image))
        logits = self.segmentation_head(decoded)
        if hasattr(self, "aux_head"):
            aux = self.aux_head(torch.cat((decoded, image), dim=1))
            return torch.cat((logits, aux), dim=1)
        return logits


def load_legacy(path):
    import numpy as np
    with torch.serialization.safe_globals([
        (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        np.dtype, np.dtypes.Float64DType, np.dtypes.Float32DType,
    ]):
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    return state.get("model_state_dict", state)


def load_net(spec, path):
    from safetensors.torch import load_file
    net = FloorNet(spec)
    net.load_state_dict(load_file(str(path)) if path.suffix == ".safetensors" else load_legacy(path))
    return net.eval()
