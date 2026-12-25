"""Frozen DINOv2 ViT-S/14 patch feature extractor (no backbone fine-tuning)."""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch


class DinoV2PatchFeatureExtractor:
    """Extract L2-normalized spatial patch tokens from frozen DINOv2."""

    def __init__(
        self,
        model_name: str = "vit_small_patch14_dinov2.lvd142m",
        pad_to_size: int = 210,
        resize_to_size: int | None = 224,
        l2_normalize: bool = True,
        imagenet_mean: tuple[float, float, float] = (0.485, 0.456, 0.406),
        imagenet_std: tuple[float, float, float] = (0.229, 0.224, 0.225),
        device: str = "cpu",
    ) -> None:
        import timm
        import torch

        self.device = torch.device(device)
        self.resize_to_size = int(resize_to_size) if resize_to_size is not None else None
        self.pad_to_size = int(resize_to_size) if self.resize_to_size is not None else int(pad_to_size)
        self.l2_normalize = bool(l2_normalize)
        self.model = (
            timm.create_model(
                model_name,
                pretrained=True,
                num_classes=0,
                img_size=self.pad_to_size,
            )
            .eval()
            .to(self.device)
        )
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.mean = torch.tensor(imagenet_mean, device=self.device)[None, :, None, None]
        self.std = torch.tensor(imagenet_std, device=self.device)[None, :, None, None]
        self.out_channels = int(self.model.num_features)
        self.patch_size = 14
        self.grid_side = self.pad_to_size // self.patch_size

    def __call__(self, images_01: np.ndarray) -> torch.Tensor:
        import torch
        from torch.nn import functional as F

        with torch.inference_mode():
            x = torch.from_numpy(np.asarray(images_01, dtype=np.float32)).to(self.device)[:, None].repeat(1, 3, 1, 1)
            x = (x - self.mean) / self.std
            if self.resize_to_size is not None:
                x = F.interpolate(x, size=(self.resize_to_size, self.resize_to_size), mode="bilinear", align_corners=False)
            else:
                _, _, h, w = x.shape
                pad_h, pad_w = self.pad_to_size - h, self.pad_to_size - w
                if pad_h < 0 or pad_w < 0:
                    raise ValueError(f"Input {(h, w)} exceeds pad_to_size={self.pad_to_size}")
                if pad_h > 0 or pad_w > 0:
                    x = F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)

            use_amp = self.device.type == "cuda"
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                tokens = self.model.forward_features(x)
            tokens = tokens.float()
            n_spatial = self.grid_side * self.grid_side
            patch_tokens = tokens[:, -n_spatial:, :]
            if self.l2_normalize:
                patch_tokens = F.normalize(patch_tokens, p=2, dim=-1)
            b, _, c = patch_tokens.shape
            return patch_tokens.reshape(b, self.grid_side, self.grid_side, c).permute(0, 3, 1, 2).contiguous()
