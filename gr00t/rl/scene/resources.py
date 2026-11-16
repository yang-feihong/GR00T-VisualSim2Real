"""Allocator handoff at scene-query acceleration-structure construction boundaries."""

import torch


def release_idle_torch_cache(device):
    """Let Warp use free PyTorch cache without releasing live scene tensors."""
    device = torch.device(device)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
