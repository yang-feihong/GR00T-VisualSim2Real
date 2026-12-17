"""Passive pick geometry/provenance fields; no controller or feedback law."""

import torch


class PickExecutionDiagnostics:
    """Passive compatibility/provenance fields; contains no control law."""
    def __init__(self, count, device):
        self.ground_z = torch.zeros(count, device=device)
        self.applied = torch.zeros_like(self.ground_z)
        self.peak = torch.zeros_like(self.ground_z)
        self.intended = torch.zeros(count, 3, device=device)
