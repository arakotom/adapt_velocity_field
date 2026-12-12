"""One-step residual MLP generator and EMA wrapper (Spec §2.3)."""

from __future__ import annotations

import copy

import torch
from torch import Tensor, nn


class ResidualBlock(nn.Module):
    """Pre-norm SiLU residual MLP block (Spec §2.3)."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, width)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(width, width)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        h = self.act(self.fc1(h))
        h = self.fc2(h)
        return x + h


class ResidualMLPGenerator(nn.Module):
    """One-step pushforward generator ``f_theta: R^m -> R^d`` (Spec §1.2, §2.3).

    Architecture: input projection, ``num_blocks`` (default 4) residual blocks of
    ``width`` (default 256) with LayerNorm and SiLU, final LayerNorm, and linear head.
    """

    def __init__(
        self,
        noise_dim: int,
        data_dim: int,
        num_blocks: int = 4,
        width: int = 256,
    ) -> None:
        super().__init__()
        self.noise_dim = int(noise_dim)
        self.data_dim = int(data_dim)
        self.in_proj = nn.Linear(self.noise_dim, int(width))
        self.blocks = nn.ModuleList([ResidualBlock(int(width)) for _ in range(int(num_blocks))])
        self.out_norm = nn.LayerNorm(int(width))
        self.out_proj = nn.Linear(int(width), self.data_dim)

    def forward(self, eps: Tensor) -> Tensor:
        """Map Gaussian noise ``eps`` of shape ``[N, noise_dim]`` to samples ``[N, data_dim]``."""
        h = self.in_proj(eps)
        for block in self.blocks:
            h = block(h)
        return self.out_proj(self.out_norm(h))


class EMAGenerator:
    """Exponential moving average copy of the generator used for evaluation (Spec §2.3)."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        self.decay = float(decay)
        self.model = copy.deepcopy(model)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update EMA weights: ``theta_ema <- decay * theta_ema + (1 - decay) * theta``."""
        for ema_p, p in zip(self.model.parameters(), model.parameters()):
            ema_p.lerp_(p.detach(), 1.0 - self.decay)
        for ema_b, b in zip(self.model.buffers(), model.buffers()):
            ema_b.copy_(b.detach())

    def state_dict(self) -> dict[str, Tensor]:
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict[str, Tensor]) -> None:
        self.model.load_state_dict(state_dict)
