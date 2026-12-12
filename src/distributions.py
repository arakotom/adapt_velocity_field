"""Target distributions for the Gaussian Circle benchmark suite (Spec Section 2.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class GaussianMixtureDistribution:
    """Isotropic Gaussian mixture used for Experiments A, B, C, and D (Spec §2.4).

    The first two coordinates carry the 2D Gaussian circle (and optional satellite ring).
    When ``dim > 2`` (Experiment D), coordinates ``2..dim-1`` are independent
    ``N(0, extra_dim_std^2)``.
    """

    name: str
    dim: int
    centers: Tensor  # [K, dim]
    weights: Tensor  # [K], sums to 1
    sigma_mode: float
    extra_dim_std: float | None
    satellite_indices: tuple[int, ...]

    @property
    def num_modes(self) -> int:
        """Total number of Gaussian components."""
        return int(self.centers.shape[0])

    @property
    def has_satellite(self) -> bool:
        """Whether this benchmark includes a distant satellite cluster (Exp C)."""
        return len(self.satellite_indices) > 0

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. samples from the Gaussian mixture (Spec §2.4)."""
        weights_cpu = self.weights.to(dtype=torch.float64)
        mode_ids = torch.multinomial(
            weights_cpu,
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        centers = self.centers.to(device=device, dtype=dtype)[mode_ids.to(device=device)]

        # Generate standard normal noise on the target device (or CPU if generator is CPU).
        gen_device = generator.device if generator is not None else torch.device(device)
        noise = torch.randn(
            (num_samples, self.dim),
            generator=generator,
            device=gen_device,
            dtype=dtype,
        ).to(device=device)

        scales = torch.full((self.dim,), self.sigma_mode, device=device, dtype=dtype)
        if self.dim > 2 and self.extra_dim_std is not None:
            scales[2:] = self.extra_dim_std
        return centers + noise * scales

    def nearest_mode(self, samples: Tensor) -> tuple[Tensor, Tensor]:
        """Assign each sample to its nearest mode center in the 2D circle plane.

        Returns:
            mode_indices: ``[N]`` integer mode assignments in ``0..K-1``.
            distances_2d: ``[N]`` Euclidean distance to the nearest mode in ``(x_1, x_2)``.
        """
        centers_2d = self.centers[:, :2].to(device=samples.device, dtype=samples.dtype)
        samples_2d = samples[:, :2]
        dists = torch.linalg.vector_norm(
            samples_2d[:, None, :] - centers_2d[None, :, :],
            dim=-1,
        )
        distances_2d, mode_indices = torch.min(dists, dim=-1)
        return mode_indices, distances_2d


def _circle_centers_2d(
    num_modes: int,
    radius: float,
    center: list[float],
) -> list[list[float]]:
    """Return evenly spaced 2D centers on a circle of given radius and center."""
    cx, cy = float(center[0]), float(center[1])
    coords: list[list[float]] = []
    for k in range(num_modes):
        angle = 2.0 * math.pi * k / num_modes
        coords.append([cx + radius * math.cos(angle), cy + radius * math.sin(angle)])
    return coords


def build_distribution(dist_cfg: dict[str, Any]) -> GaussianMixtureDistribution:
    """Construct a benchmark distribution from its JSON config block (Spec §2.4)."""
    dim = int(dist_cfg["dim"])
    num_modes = int(dist_cfg["num_modes"])
    radius = float(dist_cfg["radius"])
    sigma_mode = float(dist_cfg["sigma_mode"])
    center = list(dist_cfg["center"])
    satellite_cfg = dist_cfg.get("satellite")
    extra_dim_std = dist_cfg.get("extra_dim_std")
    if extra_dim_std is not None:
        extra_dim_std = float(extra_dim_std)

    main_centers_2d = _circle_centers_2d(num_modes, radius, center)

    if satellite_cfg is None:
        all_centers_2d = main_centers_2d
        weights_list = [1.0 / num_modes] * num_modes
        satellite_indices: tuple[int, ...] = ()
    else:
        sat_weight = float(satellite_cfg["weight"])
        sat_num_modes = int(satellite_cfg["num_modes"])
        sat_radius = float(satellite_cfg["radius"])
        sat_center = list(satellite_cfg["center"])
        sat_centers_2d = _circle_centers_2d(sat_num_modes, sat_radius, sat_center)

        all_centers_2d = main_centers_2d + sat_centers_2d
        main_weight = 1.0 - sat_weight
        weights_list = (
            [main_weight / num_modes] * num_modes
            + [sat_weight / sat_num_modes] * sat_num_modes
        )
        satellite_indices = tuple(range(num_modes, num_modes + sat_num_modes))

    centers = torch.zeros((len(all_centers_2d), dim), dtype=torch.float32)
    centers[:, :2] = torch.tensor(all_centers_2d, dtype=torch.float32)
    weights = torch.tensor(weights_list, dtype=torch.float32)

    return GaussianMixtureDistribution(
        name=str(dist_cfg["name"]),
        dim=dim,
        centers=centers,
        weights=weights,
        sigma_mode=sigma_mode,
        extra_dim_std=extra_dim_std,
        satellite_indices=satellite_indices,
    )
