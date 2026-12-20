"""Target distributions for the Gaussian Circle benchmark suite (Spec Section 2.4)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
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


def build_distribution(
    dist_cfg: dict[str, Any],
) -> (
    GaussianMixtureDistribution
    | EmpiricalPCADistribution
    | FFHQALAEDistribution
    | AlanineDipeptideDistribution
):
    """Construct a benchmark distribution from its JSON config block (Spec §2.4)."""
    dist_type = dist_cfg.get("type")
    if dist_type == "empirical_pca":
        return EmpiricalPCADistribution(
            name=str(dist_cfg["name"]),
            data_path=Path(str(dist_cfg["data_path"])),
            class_weights=dist_cfg.get("class_weights"),
            minority_classes=dist_cfg.get("minority_classes"),
        )
    if dist_type == "ffhq_alae":
        return FFHQALAEDistribution(
            name=str(dist_cfg["name"]),
            data_path=Path(str(dist_cfg["data_path"])),
            class_weights=dist_cfg.get("class_weights"),
            minority_classes=dist_cfg.get("minority_classes"),
        )
    if dist_type == "aldp":
        return AlanineDipeptideDistribution(
            name=str(dist_cfg["name"]),
            data_path=Path(str(dist_cfg["data_path"])),
            class_weights=dist_cfg.get("class_weights"),
            minority_classes=dist_cfg.get("minority_classes"),
        )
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


class _PCADigitClassifier(nn.Module):
    """Frozen MLP digit classifier matching ``experiments/prepare_mnist_pca.py``."""

    def __init__(self, in_dim: int = 64, num_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class EmpiricalPCADistribution:
    """Empirical distribution in PCA latent space (e.g., 64D MNIST PCA) with optional class imbalance.

    Implements the same sampling and mode-assignment interface as ``GaussianMixtureDistribution``
    so calibration, training, and evaluation pipelines work identically.
    """

    is_empirical: bool = True

    def __init__(
        self,
        name: str,
        data_path: Path,
        class_weights: list[float] | None = None,
        minority_classes: list[int] | None = None,
    ) -> None:
        if not data_path.exists():
            raise FileNotFoundError(
                f"PCA dataset bundle not found at {data_path}. "
                f"Run `python experiments/prepare_mnist_pca.py --download` first."
            )
        bundle = torch.load(data_path, map_location="cpu", weights_only=False)
        self.name = name
        self.data_path = data_path
        self.dim = int(bundle["pca_dim"])
        self.pca_mean: Tensor = bundle["pca_mean"].to(dtype=torch.float32)
        self.pca_components: Tensor = bundle["pca_components"].to(dtype=torch.float32)
        self.train_z: Tensor = bundle["train_z"].to(dtype=torch.float32)
        self.train_y: Tensor = bundle["train_y"].to(dtype=torch.long)
        self.test_z: Tensor = bundle["test_z"].to(dtype=torch.float32)
        self.test_y: Tensor = bundle["test_y"].to(dtype=torch.long)
        self.centers: Tensor = bundle["class_centers"].to(dtype=torch.float32)
        self.sigma_mode: float = float(bundle["sigma_mode"])
        self.extra_dim_std: float | None = None
        self.overall_var_per_dim: Tensor = bundle["overall_var_per_dim"].to(dtype=torch.float32)

        num_classes = int(self.centers.shape[0])
        if class_weights is None:
            w = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)
        else:
            w = torch.tensor(class_weights, dtype=torch.float32)
            w = w / w.sum()
        self.weights: Tensor = w
        self.satellite_indices: tuple[int, ...] = tuple(int(c) for c in (minority_classes or []))

        self._train_by_class: list[Tensor] = [
            self.train_z[self.train_y == c].contiguous() for c in range(num_classes)
        ]
        self._test_by_class: list[Tensor] = [
            self.test_z[self.test_y == c].contiguous() for c in range(num_classes)
        ]

        clf = _PCADigitClassifier(in_dim=self.dim, num_classes=num_classes)
        clf.load_state_dict(bundle["clf_state_dict"])
        clf.eval()
        for p in clf.parameters():
            p.requires_grad_(False)
        self._clf = clf

    @property
    def num_modes(self) -> int:
        return int(self.centers.shape[0])

    @property
    def has_satellite(self) -> bool:
        return len(self.satellite_indices) > 0

    def _sample_from_pools(
        self,
        pools: list[Tensor],
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        weights_cpu = self.weights.to(dtype=torch.float64)
        class_ids = torch.multinomial(
            weights_cpu,
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        out = torch.empty((num_samples, self.dim), dtype=torch.float32)
        for c, pool in enumerate(pools):
            mask = class_ids == c
            cnt = int(mask.sum().item())
            if cnt > 0:
                idx = torch.randint(0, pool.shape[0], (cnt,), generator=generator)
                out[mask] = pool[idx]
        return out.to(device=device, dtype=dtype)

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. samples from the training split respecting class weights."""
        return self._sample_from_pools(
            self._train_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    def sample_eval(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. samples from the held-out test split respecting class weights."""
        return self._sample_from_pools(
            self._test_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def nearest_mode(self, samples: Tensor) -> tuple[Tensor, Tensor]:
        """Classify 64D samples using the frozen digit classifier and return distance to centroid."""
        x_cpu = samples.detach().to(device="cpu", dtype=torch.float32)
        logits = self._clf(x_cpu)
        pred_ids = logits.argmax(dim=1)
        assigned_centers = self.centers[pred_ids]
        dists = torch.linalg.vector_norm(x_cpu - assigned_centers, dim=-1)
        return pred_ids.to(device=samples.device), dists.to(device=samples.device, dtype=samples.dtype)

    def decode_images(self, z: Tensor) -> Tensor:
        """Reconstruct ``[N, 28, 28]`` images in ``[0, 1]`` from 64D PCA coordinates."""
        z_cpu = z.detach().to(device="cpu", dtype=torch.float32)
        imgs = (z_cpu @ self.pca_components + self.pca_mean).clamp(0.0, 1.0)
        return imgs.reshape(-1, 28, 28)


class FFHQALAEDistribution:
    """Empirical distribution in 512D FFHQ-ALAE latent space with optional demographic imbalance.

    Loads the single-file bundle created by ``experiments/ffhq_alae/prepare_ffhq_alae.py``
    (default ``data/ffhq_alae512.pt``) and implements the same sampling and mode-assignment
    interface as ``GaussianMixtureDistribution`` and ``EmpiricalPCADistribution``.
    """

    is_empirical: bool = True

    def __init__(
        self,
        name: str,
        data_path: Path,
        class_weights: list[float] | None = None,
        minority_classes: list[int] | None = None,
    ) -> None:
        if not data_path.exists():
            raise FileNotFoundError(
                f"FFHQ-ALAE dataset bundle not found at {data_path}. "
                f"Run `python experiments/ffhq_alae/prepare_ffhq_alae.py --data-dir ffhq_data` first."
            )
        bundle = torch.load(data_path, map_location="cpu", weights_only=False)
        self.name = name
        self.data_path = data_path
        self.dim = int(bundle["dim"])
        self.class_names: tuple[str, ...] = tuple(str(c) for c in bundle["class_names"])
        self.standardize: bool = bool(bundle.get("standardize", False))
        self.mean: Tensor = bundle["mean"].to(dtype=torch.float32)
        self.std: Tensor = bundle["std"].to(dtype=torch.float32)
        self.train_z: Tensor = bundle["train_z"].to(dtype=torch.float32)
        self.train_y: Tensor = bundle["train_y"].to(dtype=torch.long)
        self.test_z: Tensor = bundle["test_z"].to(dtype=torch.float32)
        self.test_y: Tensor = bundle["test_y"].to(dtype=torch.long)
        self.centers: Tensor = bundle["class_centers"].to(dtype=torch.float32)
        self.sigma_mode: float = float(bundle["sigma_mode"])
        self.extra_dim_std: float | None = None
        self.overall_var_per_dim: Tensor = bundle["overall_var_per_dim"].to(dtype=torch.float32)

        num_classes = int(self.centers.shape[0])
        if class_weights is None:
            w = torch.full((num_classes,), 1.0 / num_classes, dtype=torch.float32)
        else:
            if len(class_weights) != num_classes:
                raise ValueError(
                    f"class_weights length ({len(class_weights)}) != num_classes ({num_classes})"
                )
            w = torch.tensor(class_weights, dtype=torch.float32)
            w = w / w.sum()
        self.weights: Tensor = w
        self.satellite_indices: tuple[int, ...] = tuple(int(c) for c in (minority_classes or []))

        self._train_by_class: list[Tensor] = [
            self.train_z[self.train_y == c].contiguous() for c in range(num_classes)
        ]
        self._test_by_class: list[Tensor] = [
            self.test_z[self.test_y == c].contiguous() for c in range(num_classes)
        ]

        clf = _PCADigitClassifier(in_dim=self.dim, num_classes=num_classes)
        clf.load_state_dict(bundle["clf_state_dict"])
        clf.eval()
        for p in clf.parameters():
            p.requires_grad_(False)
        self._clf = clf

    @property
    def num_modes(self) -> int:
        return int(self.centers.shape[0])

    @property
    def has_satellite(self) -> bool:
        return len(self.satellite_indices) > 0

    def _sample_from_pools(
        self,
        pools: list[Tensor],
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        weights_cpu = self.weights.to(dtype=torch.float64)
        class_ids = torch.multinomial(
            weights_cpu,
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        out = torch.empty((num_samples, self.dim), dtype=torch.float32)
        for c, pool in enumerate(pools):
            mask = class_ids == c
            cnt = int(mask.sum().item())
            if cnt > 0:
                idx = torch.randint(0, pool.shape[0], (cnt,), generator=generator)
                out[mask] = pool[idx]
        return out.to(device=device, dtype=dtype)

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. 512D latents from the training split respecting demographic class weights."""
        return self._sample_from_pools(
            self._train_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    def sample_eval(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. 512D latents from the held-out test split respecting demographic class weights."""
        return self._sample_from_pools(
            self._test_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def nearest_mode(self, samples: Tensor) -> tuple[Tensor, Tensor]:
        """Classify 512D samples via the frozen demographic classifier and return distance to centroid."""
        x_cpu = samples.detach().to(device="cpu", dtype=torch.float32)
        logits = self._clf(x_cpu)
        pred_ids = logits.argmax(dim=1)
        assigned_centers = self.centers[pred_ids]
        dists = torch.linalg.vector_norm(x_cpu - assigned_centers, dim=-1)
        return pred_ids.to(device=samples.device), dists.to(device=samples.device, dtype=samples.dtype)

    def unstandardize(self, z: Tensor) -> Tensor:
        """Return raw ALAE latents (undoes standardization if the bundle was standardized)."""
        if not self.standardize:
            return z
        return z * self.std.to(device=z.device, dtype=z.dtype) + self.mean.to(
            device=z.device, dtype=z.dtype
        )


def _torch_dihedral(coords: Tensor, atoms: tuple[int, int, int, int]) -> Tensor:
    """Compute signed IUPAC dihedral angle in ``[-pi, pi]`` from ``[N, 10, 3]`` coordinates."""
    p0 = coords[:, atoms[0], :]
    p1 = coords[:, atoms[1], :]
    p2 = coords[:, atoms[2], :]
    p3 = coords[:, atoms[3], :]

    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2

    b1_unit = b1 / torch.linalg.vector_norm(b1, dim=-1, keepdim=True).clamp_min(1e-12)
    v = b0 - (b0 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit
    w = b2 - (b2 * b1_unit).sum(dim=-1, keepdim=True) * b1_unit

    x = (v * w).sum(dim=-1)
    y = (torch.cross(b1_unit, v, dim=-1) * w).sum(dim=-1)
    return -torch.atan2(y, x)


class AlanineDipeptideDistribution:
    """Empirical 24D gauge-fixed heavy-atom Boltzmann distribution for Alanine Dipeptide (ALDP).

    Loads ``data/aldp_24d.pt`` created by ``experiments/aldp/prepare_aldp.py``.
    By default (``class_weights=None``) draws directly from the natural Boltzmann MD equilibrium
    where the positive-phi metastable basin (index 2, ``C7ax / alpha_L``) has ~1.5-3% natural mass.
    """

    is_empirical: bool = True

    def __init__(
        self,
        name: str,
        data_path: Path,
        class_weights: list[float] | None = None,
        minority_classes: list[int] | None = None,
    ) -> None:
        if not data_path.exists():
            raise FileNotFoundError(
                f"Alanine Dipeptide bundle not found at {data_path}. "
                f"Run `python experiments/aldp/prepare_aldp.py --data-dir data/aldp_raw` first."
            )
        bundle = torch.load(data_path, map_location="cpu", weights_only=False)
        self.name = name
        self.data_path = data_path
        self.dim = int(bundle["dim"])
        self.active_indices: tuple[int, ...] = tuple(int(i) for i in bundle["active_indices"])
        self._active_idx_t = torch.tensor(self.active_indices, dtype=torch.long)
        self.basin_names: tuple[str, ...] = tuple(str(b) for b in bundle["basin_names"])
        self.phi_atoms: tuple[int, int, int, int] = tuple(int(i) for i in bundle["phi_atoms"])  # type: ignore[assignment]
        self.psi_atoms: tuple[int, int, int, int] = tuple(int(i) for i in bundle["psi_atoms"])  # type: ignore[assignment]
        self.covalent_bonds: tuple[tuple[int, int], ...] = tuple(
            (int(a), int(b)) for a, b in bundle["covalent_bonds"]
        )
        self.ref_bond_lengths: Tensor = bundle["ref_bond_lengths"].to(dtype=torch.float32)

        self.train_z: Tensor = bundle["train_z"].to(dtype=torch.float32)
        self.train_y: Tensor = bundle["train_y"].to(dtype=torch.long)
        self.test_z: Tensor = bundle["test_z"].to(dtype=torch.float32)
        self.test_y: Tensor = bundle["test_y"].to(dtype=torch.long)
        self.centers: Tensor = bundle["class_centers"].to(dtype=torch.float32)
        self.sigma_mode: float = float(bundle["sigma_mode"])
        self.extra_dim_std: float | None = None
        self.overall_var_per_dim: Tensor = bundle["overall_var_per_dim"].to(dtype=torch.float32)

        num_basins = int(self.centers.shape[0])
        self._use_natural = class_weights is None
        if class_weights is None:
            w = bundle["natural_weights"].to(dtype=torch.float32)
            w = w / w.sum()
        else:
            w = torch.tensor(class_weights, dtype=torch.float32)
            w = w / w.sum()
        self.weights: Tensor = w
        self.satellite_indices: tuple[int, ...] = (
            tuple(int(c) for c in minority_classes) if minority_classes is not None else (2,)
        )

        self._train_by_class: list[Tensor] = [
            self.train_z[self.train_y == c].contiguous() for c in range(num_basins)
        ]
        self._test_by_class: list[Tensor] = [
            self.test_z[self.test_y == c].contiguous() for c in range(num_basins)
        ]

    @property
    def num_modes(self) -> int:
        return int(self.centers.shape[0])

    @property
    def has_satellite(self) -> bool:
        return len(self.satellite_indices) > 0

    def _sample_from_split(
        self,
        all_z: Tensor,
        pools: list[Tensor],
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        if self._use_natural:
            idx = torch.randint(0, all_z.shape[0], (num_samples,), generator=generator)
            return all_z[idx].to(device=device, dtype=dtype)
        weights_cpu = self.weights.to(dtype=torch.float64)
        class_ids = torch.multinomial(
            weights_cpu,
            num_samples=num_samples,
            replacement=True,
            generator=generator,
        )
        out = torch.empty((num_samples, self.dim), dtype=torch.float32)
        for c, pool in enumerate(pools):
            mask = class_ids == c
            cnt = int(mask.sum().item())
            if cnt > 0:
                idx = torch.randint(0, pool.shape[0], (cnt,), generator=generator)
                out[mask] = pool[idx]
        return out.to(device=device, dtype=dtype)

    def sample(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. conformations from the MD training trajectories."""
        return self._sample_from_split(
            self.train_z,
            self._train_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    def sample_eval(
        self,
        num_samples: int,
        *,
        generator: torch.Generator | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> Tensor:
        """Draw i.i.d. conformations from the independent held-out MD test trajectory."""
        return self._sample_from_split(
            self.test_z,
            self._test_by_class,
            num_samples,
            generator=generator,
            device=device,
            dtype=dtype,
        )

    def reconstruct_coords(self, z: Tensor) -> Tensor:
        """Losslessly reconstruct ``[N, 10, 3]`` heavy-atom coordinates from ``[N, 24]`` DOFs."""
        z_cpu = z.detach().to(device="cpu", dtype=torch.float32)
        flat = torch.zeros((z_cpu.shape[0], 30), dtype=torch.float32)
        flat[:, self._active_idx_t] = z_cpu
        return flat.reshape(-1, 10, 3)

    @torch.no_grad()
    def compute_dihedrals(self, z: Tensor) -> tuple[Tensor, Tensor]:
        """Compute exact backbone Ramachandran ``(phi, psi)`` angles in ``[-pi, pi]``."""
        coords = self.reconstruct_coords(z)
        phi = _torch_dihedral(coords, self.phi_atoms)
        psi = _torch_dihedral(coords, self.psi_atoms)
        return phi, psi

    @torch.no_grad()
    def compute_bond_mae(self, z: Tensor) -> float:
        """Mean absolute covalent bond-length error (Angstroms) vs. reference MD means."""
        coords = self.reconstruct_coords(z)
        errs = []
        for (a, b), ref_len in zip(self.covalent_bonds, self.ref_bond_lengths.tolist()):
            d = torch.linalg.vector_norm(coords[:, a, :] - coords[:, b, :], dim=-1)
            errs.append(float((d - ref_len).abs().mean().item()))
        return float(sum(errs) / len(errs))

    @torch.no_grad()
    def nearest_mode(self, samples: Tensor) -> tuple[Tensor, Tensor]:
        """Assign each conformation to its exact physical Ramachandran basin."""
        x_cpu = samples.detach().to(device="cpu", dtype=torch.float32)
        phi, psi = self.compute_dihedrals(x_cpu)
        pred_ids = torch.zeros(x_cpu.shape[0], dtype=torch.long)
        alpha_r = (phi <= 0.0) & (psi > -1.8) & (psi <= 0.8)
        rare_pos = phi > 0.0
        pred_ids[alpha_r] = 1
        pred_ids[rare_pos] = 2
        assigned_centers = self.centers[pred_ids]
        dists = torch.linalg.vector_norm(x_cpu - assigned_centers, dim=-1)
        return pred_ids.to(device=samples.device), dists.to(device=samples.device, dtype=samples.dtype)
