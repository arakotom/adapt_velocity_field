"""Data loader for FFHQ-ALAE 512D latents split into 6 demographic classes."""

import os
import numpy as np
import torch

FFHQ_CLASSES = [
    "male_children",
    "male_adult",
    "male_old",
    "female_children",
    "female_adult",
    "female_old",
]


def _class_mask(gender: np.ndarray, age: np.ndarray, cls_name: str) -> np.ndarray:
    age_1d = age.reshape(-1)
    g_str = np.char.lower(np.char.strip(gender.astype(str)))
    if cls_name == "all":
        return np.ones(len(age_1d), dtype=bool)
    sex, group = cls_name.split("_", 1)
    sex_mask = (g_str == sex)
    if group == "children":
        age_mask = (age_1d >= 0) & (age_1d <= 18)
    elif group == "adult":
        age_mask = (age_1d > 18) & (age_1d < 45)
    elif group == "old":
        age_mask = (age_1d >= 45)
    else:
        raise ValueError(f"Unknown FFHQ class: {cls_name}")
    return sex_mask & age_mask


def load_ffhq_class_latents(
    data_dir: str = "ffhq_data",
    cls_name: str = "male_adult",
    train_size: int = 60000,
    standardize: bool = False,
):
    """Load (train_latents, test_latents, mean, std) for a given FFHQ demographic class."""
    latents = np.load(os.path.join(data_dir, "latents.npy")).astype(np.float32)
    gender = np.load(os.path.join(data_dir, "gender.npy"))
    age = np.load(os.path.join(data_dir, "age.npy"))

    train_lat_all, test_lat_all = latents[:train_size], latents[train_size:]
    train_g, test_g = gender[:train_size], gender[train_size:]
    train_a, test_a = age[:train_size], age[train_size:]

    tr_mask = _class_mask(train_g, train_a, cls_name)
    te_mask = _class_mask(test_g, test_a, cls_name)

    tr = torch.from_numpy(train_lat_all[tr_mask].copy())
    te = torch.from_numpy(test_lat_all[te_mask].copy())

    mean = tr.mean(dim=0, keepdim=True)
    std = tr.std(dim=0, keepdim=True).clamp_min(1e-6)
    if standardize:
        tr = (tr - mean) / std
        te = (te - mean) / std
    return tr, te, mean, std
