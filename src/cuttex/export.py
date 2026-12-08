"""Checkpoint normalization, SHA-256 verification, and atomic export helpers."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .codec import read_header

TRANSIENT_BUFFERS = frozenset(
    {
        "_dummy",
        "_error_accumulator",
        "_hit_accumulator",
        "_contrib_accumulator",
        "_scale_mass",
        "_scale_sq_dist",
        "_cut_generation",
        "_kernel_uid",
        "_kernel_parent",
    }
)


def export_clean_state_dict(model) -> dict[str, torch.Tensor]:
    """Extract a clean CPU inference & codec state dictionary from a trained CutTex model."""
    clean = {}
    for key, tensor in model.state_dict().items():
        if key in TRANSIENT_BUFFERS:
            continue
        out_key = key.replace("_HeatKernelTexture__mesh.", "mesh.")
        clean[out_key] = tensor.detach().cpu().clone()
    return clean


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)


def check_hash(path, expected):
    if sha256(path) != expected:
        raise ValueError(f"Hash mismatch: {path}")


def publish(candidate, target):
    os.link(candidate, target)
    Path(candidate).unlink()


def check_texture_format(blob, expected):
    header = read_header(blob)
    if header["format"] != expected:
        raise ValueError("Texture format/cut parameterization disagrees with the manifest")
    return header


def finite_maxdiff(reference, predicted):
    if (
        reference.shape != predicted.shape
        or not reference.size
        or not all(np.isfinite(array).all() for array in (reference, predicted))
    ):
        raise ValueError("Invalid or non-finite fixed-candidate colours")
    return float(np.abs(reference.astype(np.float64) - predicted).max())


def apply_selection(state, indices):
    ids = torch.as_tensor(indices, dtype=torch.long, device="cpu")
    mask = state["_cut_enabled"]
    if ids.ndim != 1 or len(ids.unique()) != len(ids):
        raise ValueError("Cut indices must be a unique vector")
    if len(ids) and (int(ids.min()) < 0 or int(ids.max()) >= len(mask) or not bool(mask[ids].all())):
        raise ValueError("Selection contains an out-of-range or disabled cut")
    pruned = dict(state)
    pruned["_cut_enabled"] = mask.clone()
    pruned["_cut_enabled"][ids] = False
    return pruned


def compare_rgb(reference, updated, ground_truth):
    arrays = (reference, updated, ground_truth)
    if reference.shape != updated.shape or reference.shape != ground_truth.shape or not all(
        np.isfinite(array).all() for array in arrays
    ):
        raise ValueError("Invalid reference, decoded or GT colours")
    difference = np.abs(reference.astype(np.float64) - updated).max(-1)
    mse_reference = float(np.square(reference.astype(np.float64) - ground_truth).mean())
    mse_updated = float(np.square(updated.astype(np.float64) - ground_truth).mean())
    if mse_reference:
        change = 100 * (mse_updated / mse_reference - 1)
    else:
        change = 0.0 if mse_updated == 0 else float("inf")
    return {
        "mse_reference": mse_reference,
        "mse_updated": mse_updated,
        "mse_change_pct": change,
        "maxabs_rgb": float(difference.max()),
        "fraction_over_1_255": float((difference > 1 / 255).mean()),
    }
