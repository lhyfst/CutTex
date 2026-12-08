"""Geometric cut texture files.

CTXLEAN2 stores, for each enabled cut, the source-face angle, the signed
distance, and the log spatial sharpness. Lengths use the model mesh
coordinates. CTXLEAN1 affine files can be read; new writes use CTXLEAN2.
Decoding reuses the lean forward with scale 1 and does not clamp sharpness.
"""
import struct

import numpy as np
import torch

MAGIC = b"CTXLEAN2"
LEGACY_MAGIC = b"CTXLEAN1"
PER_KERNEL = (
    "_kernel_colours",
    "_angles",
    "_anisotropies",
    "_thresholds",
    "_sharpnesses",
)
PHI_SYNC_TOLERANCE = 1e-5


def _mesh_prefix(state):
    if "mesh.verts" in state and "mesh.faces" in state and "mesh.fnorms" in state:
        return "mesh."
    if (
        "_HeatKernelTexture__mesh.verts" in state
        and "_HeatKernelTexture__mesh.faces" in state
        and "_HeatKernelTexture__mesh.fnorms" in state
    ):
        return "_HeatKernelTexture__mesh."
    raise KeyError("State must contain mesh.verts, mesh.faces, and mesh.fnorms")


def format_info(magic=MAGIC):
    if magic not in (MAGIC, LEGACY_MAGIC):
        raise ValueError("Unknown lean texture format")
    geometric = magic == MAGIC
    return {
        "magic": magic.decode("ascii"),
        "version": 2 if geometric else 1,
        "cut_parameterization": "geometric" if geometric else "affine",
        "cut_fields": (
            ["phi", "signed_distance", "log_spatial_sharpness"]
            if geometric
            else ["u", "v", "b"]
        ),
        "cut_units": (
            ["radians", "model_mesh_length", "log_inverse_model_mesh_length"]
            if geometric
            else ["inverse_model_mesh_length", "inverse_model_mesh_length", "dimensionless"]
        ),
        "frame": "source-face fnorm; e1 = projected first edge; e2 = N cross e1",
        "angle_convention": (
            "atan2(n dot e2, n dot e1), [-pi, pi], modulo 2pi, points toward removed side"
            if geometric
            else None
        ),
        "cut_dtype": "float32",
        "header_bytes": 20,
        "cut_record_bytes": 12,
    }


def read_header(blob):
    if len(blob) < 20:
        raise ValueError("Invalid or truncated lean header")
    info = format_info(blob[:8])
    count, cuts, power = struct.unpack("<iii", blob[8:20])
    if count <= 0 or not 0 <= cuts <= count or power <= 0:
        raise ValueError("Invalid kernel/cut counts or power")
    if len(blob) != 20 + 4 * (11 * count + 3 * cuts):
        raise ValueError(f"Invalid {info['magic']} payload length")
    return {"N": count, "C": cuts, "power": power, "format": info}


def frames(state):
    prefix = _mesh_prefix(state)
    verts = state[prefix + "verts"].double()
    faces = state[prefix + "faces"].long()
    face_ids = state["_kernel_face_ids"].long()
    triangles = verts[faces[face_ids]]
    normal = state[prefix + "fnorms"].double()[face_ids]
    normal = normal / normal.norm(dim=1, keepdim=True).clamp(min=1e-30)
    edge = triangles[:, 1] - triangles[:, 0]
    axis_1 = edge - (edge * normal).sum(1, keepdim=True) * normal
    axis_1 = axis_1 / axis_1.norm(dim=1, keepdim=True).clamp(min=1e-30)
    axis_2 = torch.linalg.cross(normal, axis_1)
    return axis_1, axis_2, normal


def checked_frames(state, enabled):
    axis_1, axis_2, normal = frames(state)
    axes = (axis_1, axis_2, normal)
    if any(
        not torch.isfinite(axis[enabled]).all() or (axis[enabled].norm(dim=1) < 1e-10).any()
        for axis in axes
    ):
        raise ValueError("Enabled cut has a degenerate source-face frame")
    return axis_1, axis_2, normal


def check_angle_sync(state, normal, axis_1, axis_2, enabled):
    keys = ("_cut_angles", "_cut_angle_face_ids")
    if not any(key in state for key in keys):
        return {"checked": False, "maxabs_normal": None}
    if any(
        key not in state
        or tuple(state[key].shape) != tuple(enabled.shape)
        or not torch.isfinite(state[key]).all()
        for key in keys
    ):
        raise ValueError("Incomplete or invalid stored angle")
    if not torch.equal(state[keys[1]][enabled], state["_kernel_face_ids"][enabled]):
        raise ValueError("Stored angle face differs from the current kernel face")
    phi = state[keys[0]][enabled].double()
    expected = phi.cos()[:, None] * axis_1[enabled] + phi.sin()[:, None] * axis_2[enabled]
    error = float((normal[enabled] - expected).abs().max()) if len(phi) else 0.0
    if not np.isfinite(error) or error > PHI_SYNC_TOLERANCE:
        raise ValueError(f"Stored angle and tangent direction are not synchronized: {error}")
    return {"checked": True, "maxabs_normal": error, "tolerance": PHI_SYNC_TOLERANCE}


def barycentric(state):
    prefix = _mesh_prefix(state)
    verts = state[prefix + "verts"].double()
    faces = state[prefix + "faces"].long()
    triangles = verts[faces[state["_kernel_face_ids"].long()]]
    points = state["_kernel_locations"].double()

    def area(a, b, c):
        return torch.linalg.cross(b - a, c - a, dim=-1).norm(dim=-1)

    weights = torch.stack(
        [
            area(points, triangles[:, 1], triangles[:, 2]),
            area(triangles[:, 0], points, triangles[:, 2]),
            area(triangles[:, 0], triangles[:, 1], points),
        ],
        1,
    )
    return weights / weights.sum(1, keepdim=True)


@torch.no_grad()
def encode(state, power):
    state = {key: value.detach().cpu() for key, value in state.items()}
    prefix = _mesh_prefix(state)
    enabled = state["_cut_enabled"].bool()
    count = len(enabled)
    cuts = int(enabled.sum())
    if enabled.ndim != 1 or count <= 0 or not isinstance(power, int) or power <= 0:
        raise ValueError("Invalid kernel counts or power")
    shapes = {
        key: (count,)
        for key in PER_KERNEL[1:]
        + ("_height_logits", "_cut_scales", "_cut_offsets", "_cut_log_sharpnesses", "_kernel_face_ids")
    }
    shapes.update(_kernel_colours=(count, 3), _kernel_locations=(count, 3), _cut_directions=(count, 3))
    for key, shape in shapes.items():
        if tuple(state[key].shape) != shape or not torch.isfinite(state[key].float()).all():
            raise ValueError(f"Invalid shape or non-finite values: {key}")
    face_ids = state["_kernel_face_ids"]
    face_count = len(state[prefix + "faces"])
    if (face_ids != face_ids.long()).any() or (face_ids < 0).any() or (face_ids >= face_count).any():
        raise ValueError("Invalid face ids")
    if (state["_cut_scales"] <= 0).any():
        raise ValueError("Cut scales must be positive")
    order = torch.cat([torch.nonzero(enabled).flatten(), torch.nonzero(~enabled).flatten()])
    axis_1, axis_2, normal = checked_frames(state, enabled)
    direction = state["_cut_directions"].double()
    tangent = direction - (direction * normal).sum(1, keepdim=True) * normal
    if (tangent[enabled].norm(dim=1) < 1e-10).any():
        raise ValueError("Enabled cut has a degenerate tangent direction")
    unit = tangent / tangent.norm(dim=1, keepdim=True).clamp(min=1e-10)
    sync = check_angle_sync(state, unit, axis_1, axis_2, enabled)
    scale = state["_cut_scales"].double()
    phi = torch.atan2((unit * axis_2).sum(1), (unit * axis_1).sum(1))
    signed_distance = state["_cut_offsets"].double() * scale
    log_spatial_sharpness = state["_cut_log_sharpnesses"].double() - scale.log()
    geometry = torch.stack([phi, signed_distance, log_spatial_sharpness], 1)
    if not torch.isfinite(geometry[enabled].float()).all() or not torch.isfinite(barycentric(state).float()).all():
        raise ValueError("Cut geometry or barycentric positions cannot be stored as FP32")
    spatial_sharpness = geometry[enabled, 2].float().exp()
    if not torch.isfinite(spatial_sharpness).all() or (spatial_sharpness <= 0).any():
        raise ValueError("Spatial sharpness cannot be represented by the FP32 runtime")
    parts = [MAGIC, struct.pack("<iii", count, cuts, power)]
    for key in PER_KERNEL:
        parts.append(state[key][order].float().numpy().tobytes())
    parts.append(barycentric(state)[order][:, :2].float().numpy().tobytes())
    parts.append(state["_kernel_face_ids"][order].int().numpy().tobytes())
    parts.append(state["_height_logits"][order].float().numpy().tobytes())
    parts.append(geometry[order[:cuts]].float().numpy().tobytes())
    blob = b"".join(parts)
    info = {
        "N": count,
        "C": cuts,
        "floats": count * 10 + 3 * cuts,
        "ints": count,
        "format": format_info(),
        "angle_sync": sync,
    }
    return blob, info


def decode(blob, mesh_state):
    header = read_header(blob)
    count, cuts, power = header["N"], header["C"], header["power"]
    prefix = _mesh_prefix(mesh_state)
    offset = 20

    def take(size, dtype, shape):
        nonlocal offset
        array = np.frombuffer(blob, dtype=dtype, count=size, offset=offset).reshape(shape).copy()
        offset += array.nbytes
        return torch.from_numpy(array)

    state = {"_kernel_colours": take(3 * count, np.float32, (count, 3))}
    for key in PER_KERNEL[1:]:
        state[key] = take(count, np.float32, (count,))
    bary_2 = take(2 * count, np.float32, (count, 2)).double()
    face_ids = take(count, np.int32, (count,)).long()
    state["_height_logits"] = take(count, np.float32, (count,))
    stored = take(3 * cuts, np.float32, (cuts, 3)).double()
    if offset != len(blob):
        raise ValueError("Texture payload was not fully consumed")
    verts = mesh_state[prefix + "verts"].double()
    faces = mesh_state[prefix + "faces"].long()
    if (face_ids < 0).any() or (face_ids >= len(faces)).any():
        raise ValueError("Texture refers to an invalid mesh face")
    if not all(torch.isfinite(value).all() for value in (*state.values(), bary_2, stored)):
        raise ValueError("Non-finite texture parameters")
    bary = torch.cat([bary_2, 1 - bary_2.sum(1, keepdim=True)], 1)
    state["_kernel_locations"] = (bary[:, :, None] * verts[faces[face_ids]]).sum(1).float()
    state["_kernel_face_ids"] = face_ids
    framed = {
        "mesh.verts": mesh_state[prefix + "verts"],
        "mesh.faces": mesh_state[prefix + "faces"],
        "mesh.fnorms": mesh_state[prefix + "fnorms"],
        "_kernel_face_ids": face_ids,
    }
    state["_cut_enabled"] = torch.arange(count) < cuts
    axis_1, axis_2, _ = checked_frames(framed, state["_cut_enabled"])
    direction = torch.zeros(count, 3, dtype=torch.float64)
    direction[:, 0] = 1
    state["_cut_scales"] = torch.ones(count)
    state["_cut_log_sharpnesses"] = torch.full((count,), float(np.log(16)))
    state["_cut_offsets"] = torch.ones(count)
    if blob[:8] == MAGIC:
        phi, signed_distance, log_spatial_sharpness = stored.unbind(1)
        direction[:cuts] = phi.cos()[:, None] * axis_1[:cuts] + phi.sin()[:, None] * axis_2[:cuts]
        state["_cut_offsets"][:cuts] = signed_distance.float()
        state["_cut_log_sharpnesses"][:cuts] = log_spatial_sharpness.float()
    else:
        if (stored[:, :2].norm(dim=1) == 0).any():
            raise ValueError("Degenerate legacy affine cut coefficients")
        affine = stored[:, :1] * axis_1[:cuts] + stored[:, 1:2] * axis_2[:cuts]
        scale = affine.norm(dim=1)
        direction[:cuts] = affine / scale[:, None].clamp(min=1e-30)
        state["_cut_log_sharpnesses"][:cuts] = scale.clamp(min=1e-30).log().float()
        state["_cut_offsets"][:cuts] = (stored[:, 2] / scale.clamp(min=1e-30)).float()
    state["_cut_directions"] = direction.float()
    state["_mean_colour"] = torch.zeros(1, 3)
    spatial_sharpness = state["_cut_log_sharpnesses"].exp()
    finite = all(torch.isfinite(value).all() for value in state.values())
    if not finite or not torch.isfinite(spatial_sharpness).all() or (spatial_sharpness <= 0).any():
        raise ValueError("Decoded parameters are not representable by the FP32 runtime")
    for suffix in ("verts", "faces", "fnorms", "vnorms"):
        if prefix + suffix in mesh_state:
            state["mesh." + suffix] = mesh_state[prefix + suffix]
    return state, power
