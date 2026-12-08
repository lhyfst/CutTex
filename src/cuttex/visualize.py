"""Side-by-side surface, 3D turntable, and zoomed-crop visualization for HKTex vs. CutTex."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import map_coordinates, uniform_filter


def _get_pyplot():
    import matplotlib

    if not os.environ.get("DISPLAY"):
        matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    return plt, patches


@torch.no_grad()
def evaluate_surface_rgb(
    trainer_proxy,
    face_ids: np.ndarray | torch.Tensor,
    barys: np.ndarray | torch.Tensor,
    batch_size: int = 4096,
) -> np.ndarray:
    """Evaluate a fitted HKTex or CutTex model at exact mesh surface (face_id, bary) queries."""
    model = trainer_proxy.model
    mesh = trainer_proxy.mesh
    eig = trainer_proxy.eigalbo_interp
    device = model.kernel_locations.device

    fids_np = np.asarray(face_ids, dtype=np.int64)
    barys_np = np.asarray(barys, dtype=np.float32)
    if len(fids_np) == 0:
        return np.zeros((0, 3), dtype=np.float32)

    trainer_proxy.prepare_knn()
    chunks = []
    try:
        for start in range(0, len(fids_np), batch_size):
            fi = torch.as_tensor(fids_np[start : start + batch_size], device=device, dtype=torch.long)
            bi = torch.as_tensor(barys_np[start : start + batch_size], device=device, dtype=torch.float32)
            info = model.prepare_points(mesh=mesh, eigalbo_interp=eig, face_ids=fi, barys=bi, pts=None)
            raw_rgb = model.diffuse_heat_kernels(eigalbo_interp=eig, pts_info=info)[0]
            rgb = model(raw_rgb).clamp(0.0, 1.0)
            chunks.append(rgb.detach().cpu().numpy())
    finally:
        trainer_proxy.reset_knn()
    return np.concatenate(chunks, axis=0).astype(np.float32)


def sample_gt_uv_rgb(tm, tex_img, face_ids: np.ndarray, barys: np.ndarray) -> np.ndarray:
    """Sample ground-truth bilinear RGB colors from the mesh's original UV coordinates."""
    uv_tri = np.asarray(tm.original_uv, dtype=np.float32)[np.asarray(tm.original_faces)[face_ids]]
    uv = np.mod((uv_tri * barys[..., None]).sum(axis=1), 1.0)
    tex_arr = np.asarray(tex_img.convert("RGB"), dtype=np.float32) / 255.0
    th, tw = tex_arr.shape[:2]
    px = uv[:, 0] * tw - 0.5
    py = (1.0 - uv[:, 1]) * th - 0.5
    return np.stack(
        [map_coordinates(tex_arr[..., c], [py, px], order=1, mode="wrap") for c in range(3)],
        axis=-1,
    ).clip(0.0, 1.0).astype(np.float32)


@torch.no_grad()
def build_uv_atlas_queries(
    tm,
    tex_img,
    atlas_res: int = 512,
    device: str | torch.device = "cuda",
    bg_color: float = 0.96,
) -> dict:
    """Rasterize mesh UV triangles onto an (H, W) UV grid for dense side-by-side texture maps."""
    uv_all = np.asarray(tm.original_uv, dtype=np.float32)
    faces_uv = np.asarray(tm.original_faces, dtype=np.int64)
    tri_uv = uv_all[faces_uv]
    tri_uv = tri_uv - np.floor(tri_uv.mean(axis=1, keepdims=True))

    # Map UV (u, v) to image (x, y) with v pointing up -> row 0 at v = 1
    tri_xy = np.empty_like(tri_uv)
    tri_xy[..., 0] = tri_uv[..., 0] * atlas_res
    tri_xy[..., 1] = (1.0 - tri_uv[..., 1]) * atlas_res

    tri_t = torch.as_tensor(tri_xy, device=device, dtype=torch.float32)
    tri_min = tri_t.min(dim=1).values
    tri_max = tri_t.max(dim=1).values

    valid_map = torch.zeros((atlas_res, atlas_res), device=device, dtype=torch.bool)
    fid_map = torch.zeros((atlas_res, atlas_res), device=device, dtype=torch.long)
    bary_map = torch.zeros((atlas_res, atlas_res, 3), device=device, dtype=torch.float32)

    tile = 32
    eps = 2e-4
    for y0 in range(0, atlas_res, tile):
        y1 = min(y0 + tile, atlas_res)
        for x0 in range(0, atlas_res, tile):
            x1 = min(x0 + tile, atlas_res)
            cand = torch.nonzero(
                (tri_max[:, 0] >= x0 - 0.5)
                & (tri_min[:, 0] <= x1 + 0.5)
                & (tri_max[:, 1] >= y0 - 0.5)
                & (tri_min[:, 1] <= y1 + 0.5),
                as_tuple=False,
            ).flatten()
            if cand.numel() == 0:
                continue

            th, tw = y1 - y0, x1 - x0
            ys = torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5
            xs = torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5
            gy, gx = torch.meshgrid(ys, xs, indexing="ij")
            pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # (P, 2)
            cur_valid = torch.zeros(pts.shape[0], device=device, dtype=torch.bool)
            cur_fid = torch.zeros(pts.shape[0], device=device, dtype=torch.long)
            cur_bary = torch.zeros((pts.shape[0], 3), device=device, dtype=torch.float32)

            for f_start in range(0, cand.numel(), 1024):
                fc = cand[f_start : f_start + 1024]
                t = tri_t[fc]  # (M, 3, 2)
                a, b, c = t[:, 0], t[:, 1], t[:, 2]
                v0 = b - a  # (M, 2)
                v1 = c - a  # (M, 2)
                denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                non_deg = denom.abs() > 1e-8
                if not bool(non_deg.any()):
                    continue
                fc = fc[non_deg]
                a = a[non_deg]
                v0 = v0[non_deg]
                v1 = v1[non_deg]
                inv_d = 1.0 / denom[non_deg]

                v2 = pts[:, None, :] - a[None, :, :]  # (P, M, 2)
                w1 = (v2[..., 0] * v1[None, :, 1] - v1[None, :, 0] * v2[..., 1]) * inv_d[None, :]
                w2 = (v0[None, :, 0] * v2[..., 1] - v2[..., 0] * v0[None, :, 1]) * inv_d[None, :]
                w0 = 1.0 - w1 - w2
                inside = (w0 >= -eps) & (w1 >= -eps) & (w2 >= -eps)
                has_hit, idx = inside.max(dim=1)
                if not bool(has_hit.any()):
                    continue

                b_sel = torch.stack(
                    [
                        w0.gather(1, idx[:, None]).squeeze(1),
                        w1.gather(1, idx[:, None]).squeeze(1),
                        w2.gather(1, idx[:, None]).squeeze(1),
                    ],
                    dim=-1,
                ).clamp(min=0.0)
                b_sel = b_sel / b_sel.sum(dim=-1, keepdim=True).clamp(min=1e-8)

                write = has_hit & (~cur_valid)
                if bool(write.any()):
                    cur_valid[write] = True
                    cur_fid[write] = fc[idx[write]]
                    cur_bary[write] = b_sel[write]

            if bool(cur_valid.any()):
                valid_map[y0:y1, x0:x1] = cur_valid.view(th, tw)
                fid_map[y0:y1, x0:x1] = cur_fid.view(th, tw)
                bary_map[y0:y1, x0:x1] = cur_bary.view(th, tw, 3)

    valid_np = valid_map.cpu().numpy()
    fids_valid = fid_map[valid_map].cpu().numpy()
    barys_valid = bary_map[valid_map].cpu().numpy()
    gt_valid = sample_gt_uv_rgb(tm, tex_img, fids_valid, barys_valid)

    gt_atlas = np.full((atlas_res, atlas_res, 3), bg_color, dtype=np.float32)
    gt_atlas[valid_np] = gt_valid
    return {
        "atlas_res": atlas_res,
        "bg_color": bg_color,
        "valid_mask": valid_np,
        "face_ids": fids_valid,
        "barys": barys_valid,
        "gt_atlas": gt_atlas,
    }


def scatter_uv_atlas(atlas_queries: dict, rgb_valid: np.ndarray) -> np.ndarray:
    """Assemble an (H, W, 3) UV atlas image from evaluated valid-pixel colors."""
    res = atlas_queries["atlas_res"]
    img = np.full((res, res, 3), atlas_queries["bg_color"], dtype=np.float32)
    img[atlas_queries["valid_mask"]] = np.clip(rgb_valid, 0.0, 1.0)
    return img


@torch.no_grad()
def build_3d_turntable_queries(
    mesh,
    azimuths_deg: tuple[float, ...] = (35.0, 165.0),
    elevation_deg: float = 16.0,
    fov_deg: float = 38.0,
    img_res: int = 384,
    ssaa: int = 2,
) -> list[dict]:
    """Perspective-correct GPU z-buffer rasterizer for 3D mesh turntable views."""
    device = mesh.verts.device
    verts = mesh.verts.float()
    faces = mesh.faces.long()
    fnorms = mesh.fnorms.float()

    vmin = verts.min(dim=0).values
    vmax = verts.max(dim=0).values
    center = 0.5 * (vmin + vmax)
    radius = float((verts - center).norm(dim=-1).max().clamp(min=1e-6))
    tan_half = float(np.tan(np.deg2rad(fov_deg * 0.5)))
    cam_dist = (radius / tan_half) * 1.32

    hi_res = img_res * ssaa
    views = []
    for az_deg in azimuths_deg:
        az = np.deg2rad(az_deg)
        el = np.deg2rad(elevation_deg)
        offset = torch.tensor(
            [np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)],
            device=device,
            dtype=torch.float32,
        )
        eye = center + cam_dist * offset
        fwd = (center - eye) / (center - eye).norm().clamp(min=1e-8)
        world_up = torch.tensor([0.0, 1.0, 0.0], device=device, dtype=torch.float32)
        if abs(float((fwd * world_up).sum())) > 0.98:
            world_up = torch.tensor([0.0, 0.0, 1.0], device=device, dtype=torch.float32)
        right = torch.cross(fwd, world_up, dim=0)
        right = right / right.norm().clamp(min=1e-8)
        cam_up = torch.cross(right, fwd, dim=0)

        rel = verts - eye[None, :]
        xc = rel @ right
        yc = rel @ cam_up
        zc = rel @ fwd

        tri_z = zc[faces]  # (F, 3)
        in_front = (tri_z > 1e-3).all(dim=1)
        valid_faces = torch.nonzero(in_front, as_tuple=False).flatten()

        ux = (0.5 + 0.5 * (xc / (zc.clamp(min=1e-4) * tan_half))) * hi_res
        uy = (0.5 - 0.5 * (yc / (zc.clamp(min=1e-4) * tan_half))) * hi_res
        scr_xy = torch.stack([ux, uy], dim=-1)

        tri_xy = scr_xy[faces[valid_faces]]  # (Fv, 3, 2)
        tri_zc = tri_z[valid_faces]  # (Fv, 3)
        tri_min = tri_xy.min(dim=1).values
        tri_max = tri_xy.max(dim=1).values

        zbuf = torch.full((hi_res, hi_res), float("inf"), device=device, dtype=torch.float32)
        fid_buf = torch.full((hi_res, hi_res), -1, device=device, dtype=torch.long)
        bary_buf = torch.zeros((hi_res, hi_res, 3), device=device, dtype=torch.float32)

        tile = 64
        for y0 in range(0, hi_res, tile):
            y1 = min(y0 + tile, hi_res)
            for x0 in range(0, hi_res, tile):
                x1 = min(x0 + tile, hi_res)
                cand = torch.nonzero(
                    (tri_max[:, 0] >= x0 - 0.5)
                    & (tri_min[:, 0] <= x1 + 0.5)
                    & (tri_max[:, 1] >= y0 - 0.5)
                    & (tri_min[:, 1] <= y1 + 0.5),
                    as_tuple=False,
                ).flatten()
                if cand.numel() == 0:
                    continue

                th, tw = y1 - y0, x1 - x0
                ys = torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5
                xs = torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5
                gy, gx = torch.meshgrid(ys, xs, indexing="ij")
                pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)

                cur_z = torch.full((pts.shape[0],), float("inf"), device=device, dtype=torch.float32)
                cur_fid = torch.full((pts.shape[0],), -1, device=device, dtype=torch.long)
                cur_bary = torch.zeros((pts.shape[0], 3), device=device, dtype=torch.float32)

                for f_start in range(0, cand.numel(), 1024):
                    fc = cand[f_start : f_start + 1024]
                    t = tri_xy[fc]
                    tz = tri_zc[fc]
                    a, b, c = t[:, 0], t[:, 1], t[:, 2]
                    v0 = b - a
                    v1 = c - a
                    denom = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
                    non_deg = denom.abs() > 1e-6
                    if not bool(non_deg.any()):
                        continue
                    fc = fc[non_deg]
                    a = a[non_deg]
                    v0 = v0[non_deg]
                    v1 = v1[non_deg]
                    tz = tz[non_deg]
                    inv_d = 1.0 / denom[non_deg]

                    v2 = pts[:, None, :] - a[None, :, :]
                    l1 = (v2[..., 0] * v1[None, :, 1] - v1[None, :, 0] * v2[..., 1]) * inv_d[None, :]
                    l2 = (v0[None, :, 0] * v2[..., 1] - v2[..., 0] * v0[None, :, 1]) * inv_d[None, :]
                    l0 = 1.0 - l1 - l2
                    inside = (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5)
                    if not bool(inside.any()):
                        continue

                    # Perspective-correct depth & 3D barycentrics
                    inv_z0 = l0 / tz[None, :, 0]
                    inv_z1 = l1 / tz[None, :, 1]
                    inv_z2 = l2 / tz[None, :, 2]
                    inv_z_sum = (inv_z0 + inv_z1 + inv_z2).clamp(min=1e-8)
                    z_hit = torch.where(inside, 1.0 / inv_z_sum, torch.full_like(inv_z_sum, float("inf")))
                    min_z, best_m = z_hit.min(dim=1)
                    closer = min_z < cur_z
                    if not bool(closer.any()):
                        continue

                    w0 = inv_z0.gather(1, best_m[:, None]).squeeze(1)
                    w1 = inv_z1.gather(1, best_m[:, None]).squeeze(1)
                    w2 = inv_z2.gather(1, best_m[:, None]).squeeze(1)
                    b3d = torch.stack([w0, w1, w2], dim=-1).clamp(min=0.0)
                    b3d = b3d / b3d.sum(dim=-1, keepdim=True).clamp(min=1e-8)

                    cur_z[closer] = min_z[closer]
                    cur_fid[closer] = valid_faces[fc[best_m[closer]]]
                    cur_bary[closer] = b3d[closer]

                if bool((cur_fid >= 0).any()):
                    zbuf[y0:y1, x0:x1] = cur_z.view(th, tw)
                    fid_buf[y0:y1, x0:x1] = cur_fid.view(th, tw)
                    bary_buf[y0:y1, x0:x1] = cur_bary.view(th, tw, 3)

        hit_mask = fid_buf >= 0
        fids_hit = fid_buf[hit_mask]
        barys_hit = bary_buf[hit_mask]
        # Gentle headlight shading so 3D form is readable without obscuring sharp albedo edges
        tri_verts = verts[faces[fids_hit]]
        pts_3d = (tri_verts * barys_hit[..., None]).sum(dim=1)
        view_dir = (eye[None, :] - pts_3d)
        view_dir = view_dir / view_dir.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        ndotv = (fnorms[fids_hit] * view_dir).sum(dim=-1).abs().clamp(0.0, 1.0)
        shade = (0.82 + 0.18 * ndotv).cpu().numpy()

        views.append(
            {
                "azimuth_deg": az_deg,
                "img_res": img_res,
                "ssaa": ssaa,
                "hit_mask": hit_mask.cpu().numpy(),
                "face_ids": fids_hit.cpu().numpy(),
                "barys": barys_hit.cpu().numpy(),
                "shade": shade,
            }
        )
    return views


def compose_3d_view(view_query: dict, albedo_hit: np.ndarray, bg_color: float = 1.0) -> np.ndarray:
    """Compose a 2x2 SSAA anti-aliased 3D surface view from evaluated hit-point albedo colors."""
    ssaa = view_query["ssaa"]
    res = view_query["img_res"]
    hi = res * ssaa
    canvas = np.full((hi, hi, 3), bg_color, dtype=np.float32)
    shaded = np.clip(albedo_hit * view_query["shade"][:, None], 0.0, 1.0)
    canvas[view_query["hit_mask"]] = shaded
    if ssaa > 1:
        canvas = canvas.reshape(res, ssaa, res, ssaa, 3).mean(axis=(1, 3))
    return np.clip(canvas, 0.0, 1.0)


def select_sharp_crop_boxes(
    gt_img: np.ndarray,
    valid_mask: np.ndarray | None = None,
    n_crops: int = 2,
    crop_frac: float = 0.22,
) -> list[tuple[int, int, int, int]]:
    """Automatically locate high-gradient sharp boundary regions (x0, y0, w, h) for zoomed crops."""
    h, w = gt_img.shape[:2]
    win = max(32, int(round(min(h, w) * crop_frac)))
    gx = np.linalg.norm(np.diff(gt_img, axis=1, prepend=gt_img[:, :1]), axis=-1)
    gy = np.linalg.norm(np.diff(gt_img, axis=0, prepend=gt_img[:1, :]), axis=-1)
    grad = gx + gy
    if valid_mask is not None:
        eroded = uniform_filter(valid_mask.astype(np.float32), size=7) > 0.99
        grad = grad * eroded
    score = uniform_filter(grad, size=win // 2)

    half = win // 2
    boxes: list[tuple[int, int, int, int]] = []
    work = score.copy()
    work[:half, :] = -1.0
    work[-half:, :] = -1.0
    work[:, :half] = -1.0
    work[:, -half:] = -1.0

    for _ in range(n_crops):
        idx = int(np.argmax(work))
        cy, cx = divmod(idx, w)
        if work[cy, cx] <= 0:
            cx, cy = w // 2, h // 2
        x0 = int(np.clip(cx - half, 0, w - win))
        y0 = int(np.clip(cy - half, 0, h - win))
        boxes.append((x0, y0, win, win))
        # Suppress overlapping neighborhood so the second crop highlights a distinct region
        sx0 = max(0, cx - int(win * 0.9))
        sx1 = min(w, cx + int(win * 0.9))
        sy0 = max(0, cy - int(win * 0.9))
        sy1 = min(h, cy + int(win * 0.9))
        work[sy0:sy1, sx0:sx1] = -1.0
    return boxes


def save_uv_comparison_figure(
    out_dir: str | Path,
    mesh_name: str,
    views_gt: list[np.ndarray],
    views_hk: list[np.ndarray],
    views_ct: list[np.ndarray],
    atlas_gt: np.ndarray,
    atlas_hk: np.ndarray,
    atlas_ct: np.ndarray,
    valid_mask: np.ndarray,
    hk_summary: dict,
    ct_summary: dict,
    show: bool = False,
) -> dict[str, str]:
    """Render and save side-by-side Ground Truth | HKTex | CutTex UV fitting comparison figures."""
    plt, patches = _get_pyplot()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    boxes = select_sharp_crop_boxes(atlas_gt, valid_mask=valid_mask, n_crops=2, crop_frac=0.22)
    box_colors = ["#E63946", "#1D8FE1"]

    hk_title = (
        f"HKTex\n"
        f"N={hk_summary['N']} | PSNR={hk_summary['surface_32k_psnr']:.2f} dB"
    )
    ct_kb = ct_summary["ctxlean_bytes"] / 1024.0
    ct_title = (
        f"CutTex (Ours)\n"
        f"N={ct_summary['N']} ({ct_kb:.1f} KB) | PSNR={ct_summary['surface_32k_psnr']:.2f} dB"
    )
    col_titles = [f"Ground Truth\n({mesh_name})", hk_title, ct_title]

    n_views = len(views_gt)
    n_rows = n_views + 1 + len(boxes)
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.4, 3.35 * n_rows), dpi=180)
    if n_rows == 1:
        axes = axes[None, :]

    row_labels = [f"3D View {i + 1}" for i in range(n_views)] + ["UV Texture"] + [
        f"Zoom {i + 1}" for i in range(len(boxes))
    ]

    for r in range(n_views):
        for c, img in enumerate((views_gt[r], views_hk[r], views_ct[r])):
            axes[r, c].imshow(img, interpolation="bilinear")

    uv_row = n_views
    for c, img in enumerate((atlas_gt, atlas_hk, atlas_ct)):
        axes[uv_row, c].imshow(img, interpolation="nearest")
        for (x0, y0, bw, bh), bcol in zip(boxes, box_colors):
            rect = patches.Rectangle(
                (x0, y0), bw, bh, linewidth=2.0, edgecolor=bcol, facecolor="none"
            )
            axes[uv_row, c].add_patch(rect)

    for b_idx, ((x0, y0, bw, bh), bcol) in enumerate(zip(boxes, box_colors)):
        r = uv_row + 1 + b_idx
        for c, img in enumerate((atlas_gt, atlas_hk, atlas_ct)):
            crop = img[y0 : y0 + bh, x0 : x0 + bw]
            axes[r, c].imshow(crop, interpolation="nearest")
            for spine in axes[r, c].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(bcol)
                spine.set_linewidth(2.4)

    for r in range(n_rows):
        for c in range(3):
            ax = axes[r, c]
            ax.set_xticks([])
            ax.set_yticks([])
            if r < uv_row + 1:
                for spine in ax.spines.values():
                    spine.set_visible(False)
            if r == 0:
                ax.set_title(col_titles[c], fontsize=11.5, fontweight="bold", pad=10)
            if c == 0:
                ax.set_ylabel(row_labels[r], fontsize=10.5, fontweight="bold", labelpad=8)

    fig.tight_layout(pad=1.0, h_pad=0.9, w_pad=0.8)
    hero_file = out_path / "comparison_fitting.png"
    fig.savefig(hero_file, dpi=180, bbox_inches="tight", facecolor="white")
    if show and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)

    # Also save a compact horizontal UV + Zoom strip for quick inspection
    fig_uv, axes_uv = plt.subplots(1 + len(boxes), 3, figsize=(11.0, 3.5 * (1 + len(boxes))), dpi=180)
    for c, img in enumerate((atlas_gt, atlas_hk, atlas_ct)):
        axes_uv[0, c].imshow(img, interpolation="nearest")
        axes_uv[0, c].set_title(col_titles[c], fontsize=11, fontweight="bold", pad=8)
        for (x0, y0, bw, bh), bcol in zip(boxes, box_colors):
            axes_uv[0, c].add_patch(
                patches.Rectangle((x0, y0), bw, bh, linewidth=2.0, edgecolor=bcol, facecolor="none")
            )
    for b_idx, ((x0, y0, bw, bh), bcol) in enumerate(zip(boxes, box_colors)):
        for c, img in enumerate((atlas_gt, atlas_hk, atlas_ct)):
            axes_uv[1 + b_idx, c].imshow(img[y0 : y0 + bh, x0 : x0 + bw], interpolation="nearest")
            for spine in axes_uv[1 + b_idx, c].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(bcol)
                spine.set_linewidth(2.4)
    for r in range(1 + len(boxes)):
        for c in range(3):
            axes_uv[r, c].set_xticks([])
            axes_uv[r, c].set_yticks([])
    fig_uv.tight_layout(pad=0.9)
    uv_file = out_path / "comparison_uv_atlas.png"
    fig_uv.savefig(uv_file, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig_uv)

    return {
        "comparison_fitting": str(hero_file),
        "comparison_uv_atlas": str(uv_file),
    }


def save_multiview_comparison_figure(
    out_dir: str | Path,
    mesh_name: str,
    gt_views: np.ndarray,
    hk_views: np.ndarray,
    ct_views: np.ndarray,
    hk_summary: dict,
    ct_summary: dict,
    show: bool = False,
) -> dict[str, str]:
    """Render and save side-by-side Ground Truth | HKTex | CutTex multi-view comparison figure."""
    plt, patches = _get_pyplot()
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    n_show = min(3, len(gt_views))
    boxes = select_sharp_crop_boxes(gt_views[0], valid_mask=None, n_crops=1, crop_frac=0.28)
    x0, y0, bw, bh = boxes[0]
    crop_color = "#E63946"

    hk_title = (
        f"HKTex\n"
        f"N={hk_summary['N']} | PSNR={hk_summary['test_psnr']:.2f} dB | SSIM={hk_summary['test_ssim']:.4f}"
    )
    ct_kb = ct_summary["ctxlean_bytes"] / 1024.0
    ct_title = (
        f"CutTex (Ours)\n"
        f"N={ct_summary['N']} ({ct_kb:.1f} KB) | PSNR={ct_summary['test_psnr']:.2f} dB | SSIM={ct_summary['test_ssim']:.4f}"
    )
    col_titles = [f"Ground Truth\n({mesh_name})", hk_title, ct_title]

    n_rows = n_show + 1
    fig, axes = plt.subplots(n_rows, 3, figsize=(11.4, 3.4 * n_rows), dpi=180)
    for r in range(n_show):
        for c, arr in enumerate((gt_views[r], hk_views[r], ct_views[r])):
            axes[r, c].imshow(np.clip(arr, 0.0, 1.0), interpolation="bilinear")
            if r == 0:
                axes[r, c].add_patch(
                    patches.Rectangle(
                        (x0, y0), bw, bh, linewidth=2.0, edgecolor=crop_color, facecolor="none"
                    )
                )
            for spine in axes[r, c].spines.values():
                spine.set_visible(False)
        axes[r, 0].set_ylabel(f"Test View {r + 1}", fontsize=10.5, fontweight="bold", labelpad=8)

    r_zoom = n_show
    for c, arr in enumerate((gt_views[0], hk_views[0], ct_views[0])):
        axes[r_zoom, c].imshow(np.clip(arr[y0 : y0 + bh, x0 : x0 + bw], 0.0, 1.0), interpolation="nearest")
        for spine in axes[r_zoom, c].spines.values():
            spine.set_visible(True)
            spine.set_edgecolor(crop_color)
            spine.set_linewidth(2.4)
    axes[r_zoom, 0].set_ylabel("View 1 Zoom", fontsize=10.5, fontweight="bold", labelpad=8)

    for r in range(n_rows):
        for c in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])
            if r == 0:
                axes[r, c].set_title(col_titles[c], fontsize=11, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.0, h_pad=0.9, w_pad=0.8)
    hero_file = out_path / "comparison_fitting.png"
    fig.savefig(hero_file, dpi=180, bbox_inches="tight", facecolor="white")
    if show and os.environ.get("DISPLAY"):
        plt.show()
    plt.close(fig)

    return {"comparison_fitting": str(hero_file)}
