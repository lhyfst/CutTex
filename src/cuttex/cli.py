#!/usr/bin/env python3
"""One-click HKTex & CutTex fitting, ablations, and side-by-side comparison."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

# Avoid OpenMP/BLAS spinlock contention during sparse LBO eigendecomposition on many-core hosts
for _thr_var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_thr_var, "8")

REPO_ROOT = Path(__file__).resolve().parents[2]


def main(default_method: str = "both"):
    desc = (
        "Train CutTex on a 3D mesh from a UV texture or multi-view observations."
        if default_method == "cuttex"
        else "Fit CutTex and baseline HKTex on a 3D mesh and render side-by-side results."
    )
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument(
        "--mesh-path",
        type=Path,
        default=REPO_ROOT / "examples" / "cylinder_test_palette" / "cylinder_test_palette.obj",
        help="Input 3D mesh (.obj/.glb/.ply). Defaults to bundled cylinder_test_palette.obj.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (defaults to outputs/<mesh_name>_<task>).",
    )
    parser.add_argument(
        "--task",
        choices=("uv", "multiview"),
        default="uv",
        help="Fitting mode: 'uv' (UV texture fitting, default) or 'multiview' (multi-view camera fitting).",
    )
    parser.add_argument(
        "--method",
        choices=("both", "cuttex", "hktex"),
        default=default_method,
        help=f"Model to run: 'cuttex', 'hktex', or side-by-side 'both' (default: {default_method!r}).",
    )
    parser.add_argument(
        "--ablation",
        choices=("full", "rgb_blend", "cut_lines", "virtual_heights"),
        default=None,
        help="CutTex ablation mode (default: 'full' or YAML config).",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config override.")
    parser.add_argument(
        "--gpu",
        type=str,
        default=None,
        help="GPU index to select via CUDA_VISIBLE_DEVICES (e.g., --gpu 0).",
    )
    parser.add_argument("--n-sources", type=int, default=None, help="Initial heat kernel count.")
    parser.add_argument("--max-kernels", type=int, default=None, help="Maximum kernel budget.")
    parser.add_argument("--iters", type=int, default=None, help="UV optimization iterations (default: 5000).")
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=None,
        help="UV warm-up steps before cut initialization (default: 400).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Multi-view training epochs (default: 60).",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Multi-view warm-up ray steps before cut initialization (default: 256).",
    )
    parser.add_argument(
        "--train-views",
        type=int,
        default=None,
        help="Multi-view camera batch size (default: 16).",
    )
    parser.add_argument("--eval-views", type=int, default=4, help="Multi-view held-out test views.")
    parser.add_argument("--resolution", type=int, default=256, help="Multi-view image resolution (H=W).")
    parser.add_argument("--atlas-res", type=int, default=512, help="UV comparison atlas resolution.")
    parser.add_argument(
        "--power",
        type=int,
        default=None,
        help="Heat kernel concentration power p (default: from config or 1).",
    )
    parser.add_argument(
        "--revoke-cuts-tol",
        type=float,
        default=None,
        help="Optional end-only UCB cut revocation tolerance for UV export (e.g., 0.001).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--show", action="store_true", help="Display comparison figure window if GUI available.")
    parser.add_argument("--keep-cache", action="store_true", help="Keep precomputed eigenbasis cache in output-dir.")
    parser.add_argument(
        "--hktex-root",
        type=Path,
        default=None,
        help="Optional external HKTex checkout (default: external/hktex or HKTEX_ROOT).",
    )
    parser.add_argument(
        "overrides",
        nargs="*",
        metavar="KEY=VALUE",
        help="Optional OmegaConf dot-notation config overrides (e.g., trainer.model.n_sources=2000 optim.iters=10000).",
    )
    args = parser.parse_args()

    for item in args.overrides:
        if "=" not in item or item.startswith("-"):
            parser.error(f"Invalid config override {item!r}; expected KEY=VALUE dot notation.")

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    out_dir = (
        args.output_dir
        if args.output_dir is not None
        else REPO_ROOT / "outputs" / f"{args.mesh_path.stem}_{args.task}"
    )

    # Bind conda libstdc++ via FAISS and delay heavy CUDA imports until after --gpu is applied.
    try:
        import faiss  # noqa: F401
    except ImportError:
        pass

    from .trainers import (
        compare_multiview_fitting,
        compare_uv_fitting,
        fit_hktex_multiview,
        fit_hktex_uv_texture,
        fit_multiview_images,
        fit_uv_texture,
    )

    cli_overrides = list(args.overrides) if args.overrides else None

    if args.task == "uv":
        if args.method == "both":
            report = compare_uv_fitting(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                total_iters=args.iters,
                warmup_iters=args.warmup_iters,
                power=args.power,
                seed=args.seed,
                ablation=args.ablation,
                revoke_cuts_tol=args.revoke_cuts_tol,
                atlas_res=args.atlas_res,
                show=args.show,
                keep_eigen_cache=args.keep_cache,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )
        elif args.method == "cuttex":
            report = fit_uv_texture(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                total_iters=args.iters,
                warmup_iters=args.warmup_iters,
                power=args.power,
                seed=args.seed,
                ablation=args.ablation,
                revoke_cuts_tol=args.revoke_cuts_tol,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )
        else:
            report = fit_hktex_uv_texture(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                total_iters=args.iters,
                power=args.power,
                seed=args.seed,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )
    else:
        if args.method == "both":
            report = compare_multiview_fitting(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                epochs=args.epochs,
                warmup_steps=args.warmup_steps,
                n_train_views=args.train_views,
                n_eval_views=args.eval_views,
                img_resolution=args.resolution,
                power=args.power,
                seed=args.seed,
                ablation=args.ablation,
                show=args.show,
                keep_eigen_cache=args.keep_cache,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )
        elif args.method == "cuttex":
            report = fit_multiview_images(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                epochs=args.epochs,
                warmup_steps=args.warmup_steps,
                n_train_views=args.train_views,
                n_eval_views=args.eval_views,
                img_resolution=args.resolution,
                power=args.power,
                seed=args.seed,
                ablation=args.ablation,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )
        else:
            report = fit_hktex_multiview(
                mesh_path=args.mesh_path,
                output_dir=out_dir,
                config_path=args.config,
                n_sources=args.n_sources,
                max_kernels=args.max_kernels,
                epochs=args.epochs,
                warmup_steps=args.warmup_steps,
                n_train_views=args.train_views,
                n_eval_views=args.eval_views,
                img_resolution=args.resolution,
                power=args.power,
                seed=args.seed,
                hktex_root=args.hktex_root,
                cli_overrides=cli_overrides,
            )

    print("\n" + json.dumps(report, indent=2), flush=True)
    if isinstance(report, dict) and "figures" in report:
        print("\nSaved side-by-side comparison figures:", flush=True)
        for name, fig_path in report["figures"].items():
            print(f"  - {name}: {fig_path}", flush=True)


def main_train():
    """CLI entry point that trains CutTex (`--method cuttex`) by default."""
    main(default_method="cuttex")


if __name__ == "__main__":
    main()
