#!/usr/bin/env python3
"""Validate the CutTex environment, GPU dependencies, and external HKTex checkout."""
from __future__ import annotations

import argparse
import importlib
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cuttex import HKTEX_PINNED_COMMIT as HKTEX_COMMIT  # noqa: E402

DEFAULT_DESTINATION = REPO_ROOT / "external" / "hktex"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate CutTex Python environment, GPU runtime, and external HKTex checkout."
    )
    parser.add_argument(
        "--with-hktex",
        action="store_true",
        help="Require the external HKTex checkout (external/hktex or HKTEX_ROOT) to be present.",
    )
    args = parser.parse_args()

    hktex_root = Path(os.environ.get("HKTEX_ROOT", DEFAULT_DESTINATION)).expanduser().resolve()
    checks: list[tuple[str, str, str]] = []

    for module_name in (
        # Load FAISS first so it binds conda's C++ runtime before PyTorch/SciPy.
        "faiss",
        "torch",
        "numpy",
        "scipy",
        "trimesh",
        "omegaconf",
        "matplotlib",
        "torchmetrics",
        "digeo",
        "mitsuba",
    ):
        try:
            importlib.import_module(module_name)
            checks.append(("OK", f"import {module_name}", "ok"))
        except Exception as exc:
            checks.append(("FAIL", f"import {module_name}", f"{type(exc).__name__}: {exc}"))

    try:
        import cuttex

        required_api = (
            "fit_uv_texture",
            "fit_multiview_images",
            "compare_uv_fitting",
            "compare_multiview_fitting",
            "encode",
            "decode",
        )
        missing = [name for name in required_api if not hasattr(cuttex, name)]
        checks.append(("OK", "CutTex package", str(Path(cuttex.__file__).resolve().parent)))
        checks.append(
            ("OK" if not missing else "FAIL", "CutTex public API", "ok" if not missing else f"missing {missing}")
        )
    except Exception as exc:
        checks.append(("FAIL", "CutTex package", f"{type(exc).__name__}: {exc}"))

    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        checks.append(("OK" if cuda_ok else "FAIL", "CUDA available", str(cuda_ok)))
    except Exception:
        pass

    if (hktex_root / "hktex").is_dir():
        revision = ""
        if (hktex_root / ".git").is_dir():
            try:
                revision = subprocess.run(
                    ["git", "rev-parse", "HEAD"],
                    cwd=hktex_root,
                    check=True,
                    text=True,
                    capture_output=True,
                ).stdout.strip()
            except Exception:
                revision = ""
        checks.append(("OK", "External HKTex checkout", str(hktex_root)))
        if revision:
            checks.append(
                (
                    "OK" if revision == HKTEX_COMMIT else "FAIL",
                    "External HKTex commit",
                    revision,
                )
            )
        else:
            checks.append(("INFO", "External HKTex commit", "not a git checkout (downloaded archive)"))
    elif args.with_hktex:
        checks.append(
            (
                "FAIL",
                "External HKTex checkout",
                f"not found at {hktex_root} (clone https://github.com/circle-group/hktex.git into external/hktex)",
            )
        )
    else:
        checks.append(
            (
                "INFO",
                "External HKTex checkout",
                "not yet cloned (clone https://github.com/circle-group/hktex.git into external/hktex before training)",
            )
        )

    width = max(len(name) for _, name, _ in checks)
    for status, name, detail in checks:
        print(f"[{status:<4}] {name:<{width}}  {detail}")

    failed = [name for status, name, _ in checks if status == "FAIL"]
    if failed:
        raise SystemExit(f"\nInstallation check failed: {', '.join(failed)}")
    print("\nCutTex environment is ready.")


if __name__ == "__main__":
    main()
