"""Lightweight package, codec, and asset smoke tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import cuttex  # noqa: E402
from cuttex import cli  # noqa: E402

try:
    import torch
except ImportError:
    torch = None


class ReleaseSmokeTest(unittest.TestCase):
    def test_public_fitting_api_is_complete(self):
        for name in (
            "fit_uv_texture",
            "fit_hktex_uv_texture",
            "compare_uv_fitting",
            "fit_multiview_images",
            "fit_hktex_multiview",
            "compare_multiview_fitting",
            "encode",
            "decode",
            "read_header",
            "evaluate_single_cut_effects",
            "select_revocable_cuts",
        ):
            self.assertTrue(callable(getattr(cuttex, name, None)), name)
        self.assertTrue(callable(cli.main_train))
        self.assertTrue(callable(cli.main))
        self.assertTrue((REPO_ROOT / "train.py").is_file())
        self.assertTrue((REPO_ROOT / "run_demo.py").is_file())

    def test_hktex_path_resolution_without_auto_clone(self):
        from cuttex.trainers import HKTEX_PINNED_COMMIT, HKTEX_PINNED_REPOSITORY, ensure_hktex_on_path

        self.assertEqual(len(HKTEX_PINNED_COMMIT), 40)
        self.assertTrue(HKTEX_PINNED_REPOSITORY.startswith("https://github.com/"))
        missing_dir = REPO_ROOT / "external" / "_nonexistent_hktex_check"
        with self.assertRaises(FileNotFoundError):
            ensure_hktex_on_path(hktex_root=missing_dir)

    def test_configs_and_example_assets(self):
        for rel in ("configs/texture_cuttex.yaml", "configs/multiview_cuttex.yaml", "assets/teaser.png"):
            self.assertTrue((REPO_ROOT / rel).is_file(), rel)
        self.assertFalse((REPO_ROOT / "scripts" / "setup_hktex.py").exists())

        asset = REPO_ROOT / "examples" / "cylinder_test_palette"
        obj_text = (asset / "cylinder_test_palette.obj").read_text(
            encoding="utf-8", errors="ignore"
        )
        mtl_text = (asset / "cylinder_test_palette.mtl").read_text(encoding="utf-8")
        self.assertIn("mtllib cylinder_test_palette.mtl", obj_text[:512])
        self.assertIn("map_Kd cylinder_test_palette_albedo.png", mtl_text)
        self.assertTrue((asset / "cylinder_test_palette_albedo.png").is_file())

    @unittest.skipIf(torch is None, "PyTorch not installed in current Python environment")
    def test_ctxlean2_codec_roundtrip(self):
        verts = torch.tensor(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        faces = torch.tensor([[0, 1, 2], [1, 3, 2]], dtype=torch.long)
        fnorms = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=torch.float32)
        face_ids = torch.tensor([0, 1], dtype=torch.long)

        mesh = type("Mesh", (), {"verts": verts, "faces": faces, "fnorms": fnorms})()
        e1, e2, _ = cuttex.source_frames(mesh, face_ids)
        angles = torch.tensor([0.25, -0.5], dtype=torch.float32)
        directions = angles.cos()[:, None] * e1 + angles.sin()[:, None] * e2

        state = {
            "mesh.verts": verts,
            "mesh.faces": faces,
            "mesh.fnorms": fnorms,
            "_kernel_colours": torch.tensor([[0.8, 0.2, 0.1], [0.1, 0.7, 0.9]], dtype=torch.float32),
            "_angles": torch.tensor([0.1, -0.2], dtype=torch.float32),
            "_anisotropies": torch.tensor([2.0, 3.0], dtype=torch.float32),
            "_thresholds": torch.tensor([0.4, 0.5], dtype=torch.float32),
            "_sharpnesses": torch.tensor([5.0, 6.0], dtype=torch.float32),
            "_height_logits": torch.tensor([0.5, -0.5], dtype=torch.float32),
            "_kernel_locations": torch.tensor([[0.25, 0.25, 0.0], [0.6, 0.6, 0.0]], dtype=torch.float32),
            "_kernel_face_ids": face_ids,
            "_cut_enabled": torch.tensor([True, False]),
            "_cut_angles": angles,
            "_cut_angle_face_ids": face_ids.clone(),
            "_cut_directions": directions,
            "_cut_scales": torch.tensor([0.05, 0.08], dtype=torch.float32),
            "_cut_offsets": torch.tensor([0.2, 1.0], dtype=torch.float32),
            "_cut_log_sharpnesses": torch.tensor([2.5, 2.7], dtype=torch.float32),
        }
        blob, info = cuttex.encode(state, power=1)
        header = cuttex.read_header(blob)
        self.assertEqual(header["N"], 2)
        self.assertEqual(header["C"], 1)
        self.assertEqual(info["N"], 2)
        decoded, power = cuttex.decode(blob, state)
        self.assertEqual(power, 1)
        self.assertTrue(torch.allclose(decoded["_kernel_colours"], state["_kernel_colours"], atol=1e-6))


if __name__ == "__main__":
    unittest.main()
