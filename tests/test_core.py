"""Unit tests for core tf3map modules (fast, CPU-only, deterministic)."""
from __future__ import annotations

import ast
import contextlib
import io
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from tf3map import biomes, cli_util, coast, common, evolve, grid_utils, kernels, noise, params, render, rivers, stages, xp
from tf3map.climates import CLIMATES, get_climate
from tf3map.themes import DEFAULT_THEME, THEMES, describe_themes, get_theme, theme_params


class TestCliUtilAndRegistry(unittest.TestCase):
    def test_format_map_size(self) -> None:
        self.assertEqual(common.PX_FINE, 4.0)
        self.assertEqual(common.UPSAMPLE, 4)
        self.assertEqual(cli_util.format_map_size(2049), "Small 1:1")
        self.assertEqual(cli_util.format_map_size(2817), "Medium 1:1")
        self.assertEqual(cli_util.format_map_size(3585), "Large 1:1")
        self.assertEqual(cli_util.format_map_size(4097), "Very Large 1:1")
        self.assertEqual(cli_util.format_map_size(1025), "1025 1:1")

    def test_parse_kv_overrides(self) -> None:
        schema = {"steps": 10, "kd": 0.015, "flag": False}
        parsed = cli_util.parse_kv_overrides(["steps=20", "kd=0.02", "flag=true"], schema, "test")
        self.assertEqual(parsed, {"steps": 20, "kd": 0.02, "flag": True})
        self.assertIsInstance(parsed["steps"], int)
        self.assertIsInstance(parsed["kd"], float)
        self.assertIsInstance(parsed["flag"], bool)

        with self.assertRaises(ValueError):
            cli_util.parse_kv_overrides(["no_equals"], schema, "test")
        with self.assertRaises(ValueError):
            cli_util.parse_kv_overrides(["unknown=1"], schema, "test")
        with self.assertRaises(ValueError):
            cli_util.parse_kv_overrides(["steps=10.5"], schema, "test")
        with self.assertRaises(ValueError):
            cli_util.parse_kv_overrides(["kd=abc"], schema, "test")

    def test_params_immutable_and_complete(self) -> None:
        with self.assertRaises(TypeError):
            params.PARAMS["kd"] = 1.0  # type: ignore[index]
        # Karst defaults and previously hidden river/danxia keys are registered.
        for key in ("karst_h_min", "karst_isl_fix_iter", "meander_lambda", "danxia_base_r", "fp_rise_exp"):
            self.assertIn(key, params.PARAMS)

    def test_themes_and_climates_registry(self) -> None:
        self.assertIn(DEFAULT_THEME, THEMES)
        self.assertIn("islands", THEMES)
        self.assertIn("tropical", CLIMATES)
        desc = describe_themes()
        self.assertIn("ria_coast", desc)
        self.assertIn("islands", desc)
        with self.assertRaises(ValueError):
            get_theme("nonexistent")
        with self.assertRaises(ValueError):
            get_climate("nonexistent")
        # Metadata single source of truth on Theme
        self.assertEqual(get_theme("ria_coast").game_economy, "All industries")
        self.assertEqual(get_theme("islands").game_economy, "Tropical")
        self.assertEqual(get_theme("ria_coast").town_name_list, "China")
        self.assertEqual(get_theme("islands").town_name_list, "Asia")

    def test_registry_import_is_lightweight(self) -> None:
        code = (
            "import sys; "
            "from tf3map.themes import describe_themes; "
            "from tf3map.climates import get_climate; "
            "describe_themes(); get_climate('tropical'); "
            "heavy = [m for m in ('numpy', 'scipy', 'PIL', 'numba', 'cupy') if m in sys.modules]; "
            "assert not heavy, heavy"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=cli_util.ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_tf3map_top_level_and_islands_import_graphs_are_acyclic(self) -> None:
        def assert_acyclic(pkg_dir: Path, label: str) -> None:
            graph: dict[str, set[str]] = {}
            for py in pkg_dir.glob("*.py"):
                if py.name == "__init__.py":
                    continue
                mod = py.stem
                deps: set[str] = set()
                tree = ast.parse(py.read_text(encoding="utf-8"))
                # Only top-level imports (excluding intentional lazy function-level imports)
                for node in tree.body:
                    if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                        deps.add(node.module.split(".")[0])
                graph[mod] = deps
            visited: set[str] = set()
            visiting: set[str] = set()

            def dfs(u: str) -> None:
                self.assertNotIn(u, visiting, msg=f"Circular import in {label}: {u}")
                if u in visited:
                    return
                visiting.add(u)
                for v in graph.get(u, ()):
                    if v in graph:
                        dfs(v)
                visiting.remove(u)
                visited.add(u)

            for node in graph:
                dfs(node)

        assert_acyclic(cli_util.ROOT / "tf3map", "tf3map")
        assert_acyclic(cli_util.ROOT / "tf3map" / "islands", "tf3map.islands")
        assert_acyclic(cli_util.ROOT / "tf3map" / "themes", "tf3map.themes")


class TestGridAndMathHelpers(unittest.TestCase):
    def test_largest_component_conn4_vs_conn8(self) -> None:
        mask = np.zeros((5, 5), bool)
        mask[0, 0] = True
        mask[1, 1] = True
        mask[2, 2] = True  # 3-cell diagonal chain (3 in 8-conn, 1 each in 4-conn)
        mask[4, 3:5] = True  # 2-cell 4-connected bar
        c8 = grid_utils.largest_component(mask, conn8=True)
        c4 = grid_utils.largest_component(mask, conn8=False)
        self.assertEqual(int(c8.sum()), 3)
        self.assertEqual(int(c4.sum()), 2)

    def test_trace_geodesic_path(self) -> None:
        yy, xx = np.mgrid[0:10, 0:10]
        dist = np.hypot(yy - 2, xx - 3)
        path = grid_utils.trace_geodesic_path(dist, 8, 8)
        self.assertEqual(path[0], (8, 8))
        self.assertEqual(path[-1], (2, 3))
        for (y0, x0), (y1, x1) in zip(path, path[1:]):
            self.assertLessEqual(max(abs(y1 - y0), abs(x1 - x0)), 1)

    def test_smooth_min_max_bounds(self) -> None:
        a = np.array([0.0, 5.0, 10.0])
        b = np.array([10.0, 5.0, 0.0])
        smin = grid_utils.smooth_min(a, b, 2.0)
        smax = grid_utils.smooth_max(a, b, 2.0)
        self.assertTrue(np.all(smin <= np.minimum(a, b) + 1e-12))
        self.assertTrue(np.all(smax >= np.maximum(a, b) - 1e-12))

    def test_smoothstep_and_brush(self) -> None:
        x = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
        y = noise.smoothstep(0.0, 1.0, x)
        np.testing.assert_allclose(y, [0.0, 0.0, 0.5, 1.0, 1.0])
        by, bx, bw = noise.brush(3.0)
        self.assertEqual(by.size, bx.size)
        self.assertAlmostEqual(float(bw.sum()), 1.0, places=12)

    def test_spectral_noise_stats(self) -> None:
        rng = np.random.default_rng(42)
        f = noise.spectral_noise(64, rng, beta=2.5, lmax=32.0, lmin=2.0, pad=1.2)
        self.assertEqual(f.shape, (64, 64))
        self.assertAlmostEqual(float(f.mean()), 0.0, places=5)
        self.assertAlmostEqual(float(f.std()), 1.0, places=5)


class TestKernelsAndEvolve(unittest.TestCase):
    def test_priority_flood_and_flow_routing(self) -> None:
        ny = nx = 16
        yy, xx = np.mgrid[0:ny, 0:nx]
        ocean = xx == 0
        h = xx.astype(np.float64) * 2.0
        h[8, 8] = 1.0  # artificial pit
        hf, order, no = kernels.priority_flood(h.ravel(), ocean.ravel(), ny, nx, 1e-4)
        self.assertEqual(no, ny * nx)
        self.assertGreater(hf.reshape(ny, nx)[8, 8], 1.0)
        rcv, dr, A = kernels.flow_routing(hf, ocean.ravel(), order, ny, nx, 16.0)
        self.assertEqual(rcv.size, ny * nx)
        self.assertGreater(A.max(), 16.0 * 16.0 * 10)
        hd = kernels.hand(hf, order, rcv, A, 16.0 * 16.0 * 4)
        self.assertTrue(np.all(hd >= -1e-9))

    def test_flow_routing_random_is_deterministic(self) -> None:
        ny = nx = 16
        yy, xx = np.mgrid[0:ny, 0:nx]
        ocean = xx == 0
        h = xx.astype(np.float64) * 3.0 + 0.1 * yy
        hf, order, _ = kernels.priority_flood(h.ravel(), ocean.ravel(), ny, nx, 1e-4)
        r1, d1, a1 = kernels.flow_routing_random(hf, ocean.ravel(), order, ny, nx, 16.0, 1.0, 12345)
        r2, d2, a2 = kernels.flow_routing_random(hf, ocean.ravel(), order, ny, nx, 16.0, 1.0, 12345)
        np.testing.assert_array_equal(r1, r2)
        np.testing.assert_array_equal(d1, d2)
        np.testing.assert_array_equal(a1, a2)

    def test_face_slope_cap_enforces_max_angle(self) -> None:
        h = np.zeros((33, 33), np.float64)
        h[16, 16] = 200.0
        s_cap = np.full(h.shape, math.tan(math.radians(45.0)), np.float32)
        free = np.zeros(h.shape, np.bool_)
        kernels.slope_limit(h, free, s_cap, 4.0)
        Lx, Ly = kernels.face_edge_bounds(h, s_cap, 4.0)
        for i in range(100):
            if kernels.edge_clamp_sweep(h, Lx, Ly, i % 4) == 0:
                break
        dx = np.abs(np.diff(h, axis=1)) / 4.0
        dy = np.abs(np.diff(h, axis=0)) / 4.0
        gx = np.maximum(dx[:-1, :], dx[1:, :])
        gy = np.maximum(dy[:, :-1], dy[:, 1:])
        max_face_slope = float(np.hypot(gx, gy).max())
        self.assertLessEqual(max_face_slope, math.tan(math.radians(45.0)) + 1e-5)

    def test_sea_geodesic_respects_ocean_mask(self) -> None:
        ocean = np.ones((10, 10), bool)
        ocean[:, 5] = False  # vertical land barrier
        depth = np.zeros((10, 10), np.float64)
        dist = kernels.sea_geodesic(ocean, depth, np.array([0], np.int64), 10.0, 10.0)
        self.assertEqual(dist[0, 0], 0.0)
        self.assertTrue(np.isfinite(dist[9, 4]))
        self.assertTrue(np.isinf(dist[0, 6]))

    def test_evolve_edge_cases(self) -> None:
        ocean = np.zeros((17, 17), bool)
        ocean[:, 0] = True
        h = np.where(ocean, 0.0, 10.0)
        U = np.zeros_like(h)
        K = np.full_like(h, 2e-5)
        with self.assertRaises(ValueError):
            evolve.evolve(h, ocean, U, K, 0.01, 0.0, 0.5, 16.0, -1, 1e4, 0.0)
        h0, A0, rcv0, order0 = evolve.evolve(h, ocean, U, K, 0.01, 0.0, 0.5, 16.0, 0, 1e4, 0.0)
        self.assertEqual(h0.shape, h.shape)
        self.assertEqual(A0.shape, h.shape)
        self.assertEqual(rcv0.size, h.size)
        self.assertEqual(order0.size, h.size)


class TestCoastRiversRenderBiomesStages(unittest.TestCase):
    def test_open_diagonals_removes_corner_only_sea(self) -> None:
        oc = np.zeros((6, 6), bool)
        oc[2, 2] = True
        oc[3, 3] = True
        fixed = coast.open_diagonals(oc)
        self.assertTrue(fixed[2, 3])

    def test_fill_isolated_water_host(self) -> None:
        h = np.full((12, 12), 5.0)
        ocean = np.zeros((12, 12), bool)
        ocean[:, 0] = True
        h[ocean] = -5.0
        h[6, 6] = -2.0  # isolated pit
        with xp.cpu():
            out = coast.fill_isolated_water_host(h, ocean)
        self.assertAlmostEqual(out[6, 6], 0.3)
        self.assertAlmostEqual(out[0, 0], -5.0)

    def test_fp_profile_handles_zero_wet_reach(self) -> None:
        P = theme_params(get_theme("ria_coast"))
        s = np.array([0.0, 100.0, 500.0])
        z = rivers.fp_profile(s, 0.0, P)
        self.assertTrue(np.all(np.isfinite(z)))

    def test_render_center_crop_small_and_large(self) -> None:
        sl_small = render.center_crop_slice((257, 257), size=1024)
        self.assertEqual(sl_small, (slice(0, 257), slice(0, 257)))
        sl_large = render.center_crop_slice((4097, 4097), size=1024)
        self.assertEqual(sl_large, (slice(1536, 2560), slice(1536, 2560)))

    def test_write_png16_roundtrip_and_invalid_range(self) -> None:
        h = np.array([[-10.0, 0.0], [50.0, 100.0]])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hm.png"
            render.write_png16(str(p), h, -10.0, 100.0)
            with Image.open(p) as im:
                arr = np.asarray(im)
            self.assertEqual(arr.dtype, np.uint16)
            self.assertEqual(arr[0, 0], 0)
            self.assertEqual(arr[1, 1], 65535)
            with self.assertRaises(ValueError):
                render.write_png16(str(p), h, 10.0, 10.0)

    def test_write_biomes_without_mountains_layer(self) -> None:
        b = np.zeros((16, 16), np.uint8)
        layers = {"rivers": np.zeros((16, 16), bool)}
        with tempfile.TemporaryDirectory() as td:
            prefix = str(Path(td) / "test")
            biomes.write_biomes(prefix, b, layers)
            self.assertTrue((Path(td) / "test_biomes.png").exists())
            self.assertTrue((Path(td) / "test_rivers.png").exists())
            self.assertTrue((Path(td) / "test_biomes_preview.png").exists())

    def test_init_run_rejects_bad_size(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(size=100, seed=1, out=str(Path(td) / "m"), cpu=True)
            with self.assertRaises(ValueError):
                stages.init_run(args)

    def test_xp_cpu_dropins(self) -> None:
        with xp.cpu():
            self.assertEqual(xp.backend_name(), "CPU")
            lab, n = xp.label(np.eye(5, dtype=bool))
            sizes = xp.label_sizes(lab, n)
            self.assertEqual(int(sizes.sum()), 5)
            f = xp.rfft2(np.ones((8, 8), np.float32))
            inv = xp.irfft2(f, (8, 8))
            np.testing.assert_allclose(inv, 1.0, atol=1e-5)

    def test_xp_stage_oom_falls_back_to_cpu(self) -> None:
        calls: list[bool] = []

        @xp.stage
        def flaky(x: np.ndarray) -> np.ndarray:
            calls.append(xp.GPU)
            if xp.GPU:
                raise MemoryError("simulated device OOM")
            return x + 1.0

        saved = (xp.np, xp.nd, xp.GPU)
        try:
            xp.GPU = True
            with contextlib.redirect_stdout(io.StringIO()):
                res = flaky(np.array([1.0, 2.0]))
        finally:
            xp.np, xp.nd, xp.GPU = saved
        self.assertEqual(calls, [True, False])
        np.testing.assert_array_equal(res, [2.0, 3.0])

    def test_ria_coast_small_grid_smoke_steps_zero(self) -> None:
        from tf3map.ria_coast import generate_ria_coast

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "smoke"
            theme = get_theme("ria_coast")
            P = theme_params(theme)
            P["steps"] = 0
            P["steps_fine"] = 0
            args = SimpleNamespace(
                seed=1,
                size=513,
                water=0.25,
                drops=0.0,
                out=str(out),
                debug=False,
                cpu=True,
                climate="tropical",
            )
            with contextlib.redirect_stdout(io.StringIO()):
                stats = generate_ria_coast(args, P, theme)
            self.assertEqual(stats["size_px"], 513)
            self.assertEqual(stats["backend"], "CPU")
            self.assertTrue((Path(td) / "smoke_heightmap.png").is_file())
            self.assertTrue((Path(td) / "smoke_biomes.png").is_file())
            self.assertTrue((Path(td) / "smoke_settings.json").is_file())


if __name__ == "__main__":
    unittest.main()
