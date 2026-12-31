"""Unit tests for tf3map.islands and tf3map.placement subpackages."""
from __future__ import annotations

import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tf3map.cli_util import ROOT
from tf3map.islands import _common as isl_common
from tf3map.islands import plateau as isl_plateau
from tf3map.islands import volcano as isl_volcano
from tf3map.placement import cli as place_cli
from tf3map.placement import config as place_cfg
from tf3map.placement import economy as place_econ
from tf3map.placement import geometry as place_geom
from tf3map.placement import grid as place_grid
from tf3map.placement import lua_io as place_lua
from tf3map.placement import routing as place_routing
from tf3map.placement import rules as place_rules
from tf3map.themes import get_theme, theme_params


class TestIslandsSubpackage(unittest.TestCase):
    def test_islands_lazy_facade_no_heavy_imports(self) -> None:
        code = (
            "import sys; "
            "from tf3map.islands import generate, RIDGE_LEVELS, ISLAND_PARAMS, ISLAND_OVERRIDES; "
            "assert callable(generate) and len(RIDGE_LEVELS) == 2; "
            "heavy = [m for m in ('numpy', 'scipy', 'PIL', 'numba', 'cupy') if m in sys.modules]; "
            "assert not heavy, heavy"
        )
        proc = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)

    def test_islands_numba_kernels(self) -> None:
        # _grade_label and _reach on a flat 10x10 land block with an impassable cliff
        H = np.full((10, 10), 10.0, np.float64)
        H[:, 5] = 200.0  # steep vertical wall
        lab = isl_common._grade_label(H, 0.20, 8.0)
        self.assertEqual(int(lab.max()), 3)  # left plain, wall, right plain
        self.assertNotEqual(lab[2, 2], lab[2, 8])

        src = np.zeros((10, 10), np.bool_)
        src[2, 2] = True
        reached = isl_common._reach(H, src, 0.20, 8.0)
        self.assertTrue(reached[2, 4])
        self.assertFalse(reached[2, 8])

    def test_volcano_and_plateau_specs(self) -> None:
        P = theme_params(get_theme("islands"))
        rng = np.random.default_rng(7)
        v = isl_volcano.volcano_spec(rng, P)
        self.assertIn("H", v)
        self.assertIn("Rb", v)
        p = isl_plateau.plateau_spec(rng, 4000.0, 4000.0, 1200.0, P)
        mask = isl_plateau.plateau_mask((64, 64), p, 128.0)
        self.assertEqual(mask.shape, (64, 64))
        self.assertTrue(mask.any())


class TestPlacementSubpackage(unittest.TestCase):
    def test_placement_imports_form_strict_dag(self) -> None:
        pkg_dir = ROOT / "tf3map" / "placement"
        graph: dict[str, set[str]] = {}
        for py in pkg_dir.glob("*.py"):
            if py.name == "__init__.py":
                continue
            mod = py.stem
            deps: set[str] = set()
            tree = ast.parse(py.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module:
                    deps.add(node.module.split(".")[0])
            graph[mod] = deps

        visited: set[str] = set()
        visiting: set[str] = set()

        def dfs(u: str) -> None:
            self.assertNotIn(u, visiting, msg=f"Cycle detected involving tf3map.placement.{u}")
            if u in visited:
                return
            visiting.add(u)
            for v in graph.get(u, ()):
                dfs(v)
            visiting.remove(u)
            visited.add(u)

        for node in graph:
            dfs(node)

    def test_fft_cache_does_not_collide_for_distinct_kernels(self) -> None:
        field = np.zeros((16, 16), np.float64)
        field[8, 8] = 1.0
        k_h = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.5], [0.0, 0.0, 0.0]])
        k_v = np.array([[0.0, 0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]])
        r_h = place_grid.conv_same(field, k_h)
        r_v = place_grid.conv_same(field, k_v)
        self.assertGreater(r_h[8, 7], 0.4)
        self.assertLess(r_h[7, 8], 0.1)
        self.assertGreater(r_v[7, 8], 0.4)
        self.assertLess(r_v[8, 7], 0.1)

    def test_rules_explicit_registry_covers_all_industries(self) -> None:
        for tag, spec in place_econ.INDUSTRIES.items():
            self.assertIn(spec["rule"], place_rules.RULES, msg=f"industry {tag} rule missing")

    def test_prim_mst_connects_all_nodes(self) -> None:
        pts = [(0.0, 0.0), (1.0, 0.0), (0.0, 2.0), (1.0, 2.0)]
        edges = place_routing.prim_mst(pts)
        self.assertEqual(len(edges), len(pts) - 1)
        total = sum(np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) for i, j in edges)
        self.assertAlmostEqual(total, 4.0, places=9)

    def test_lua_roundtrip_and_crlf_format(self) -> None:
        towns = [
            {
                "name": 'Port "Alpha" \\ Bay',
                "x": 100,
                "y": -200,
                "size": [1.0, 1.25, 0.75],
                "needs": {"com": "fish", "ind": "fuel"},
            }
        ]
        industries = [
            {
                "tag": "farm",
                "x": 300,
                "y": 400,
                "angle": 0.5,
            }
        ]
        text = place_lua.lua_text(industries, towns)
        self.assertIn("\r\n", text)
        self.assertTrue(text.endswith("end"))
        fake_terrain = SimpleNamespace(cell=lambda x, y: (int(y), int(x)))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test.lua"
            p.write_text(text, encoding="utf-8", newline="")
            t2, i2 = place_lua.read_lua(fake_terrain, str(p))  # type: ignore[arg-type]
        self.assertEqual(len(t2), 1)
        self.assertEqual(t2[0]["name"], 'Port "Alpha" \\ Bay')
        self.assertEqual(t2[0]["x"], 100.0)
        self.assertEqual(t2[0]["y"], -200.0)
        self.assertEqual(t2[0]["needs"], {"com": "fish", "ind": "fuel"})
        self.assertEqual(len(i2), 1)
        self.assertEqual(i2[0]["tag"], "farm")
        self.assertAlmostEqual(i2[0]["angle"], 0.5, places=5)

    def test_read_lua_reads_committed_example(self) -> None:
        dest = ROOT / "example" / "maps" / "tulang_naga"
        meta = json.loads((dest / "map.json").read_text(encoding="utf-8"))
        lua = dest / "tulang_naga_towns_industries.lua"
        fake_terrain = SimpleNamespace(cell=lambda x, y: (0, 0))
        towns, inds = place_lua.read_lua(fake_terrain, str(lua))  # type: ignore[arg-type]
        self.assertEqual(len(towns), meta["placement"]["towns"])
        self.assertEqual(len(inds), meta["placement"]["industries"])

    def test_cli_count_override_parsing(self) -> None:
        self.assertEqual(place_cli._parse_count_overrides(["farm=3", "forest=2"]), {"farm": 3, "forest": 2})
        for bad in (["bad_format"], ["farm=-1"], ["not_an_industry=2"]):
            with self.assertRaises(SystemExit):
                place_cli._parse_count_overrides(bad)
        self.assertIsNotNone(place_cfg.SITES)

    def test_economy_filters_remap_standins_and_zero_disallowed(self) -> None:
        fake_t = SimpleNamespace(
            off=place_econ.ECONOMY_LACKS["tropic"] | place_econ.ECONOMY_IDLE["tropic"],
            fallback=place_econ.ECONOMY_FALLBACK["tropic"],
        )
        counts = {"bricks_works": 2, "oil_well": 1, "oil_platform": 2, "farm": 3}
        place_cli._apply_economy_filters(counts, fake_t, "tropic", log_skipped=False)  # type: ignore[arg-type]
        self.assertEqual(counts["bricks_works"], 0)
        self.assertEqual(counts["oil_well"], 0)
        self.assertEqual(counts["oil_platform"], 3)
        self.assertEqual(counts["farm"], 3)

    def test_pull_raw_dynamic_index_after_relocation(self) -> None:
        from tf3map.placement.industries import pull_raw

        placed = {k: [] for k in place_econ.INDUSTRIES}
        placed["saw_mill"] = [(1, 1, 0, "")]
        placed["forest"] = [(10, 10, 0, ""), (12, 12, 0, "")]
        cost_grid = np.full((16, 16), 25000.0)
        cost_grid[2, 2] = 1000.0
        cost_grid[3, 3] = 1000.0
        new_coords = [(2, 2), (3, 3)]

        class FakePlacer:
            def __init__(self) -> None:
                self.placed = placed
                self.home: dict[str, int] = {}
                self.R = SimpleNamespace(chain_field=lambda pts: (cost_grid, None, None))

            def pop_placed(self, tag: str, idx: int = -1):
                return self.placed[tag].pop(idx), None

            def restore_placed(self, tag: str, idx: int, old, corr) -> None:
                self.placed[tag].insert(idx, old)

            def place(self, tag: str, n: int, **kw) -> bool:
                c = new_coords.pop(0)
                self.placed[tag].append((c[0], c[1], 0, ""))
                return True

        fake_t = SimpleNamespace(h=np.zeros((16, 16)), region=None)
        p = FakePlacer()
        with contextlib.redirect_stdout(io.StringIO()):
            pull_raw(fake_t, p)  # type: ignore[arg-type]
        # Both original far forests (10,10) and (12,12) should be relocated to (2,2) and (3,3)
        self.assertEqual([e[:2] for e in p.placed["forest"]], [(2, 2), (3, 3)])

    def test_geometry_covers_all_industries_and_field_plots(self) -> None:
        self.assertEqual(set(place_geom.IND_GEOM), set(place_econ.INDUSTRIES))
        self.assertTrue(place_geom.IND_GEOM["forest"].get("zero_skirt"))
        self.assertGreaterEqual(place_geom.ind_dry_radius("forest"), 135.0)
        self.assertEqual(place_geom.ind_dry_radius("fishing_grounds"), 60.0)
        self.assertGreater(place_geom.FIELD_MAX_R["farm"], 280.0)
        # Dry flat terrain should have 0 wet plots; submerged terrain should flag all plots
        dry_t = SimpleNamespace(
            n=257,
            half=512.0,
            hf=np.full((257, 257), 10.0, dtype=np.float32),
            d_water=np.full((65, 65), 100.0, dtype=np.float32),
            cell=lambda x, y: (32, 32),
        )
        self.assertEqual(place_geom.field_plot_water_stats(dry_t, "farm", 0.0, 0.0, 0.0), (0, 0))  # type: ignore[arg-type]
        self.assertTrue(place_geom.has_dry_field_orientation(dry_t, "farm", 0.0, 0.0))  # type: ignore[arg-type]
        wet_t = SimpleNamespace(
            n=257,
            half=512.0,
            hf=np.full((257, 257), -5.0, dtype=np.float32),
            d_water=np.full((65, 65), 0.0, dtype=np.float32),
            cell=lambda x, y: (32, 32),
        )
        n_wet, _ = place_geom.field_plot_water_stats(wet_t, "farm", 0.0, 0.0, 0.0)  # type: ignore[arg-type]
        self.assertEqual(n_wet, len(place_geom.FIELD_PLOTS["farm"]))
        self.assertFalse(place_geom.has_dry_field_orientation(wet_t, "farm", 0.0, 0.0))  # type: ignore[arg-type]

    def test_cli_accepts_grade_and_gap_fill_flags(self) -> None:
        args = place_cli.build_parser().parse_args(
            ["--map", "out/x", "--grade", "--gap-goal", "2450", "--fill-cap", "12", "--legacy-angles"]
        )
        self.assertTrue(args.grade)
        self.assertEqual(args.gap_goal, 2450.0)
        self.assertEqual(args.fill_cap, 12)
        self.assertTrue(args.legacy_angles)

    def test_isl_edge_wave_param_defaults_zero(self) -> None:
        P = theme_params(get_theme("islands"))
        self.assertEqual(P["isl_edge_wave"], 0.0)


if __name__ == "__main__":
    unittest.main()
