"""Unit tests for CLI tools (tf3_terrain, package_map, contact_sheet, extract_game_files)."""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from tf3map.cli_util import ROOT

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tf3_terrain
from tools import contact_sheet, extract_game_files, package_map


class TestTf3TerrainCli(unittest.TestCase):
    def test_list_themes_exits_zero(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = tf3_terrain.main(["--list-themes"])
        self.assertEqual(rc, 0)
        self.assertIn("ria_coast", buf.getvalue())
        self.assertIn("islands", buf.getvalue())

    def test_parse_set_errors(self) -> None:
        base = {"kd": 0.015, "steps": 120}
        with self.assertRaises(SystemExit):
            tf3_terrain.parse_set(["bad_arg"], base, "ria_coast")
        with self.assertRaises(SystemExit):
            tf3_terrain.parse_set(["unknown=1"], base, "ria_coast")
        with self.assertRaises(SystemExit):
            tf3_terrain.parse_set(["steps=1.5"], base, "ria_coast")

    def test_invalid_cli_flags_rejected(self) -> None:
        for bad_argv in (
            ["--size", "100"],
            ["--water", "1.5"],
            ["--water", "0.0"],
            ["--drops", "-1"],
            ["--theme", "no_such_theme"],
            ["--climate", "no_such_climate"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    tf3_terrain.main(bad_argv)
            self.assertNotEqual(ctx.exception.code, 0)


class TestPackageMap(unittest.TestCase):
    def test_make_slug_validation(self) -> None:
        self.assertEqual(package_map.make_slug("Chaoshan Coast"), "chaoshan_coast")
        self.assertEqual(package_map.make_slug("Ignored", "custom-slug_1"), "custom-slug_1")
        for bad in ("", "../escape", "Has Space", "UPPER", "-leading"):
            with self.assertRaises(ValueError):
                package_map.make_slug("Name", bad)
        with self.assertRaises(ValueError):
            package_map.make_slug("!!!")

    def test_summary_json_and_regex_fallback(self) -> None:
        plog = (
            "industries: starter set - farm 2, forest 1\n"
            "  8/8 road edges pass\n"
            "  sea / ridge links (ships / crossing): 2\n"
            "town needs at the start (2 per town): fish x3, fuel x3\n"
            "placed 11/20 towns, 21 industries\n"
        )
        res = package_map.summary(plog)
        self.assertEqual(res["towns"], 11)
        self.assertEqual(res["towns_cap"], 20)
        self.assertEqual(res["industries"], 21)
        self.assertEqual(res["street_mst"], "8/8 edges buildable + 2 sea links (ships)")
        self.assertEqual(res["industry_set"], "farm 2, forest 1")
        self.assertEqual(res["town_needs"], "fish x3, fuel x3")

        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "summary.json"
            sp.write_text(
                json.dumps(
                    {
                        "towns": 12,
                        "towns_cap": 20,
                        "industries": 22,
                        "street_mst": "9/9 edges buildable",
                        "industry_set": "farm 4",
                        "town_needs": "fish x6",
                    }
                ),
                encoding="utf-8",
            )
            jres = package_map.summary("", summary_json=sp)
            self.assertEqual(jres["towns"], 12)
            self.assertEqual(jres["industry_set"], "farm 4")

    def test_committed_example_maps_on_disk_integrity(self) -> None:
        for slug in ("nusa_belah", "tulang_naga"):
            dest = ROOT / "example" / "maps" / slug
            meta = json.loads((dest / "map.json").read_text(encoding="utf-8"))
            self.assertEqual(package_map.verify_on_disk(dest, meta), 0, msg=f"{slug} failed on-disk hash check")

    def test_package_map_parser_accepts_water_and_grade(self) -> None:
        args = package_map.build_parser().parse_args(
            ["--name", "Test", "--seed", "71", "--water", "0.58", "--grade", "--gap-goal", "2450", "--fill-cap", "12"]
        )
        self.assertEqual(args.water, 0.58)
        self.assertTrue(args.grade)
        self.assertEqual(args.gap_goal, 2450.0)
        self.assertEqual(args.fill_cap, 12)

    def test_verify_handles_missing_or_corrupt_map_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(package_map.verify(td), 1)
                (Path(td) / "map.json").write_text("{not valid json", encoding="utf-8")
                self.assertEqual(package_map.verify(td), 1)


class TestContactSheet(unittest.TestCase):
    def test_parse_args_and_reserved_flags(self) -> None:
        args = contact_sheet.parse_args(["--tag", "try1", "--seeds", "3", "7", "3", "--theme", "islands", "--", "--cpu"])
        self.assertEqual(args.seeds, [3, 7])
        self.assertEqual(args.extra, ["--cpu"])
        for bad in (
            ["--tag", "../bad", "--seeds", "1"],
            ["--tag", "ok", "--seeds", "1", "--jobs", "0"],
            ["--tag", "ok", "--seeds", "1", "--", "--seed", "9"],
            ["--tag", "ok", "--seeds", "1", "--", "--list-themes"],
        ):
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as ctx:
                    contact_sheet.parse_args(bad)
            self.assertNotEqual(ctx.exception.code, 0)

    def test_metrics_ria_and_islands(self) -> None:
        ria = {
            "height_m": {"max": 1200.0, "land_median": 65.0},
            "land_fraction": 0.78,
            "land_slope_share": {"<3%": 0.28, "<8%": 0.35, ">40%": 0.39},
            "river_water_km2": 1.9,
            "rivers": [{"wet_reach_km": 8.0}, {"wet_reach_km": 6.5}],
        }
        mr = contact_sheet.metrics(ria)
        self.assertEqual(mr["rivers"], 2)
        self.assertEqual(mr["wet_km"], 14.5)
        self.assertIsNone(mr["ridge_lvl"])

        isl = {
            "height_m": {"max": 660.0, "land_median": 66.0},
            "land_fraction": 0.40,
            "land_slope_share": {"<3%": 0.26, "<8%": 0.36, ">40%": 0.42},
            "ridge": {"way_round_level": 1, "crossing_pct": 21.5, "round_grade_pct": 8.2},
        }
        mi = contact_sheet.metrics(isl)
        self.assertEqual(mi["rivers"], 0)
        self.assertEqual(mi["ridge_lvl"], 1)
        self.assertEqual(mi["cross_pct"], 21.5)
        self.assertEqual(mi["round_pct"], 8.2)


class TestExtractGameFiles(unittest.TestCase):
    def test_safe_extract_path_rejects_zip_slip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "out"
            ok = extract_game_files.safe_extract_path(dst, Path("base/res"), "scripts/foo.lua")
            self.assertTrue(ok.is_relative_to(dst.resolve()))
            for malicious in ("../../evil.lua", "../evil.lua", "a/../../evil.lua", "C:/Windows/evil.lua"):
                with self.assertRaises(ValueError):
                    extract_game_files.safe_extract_path(dst, Path("base/res"), malicious)

    def test_extract_game_files_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            game = Path(td) / "game"
            out = Path(td) / "out"
            (game / "base").mkdir(parents=True)
            with zipfile.ZipFile(game / "base" / "test.zip", "w") as zf:
                zf.writestr("scripts/ok.lua", "return 1\n")
                zf.writestr("textures/skip.dds", b"\x00\x01\x02")
                zf.writestr("../../escape.lua", "bad")
            with contextlib.redirect_stdout(io.StringIO()):
                n, total = extract_game_files.extract_game_files(game, out)
            self.assertEqual(n, 1)
            self.assertGreater(total, 0)
            self.assertTrue((out / "base" / "test" / "scripts" / "ok.lua").exists())
            self.assertFalse((out / "base" / "test" / "textures" / "skip.dds").exists())

            with self.assertRaises(FileNotFoundError):
                extract_game_files.extract_game_files(Path(td) / "missing", out)


if __name__ == "__main__":
    unittest.main()
