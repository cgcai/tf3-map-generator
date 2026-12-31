"""Shaded placement preview PNG renderer with street MST, chain links, and legends."""
from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from tf3map.cli_util import load_font
from tf3map.common import PX_FINE
from tf3map.render import colorize

from .config import (
    C,
    COVER_R,
    CROSS_LINK,
    DX,
    EDGE_BAD,
    EDGE_OK,
    EDGE_WARN,
    FIELD_RULES,
    HILL_RULES,
    ISLAND_RING,
    PLATEAU_RING,
    REGION_LINE,
    RIDGE_LINK,
    SEA_LINK,
    SITES,
    TOWN,
)
from .economy import INDUSTRIES, count_by_tag
from .terrain import Terrain

LegendEntry = tuple[float, str, str | None]


def _font(size: int, bold: bool = False) -> Any:
    """Load a Pillow font object via ``tf3map.cli_util.load_font``."""
    return load_font(size, bold=bold)[0]


def marker_kind(tag: str) -> str:
    """Map an industry tag to its legend/map marker shape."""
    rule = INDUSTRIES[tag]["rule"]
    if INDUSTRIES[tag]["water"]:
        return "diamond"
    return "triangle" if rule in HILL_RULES else "square" if rule in FIELD_RULES else "circle"


def draw_marker(
    d: ImageDraw.ImageDraw,
    x: float,
    y: float,
    kind: str,
    colour: tuple[int, int, int],
    r: float,
) -> None:
    """Draw a shaped industry marker centred at ``(x, y)``."""
    ol = (255, 255, 255) if sum(colour) < 200 else (0, 0, 0)
    if kind == "square":
        d.rectangle([x - r, y - r, x + r, y + r], fill=colour, outline=ol, width=2)
    elif kind == "circle":
        d.ellipse([x - r - 1, y - r - 1, x + r + 1, y + r + 1], fill=colour, outline=ol, width=2)
    elif kind == "diamond":
        d.polygon([(x, y - r - 2), (x + r + 2, y), (x, y + r + 2), (x - r - 2, y)], fill=colour, outline=ol, width=2)
    else:
        d.polygon([(x, y - r - 3), (x + r + 2, y + r), (x - r - 2, y + r)], fill=colour, outline=ol, width=2)


def dashed(
    d: ImageDraw.ImageDraw,
    a: tuple[float, float],
    b: tuple[float, float],
    fill: tuple[int, ...],
    width: int,
    on: float = 16,
    off: float = 10,
) -> None:
    """Draw a dashed line from *a* to *b* in screen pixels."""
    L = math.dist(a, b)
    t = 0.0
    while t < L:
        t1 = min(L, t + on)
        d.line(
            [
                (a[0] + (b[0] - a[0]) * t / L, a[1] + (b[1] - a[1]) * t / L),
                (a[0] + (b[0] - a[0]) * t1 / L, a[1] + (b[1] - a[1]) * t1 / L),
            ],
            fill=fill,
            width=width,
        )
        t += on + off


def _build_base_map(
    T: Terrain,
    step: int,
    cov: Mapping[str, Any] | None,
    regs: Sequence[Mapping[str, Any]],
) -> Image.Image:
    """Render hillshade base image with dead-zone tinting and region borders."""
    rgb = colorize(T.hf[::step, ::step], PX_FINE * step).astype(np.float32)
    if cov is not None:                                   # dead zones
        land = T.main.copy()
        for isl in T.islets if T.theme == "islands" else ():      # (islands theme: islets too)
            land |= isl["mask"]
        dz = (cov["d"] > COVER_R) & land
        rep = C // step if C >= step else 1
        dz = np.repeat(np.repeat(dz, rep, 0), rep, 1)
        dz = dz[:rgb.shape[0], :rgb.shape[1]]
        pad = np.zeros(rgb.shape[:2], bool)
        pad[:dz.shape[0], :dz.shape[1]] = dz
        rgb[pad] = rgb[pad] * 0.55 + np.array([220, 40, 40]) * 0.45
    if regs and T.region is not None:                     # region borders on land
        g = T.region
        rim = np.zeros(g.shape, bool)
        for sl_a, sl_b in ((np.s_[1:, :], np.s_[:-1, :]), (np.s_[:, 1:], np.s_[:, :-1])):
            rim[sl_a] |= (g[sl_a] != g[sl_b]) & (g[sl_a] > 0) & (g[sl_b] > 0)
        f = max(1, C // step)
        rim = np.repeat(np.repeat(rim, f, 0), f, 1)[:rgb.shape[0], :rgb.shape[1]]
        rgb[:rim.shape[0], :rim.shape[1]][rim] = REGION_LINE
    return Image.fromarray(rgb.astype(np.uint8))


def _build_legend_lines(
    probe: ImageDraw.ImageDraw,
    f_ind: Any,
    width: int,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    res: Sequence[Mapping[str, Any]],
    regs: Sequence[Mapping[str, Any]],
) -> list[list[LegendEntry]]:
    """Wrap industry, site-type, and edge legend entries into header rows."""
    rows: list[tuple[str, str | None]] = [("town (size; letter = site type)", None)] + [
        (f"{INDUSTRIES[k]['label']} x{c}", k) for k, c in count_by_tag(industries).items()
    ]
    if any(it["site"] == "plateau" for it in industries):
        rows.append(("plateau site", "plateau"))
    if any(it["site"] == "island" for it in industries):
        rows.append(("island site", "island"))
    kinds = list(dict.fromkeys(t["kind"] for t in towns))
    rows2: list[tuple[str, str | None]] = [(f"{SITES[k][1]} {SITES[k][0]}", "site:" + k) for k in SITES if k in kinds]
    rows2 += [("street MST ok", "e:ok"), ("ok, water / low-bank crossing", "e:warn"), ("fails", "e:bad")]
    if any(r.get("sea") for r in res):
        rows2.append(("sea link (ships)", "e:sea"))
    if any(r.get("ridge") for r in res):
        rows2.append(("ridge link (by design / route too long)", "e:ridge"))
    if regs:
        rows2 += [("region border", "e:region"), ("cross-region input / supply", "e:cross")]
    rows2 += [
        ("road route", "e:route"),
        ("chain link", "e:chain"),
        (f"> {COVER_R / 1000:.1f} km from anything", "e:dead"),
    ]
    lines: list[list[LegendEntry]] = [[]]
    x = 14.0
    for group in (rows, rows2):
        if lines[-1]:
            lines.append([])
            x = 14.0
        for text, tag in group:
            w = 26 + probe.textlength(text, font=f_ind) + 22
            if x + w > width - 14:
                lines.append([])
                x = 14.0
            lines[-1].append((x, text, tag))
            x += w
    return lines


def _draw_legend(
    d: ImageDraw.ImageDraw,
    title: str,
    lines: Sequence[Sequence[LegendEntry]],
    f_title: Any,
    f_ind: Any,
    f_let: Any,
) -> None:
    """Draw the header title and wrapped legend icons/labels."""
    d.text((14, 10), title, fill=(255, 255, 255), font=f_title)
    for k, line in enumerate(lines):
        y = 58 + 26 * k
        for x, text, tag in line:
            if tag is None:
                d.ellipse([x, y - 8, x + 16, y + 8], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
            elif tag in ("plateau", "island"):
                d.ellipse(
                    [x, y - 9, x + 18, y + 9],
                    outline=PLATEAU_RING if tag == "plateau" else ISLAND_RING,
                    width=3,
                )
            elif tag.startswith("site:"):
                d.ellipse([x, y - 9, x + 18, y + 9], fill=(255, 255, 255), outline=(0, 0, 0), width=2)
                let = SITES[tag[5:]][1]
                d.text((x + 9 - d.textlength(let, font=f_let) / 2, y - 9), let, fill=(0, 0, 0), font=f_let)
                d.text((x + 26, y - 10), text[2:], fill=(235, 235, 235), font=f_ind)
                continue
            elif tag.startswith("e:"):
                e = tag[2:]
                if e == "dead":
                    d.rectangle([x, y - 8, x + 18, y + 8], fill=(150, 60, 50))
                elif e in ("sea", "ridge"):
                    dashed(d, (x, y), (x + 20, y), SEA_LINK if e == "sea" else RIDGE_LINK, 4, 6, 4)
                elif e == "cross":
                    dashed(d, (x, y), (x + 20, y), CROSS_LINK, 3, 6, 4)
                elif e == "region":
                    d.line([(x, y), (x + 18, y)], fill=REGION_LINE, width=2)
                else:
                    col, wd = {
                        "ok": (EDGE_OK, 4),
                        "warn": (EDGE_WARN, 4),
                        "bad": (EDGE_BAD, 4),
                        "route": ((170, 170, 170), 2),
                        "chain": ((240, 180, 40), 2),
                    }[e]
                    d.line([(x, y), (x + 18, y)], fill=col, width=wd)
            else:
                draw_marker(d, x + 8, y, marker_kind(tag), INDUSTRIES[tag]["colour"], 7)
            d.text((x + 26, y - 10), text, fill=(235, 235, 235), font=f_ind)


def render(
    T: Terrain,
    towns: Sequence[Mapping[str, Any]],
    industries: Sequence[Mapping[str, Any]],
    path: str | os.PathLike[str],
    title: str,
    edges: Sequence[tuple[int, int]] = (),
    res: Sequence[Mapping[str, Any]] = (),
    links: Sequence[Mapping[str, Any]] = (),
    cov: Mapping[str, Any] | None = None,
    sites: Sequence[Mapping[str, Any]] = (),
    cross: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]]] = (),
) -> None:
    """Render the shaded placement preview PNG with header, legends, MST, chains, and labels."""
    step = max(1, math.ceil((T.n - 1) / 2048))           # preview <= ~2049 px
    regs = T.reg
    mp = _build_base_map(T, step, cov, regs)
    f_town, f_ind, f_title = _font(22, bold=True), _font(16), _font(24, bold=True)
    f_let = _font(15, bold=True)
    probe = ImageDraw.Draw(mp)
    lines = _build_legend_lines(probe, f_ind, mp.width, towns, industries, res, regs)
    top = 48 + 26 * len(lines)
    img = Image.new("RGB", (mp.width, mp.height + top), (20, 20, 20))
    img.paste(mp, (0, top))
    d = ImageDraw.Draw(img, "RGBA")

    def pxc(c: tuple[float, float]) -> tuple[float, float]:
        return (c[1] * DX / (PX_FINE * step), top + c[0] * DX / (PX_FINE * step))

    def px(x: float, y: float) -> tuple[float, float]:
        return ((x + T.half) / (PX_FINE * step), top + (T.half - y) / (PX_FINE * step))

    boxes: list[tuple[float, float, float, float]] = []

    def overlaps(b: tuple[float, float, float, float]) -> bool:
        return any(b[0] < c[2] and c[0] < b[2] and b[1] < c[3] and c[1] < b[3] for c in boxes)

    def label(x: float, y: float, r: float, text: str, font: Any, sw: int) -> None:
        """Right, left, above or below the marker, whichever is free first."""
        w, h = d.textlength(text, font=font), getattr(font, "size", 16) * 1.15
        cands = [
            (x + r + 4, y - h / 2),
            (x - r - 4 - w, y - h / 2),
            (x - w / 2, y - r - 2 - h),
            (x - w / 2, y + r + 2),
        ]
        cands = [(tx, ty) for tx, ty in cands if 2 <= tx and tx + w <= img.width - 2 and top <= ty]
        tx, ty = next(
            ((tx, ty) for tx, ty in cands if not overlaps((tx, ty, tx + w, ty + h))),
            cands[0] if cands else (x + r + 4, y - h / 2),
        )
        boxes.append((tx, ty, tx + w, ty + h))
        d.text((tx, ty), text, fill=(255, 255, 255), font=font, stroke_width=sw, stroke_fill=(0, 0, 0))

    for s in sites:                          # debug: all candidate sites
        x, y = pxc(s["ij"])
        d.ellipse([x - 7, y - 7, x + 7, y + 7], outline=(255, 255, 255, 140), width=1)
        d.text((x + 8, y - 8), SITES[s["kind"]][1], fill=(255, 255, 255, 160), font=f_ind)
    for ln in links:
        if ln["src"] is None or ln["kind"] != "input":
            continue
        col = INDUSTRIES[ln["dst"]]["colour"] if ln["dst"] in INDUSTRIES else (255, 255, 255)
        d.line([pxc(ln["src"]), pxc(ln["dst_ij"])], fill=tuple(col) + (150,), width=2)
    sup: dict[tuple[Any, int], list[tuple[int, int]]] = {}
    for ln, a, b in cross:
        if ln["kind"] == "input":
            dashed(d, pxc(ln["src"]), pxc(ln["dst_ij"]), CROSS_LINK + (230,), 3, 10, 6)
        else:
            sup.setdefault((ln["src"], b["id"]), []).append(ln["dst_ij"])
    for (src, _), dst in sup.items():
        dashed(
            d,
            pxc(src),
            pxc((sum(c[0] for c in dst) / len(dst), sum(c[1] for c in dst) / len(dst))),
            CROSS_LINK + (140,),
            2,
            6,
            6,
        )
    for r in regs:
        if r["kind"] == "islets":
            continue
        x, y = pxc(r["centre"])
        d.text(
            (x - d.textlength(r["name"], font=f_ind) / 2, y - 30), r["name"], fill=REGION_LINE,
            font=f_ind, stroke_width=2, stroke_fill=(0, 0, 0),
        )
    for (a, b), r in zip(edges, res):
        if r.get("sea"):
            dashed(
                d, px(towns[a]["x"], towns[a]["y"]), px(towns[b]["x"], towns[b]["y"]),
                (RIDGE_LINK if r.get("ridge") else SEA_LINK) + (230,), 4,
            )
            continue
        if r["path"]:
            d.line([pxc(c) for c in r["path"][::3]] + [pxc(r["path"][-1])], fill=(255, 255, 255, 110), width=2)
        col = EDGE_BAD if not r["ok"] else EDGE_WARN if r["warn"] else EDGE_OK
        d.line([px(towns[a]["x"], towns[a]["y"]), px(towns[b]["x"], towns[b]["y"])], fill=col + (230,), width=4)
    for t in towns:
        x, y = px(t["x"], t["y"])
        rf = TOWN["r_fp"] / (PX_FINE * step)
        d.ellipse([x - rf, y - rf, x + rf, y + rf], outline=(255, 255, 255), width=2)
    marks: list[tuple[float, float, float, str, Any, int]] = []
    for it in industries:
        x, y = px(it["x"], it["y"])
        if not INDUSTRIES[it["tag"]]["water"]:
            # Draw TF3 default street entrance direction tick (local -Y rotated by angle)
            a = float(it["angle"])
            dx_s, dy_s = math.sin(a), -math.cos(a)     # world (E, N)
            tx, ty = x + dx_s * 18.0, y - dy_s * 18.0  # screen (+x=E, +y=S)
            d.line([(x, y), (tx, ty)], fill=(255, 255, 120, 235), width=3)
            d.ellipse(
                [tx - 3, ty - 3, tx + 3, ty + 3],
                fill=(255, 255, 120, 255),
                outline=(0, 0, 0, 220),
                width=1,
            )
        if it["site"] in ("plateau", "island"):
            d.ellipse(
                [x - 17, y - 17, x + 17, y + 17],
                outline=PLATEAU_RING if it["site"] == "plateau" else ISLAND_RING,
                width=4,
            )
        draw_marker(d, x, y, marker_kind(it["tag"]), INDUSTRIES[it["tag"]]["colour"], 9)
        marks.append((x, y, 18 if it["site"] else 12, it.get("name") or INDUSTRIES[it["tag"]]["label"], f_ind, 2))
    for t in towns:
        x, y = px(t["x"], t["y"])
        s = sum(t["size"]) / 3
        rm = 9 + 4 * s
        d.ellipse([x - rm, y - rm, x + rm, y + rm], fill=(255, 255, 255), outline=(0, 0, 0), width=3)
        let = SITES[t["kind"]][1]
        d.text((x - d.textlength(let, font=f_let) / 2, y - 9), let, fill=(0, 0, 0), font=f_let)
        marks.insert(0, (x, y, rm, f"{t['name']} {s:.1f}", f_town, 3))
    boxes += [(x - r, y - r, x + r, y + r) for x, y, r, *_ in marks]
    for m in marks:                          # town labels first
        label(*m)
    _draw_legend(d, title, lines, f_title, f_ind, f_let)
    img.save(path)
