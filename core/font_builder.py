"""Vectorization (PNG -> SVG via vtracer) and TrueType font (.ttf) builder via fontTools.

Handles hollow Korean glyph counters (e.g., ㅇ, ㅁ, ㅎ, ㅂ) by preserving compound SVG paths
and normalizing TrueType winding order (outer contours CW, inner holes CCW), while keeping
consistent vertical baselines and computing clean horizontal sidebearings.
"""

from __future__ import annotations

import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import vtracer
from fontTools.fontBuilder import FontBuilder
from fontTools.misc.transform import Transform
from fontTools.pens.areaPen import AreaPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.recordingPen import RecordingPen
from fontTools.pens.reverseContourPen import ReverseContourPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.svgLib.path import parse_path
from fontTools.ttLib.tables._g_l_y_f import Glyph

from core.exceptions import FontBuildError

UNITS_PER_EM = 1000
ASCENDER = 800
DESCENDER = -200
DEFAULT_SPACE_WIDTH = 500
DEFAULT_SIDEBEARING = 70
MIN_ADVANCE_WIDTH = 300
MAX_CU2QU_ERROR = 1.0

_UNI_FILENAME_RE = re.compile(r"^uni([0-9A-Fa-f]{4,6})$")
_TRANSLATE_RE = re.compile(
    r"translate\(\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)(?:[\s,]+([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?))?\s*\)"
)


@dataclass
class FontBuildResult:
    """Result metadata from building a TrueType font."""

    ttf_path: Path
    svg_dir: Path
    font_name: str
    glyph_count: int
    included_chars: list[str] = field(default_factory=list)
    failed_chars: list[str] = field(default_factory=list)


def png_to_svg(png_path: Path, svg_path: Path) -> Path:
    """Vectorize a binary black-on-white glyph PNG into an SVG file using vtracer."""
    if not png_path.is_file():
        raise FontBuildError(f"글리프 PNG 파일을 찾을 수 없습니다: {png_path.name}")

    svg_path.parent.mkdir(parents=True, exist_ok=True)
    png_bytes = png_path.read_bytes()

    try:
        if hasattr(vtracer, "Config") and hasattr(vtracer, "convert_bytes"):
            # vtracer >= 1.0 API (in-memory, Windows Unicode path safe)
            cfg = vtracer.Config.bw()
            cfg.mode = "spline"
            cfg.filter_speckle = 4
            cfg.corner_threshold = 60
            cfg.length_threshold = 4.0
            cfg.splice_threshold = 45
            svg_text = vtracer.convert_bytes(png_bytes, config=cfg, format="png")
            svg_path.write_text(svg_text, encoding="utf-8")
        elif hasattr(vtracer, "convert_image_to_svg_py"):
            # Legacy vtracer 0.6.x fallback
            vtracer.convert_image_to_svg_py(
                str(png_path),
                str(svg_path),
                colormode="binary",
                hierarchical="stacked",
                mode="spline",
                filter_speckle=4,
            )
        else:
            raise FontBuildError("지원되지 않는 vtracer 버전입니다.")
    except FontBuildError:
        raise
    except Exception as exc:
        raise FontBuildError(
            f"SVG 벡터화 중 오류가 발생했습니다({png_path.name}).",
            details={"file": png_path.name, "reason": str(exc)},
        ) from exc

    return svg_path


def _is_dark_fill(fill_value: str | None) -> bool:
    """Return True if an SVG fill attribute represents black/dark ink (not white background)."""
    if not fill_value:
        return True
    val = fill_value.strip().lower()
    if val in ("none", "transparent", "white", "#fff", "#ffffff"):
        return False
    if val.startswith("#") and len(val) == 7:
        try:
            r = int(val[1:3], 16)
            g = int(val[3:5], 16)
            b = int(val[5:7], 16)
            return (r + g + b) / 3.0 < 128.0
        except ValueError:
            return True
    return True


def _parse_svg_dimensions(root: ET.Element) -> tuple[float, float]:
    """Extract SVG width and height from attributes or viewBox."""
    w_attr = root.attrib.get("width")
    h_attr = root.attrib.get("height")
    if w_attr and h_attr:
        try:
            w = float(re.sub(r"[^0-9.\-+eE]", "", w_attr))
            h = float(re.sub(r"[^0-9.\-+eE]", "", h_attr))
            if w > 0 and h > 0:
                return w, h
        except ValueError:
            pass

    view_box = root.attrib.get("viewBox")
    if view_box:
        parts = [float(p) for p in re.split(r"[\s,]+", view_box.strip()) if p]
        if len(parts) == 4 and parts[2] > 0 and parts[3] > 0:
            return parts[2], parts[3]

    return 256.0, 256.0


def _parse_translate(transform_attr: str | None) -> tuple[float, float]:
    if not transform_attr:
        return 0.0, 0.0
    m = _TRANSLATE_RE.search(transform_attr)
    if not m:
        return 0.0, 0.0
    tx = float(m.group(1))
    ty = float(m.group(2)) if m.group(2) is not None else 0.0
    return tx, ty


TARGET_BODY_HEIGHT_UPM = 740.0
TARGET_OPTICAL_CENTER_Y = 320.0
MAX_GLYPH_HEIGHT_UPM = 940.0


@dataclass
class _ParsedSvgGlyph:
    codepoint: int
    glyph_name: str
    char: str
    recording: RecordingPen
    svg_h: float
    bounds: tuple[float, float, float, float]  # (xMin, yMin, xMax, yMax) in SVG Y-down


def _parse_svg_recording(svg_path: Path) -> tuple[RecordingPen, float, tuple[float, float, float, float]] | None:
    """Parse dark ink paths from an SVG file into a RecordingPen and measure raw SVG bounds."""
    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    _svg_w, svg_h = _parse_svg_dimensions(root)

    raw_recording = RecordingPen()
    found_path = False

    for elem in root.iter():
        tag = elem.tag.split("}")[-1]
        if tag != "path":
            continue
        if not _is_dark_fill(elem.attrib.get("fill")):
            continue
        d_attr = elem.attrib.get("d", "").strip()
        if not d_attr:
            continue

        tx, ty = _parse_translate(elem.attrib.get("transform"))
        if tx != 0.0 or ty != 0.0:
            tpen = TransformPen(raw_recording, Transform(1, 0, 0, 1, tx, ty))
            parse_path(d_attr, tpen)
        else:
            parse_path(d_attr, raw_recording)
        found_path = True

    if not found_path or not raw_recording.value:
        return None

    bounds_pen = BoundsPen(None)
    raw_recording.replay(bounds_pen)
    if bounds_pen.bounds is None:
        return None

    x_min, y_min, x_max, y_max = bounds_pen.bounds
    if (x_max - x_min) <= 1.0 or (y_max - y_min) <= 1.0:
        return None

    return raw_recording, svg_h, (x_min, y_min, x_max, y_max)


def _recording_to_tt_glyph(
    raw_recording: RecordingPen,
    raw_bounds: tuple[float, float, float, float],
    *,
    scale: float,
    y_offset: float | None = None,
    target_center_y: float = TARGET_OPTICAL_CENTER_Y,
    sidebearing: int = DEFAULT_SIDEBEARING,
    min_advance_width: int = MIN_ADVANCE_WIDTH,
    target_advance_width: int | None = None,
) -> tuple[Glyph, int, int] | None:
    """Transform a recorded SVG glyph into TrueType coordinates with normalized winding order."""
    x_min, y_min, x_max, y_max = raw_bounds
    ink_width_upm = (x_max - x_min) * scale
    if ink_width_upm <= 1.0:
        return None

    natural_advance = max(
        min_advance_width,
        int(round(ink_width_upm + 2 * sidebearing)),
    )
    if target_advance_width is not None:
        advance_width = max(
            min_advance_width,
            int(round(ink_width_upm + sidebearing)),
            int(target_advance_width),
        )
        effective_lsb = max(
            sidebearing // 2,
            int(round((advance_width - ink_width_upm) / 2.0)),
        )
    else:
        advance_width = natural_advance
        effective_lsb = int(round(sidebearing))

    # Shift horizontally so the glyph starts cleanly at `effective_lsb`
    dx = float(effective_lsb) - (x_min * scale)
    if y_offset is None:
        glyph_cy = (y_min + y_max) / 2.0
        effective_y_offset = target_center_y + (glyph_cy * scale)
    else:
        effective_y_offset = y_offset
    final_transform = Transform(scale, 0, 0, -scale, dx, effective_y_offset)

    tt_recording = RecordingPen()
    raw_recording.replay(TransformPen(tt_recording, final_transform))

    # TrueType non-zero winding rule expects CW outer contours (negative area in AreaPen)
    # and CCW inner holes (positive area). Total signed area of outer - holes must be < 0.
    area_pen = AreaPen()
    tt_recording.replay(area_pen)
    needs_reverse = area_pen.value > 0

    tt_pen = TTGlyphPen(None)
    cu2qu_pen = Cu2QuPen(tt_pen, max_err=MAX_CU2QU_ERROR, reverse_direction=False)
    target_pen = ReverseContourPen(cu2qu_pen) if needs_reverse else cu2qu_pen
    tt_recording.replay(target_pen)

    glyph = tt_pen.glyph()
    if glyph.numberOfContours == 0:
        return None

    return glyph, advance_width, effective_lsb


def _make_notdef_glyph(ascender: int = ASCENDER, descender: int = DESCENDER) -> Glyph:
    """Create a standard hollow rectangle .notdef glyph (outer CW, inner CCW)."""
    pen = TTGlyphPen(None)
    pen.moveTo((60, descender + 60))
    pen.lineTo((60, ascender - 60))
    pen.lineTo((440, ascender - 60))
    pen.lineTo((440, descender + 60))
    pen.closePath()
    pen.moveTo((120, descender + 120))
    pen.lineTo((380, descender + 120))
    pen.lineTo((380, ascender - 120))
    pen.lineTo((120, ascender - 120))
    pen.closePath()
    return pen.glyph()


def _make_empty_glyph() -> Glyph:
    pen = TTGlyphPen(None)
    return pen.glyph()


def _sanitize_font_name(name: str) -> tuple[str, str]:
    """Return (display_family_name, ascii_postscript_name)."""
    display = name.strip() or "FontMakeronPC"
    ps_name = re.sub(r"[^A-Za-z0-9]", "", display)
    if not ps_name:
        ps_name = "FontMakeronPC"
    return display, ps_name[:32]


def _is_ascii_printable(codepoint: int) -> bool:
    return 0x21 <= codepoint <= 0x7E


def _compute_global_scale_and_offset(
    parsed_glyphs: list[_ParsedSvgGlyph],
    *,
    auto_scale: bool = True,
    target_body_height: float = TARGET_BODY_HEIGHT_UPM,
    target_center_y: float = TARGET_OPTICAL_CENTER_Y,
) -> tuple[float, float]:
    """Compute a single uniform scale & vertical offset for all glyphs on the sheet.

    Uses Hangul/non-ASCII glyphs for median height calculation when present so small
    ASCII punctuation (`.`, `,`, `-`) does not skew the global font scale.
    """
    svg_h = parsed_glyphs[0].svg_h
    em_height = float(ASCENDER - DESCENDER)
    base_scale = em_height / svg_h

    if not auto_scale:
        return base_scale, float(ASCENDER)

    metric_glyphs = [g for g in parsed_glyphs if not _is_ascii_printable(g.codepoint)]
    if not metric_glyphs:
        metric_glyphs = parsed_glyphs

    heights = sorted(g.bounds[3] - g.bounds[1] for g in metric_glyphs)
    centers_y = sorted((g.bounds[1] + g.bounds[3]) / 2.0 for g in metric_glyphs)
    mid = len(heights) // 2
    median_h = heights[mid]
    # Use 98th percentile for max_h so a single outlier glyph never shrinks the entire font
    p98_h = heights[min(len(heights) - 1, int(len(heights) * 0.98))]
    median_cy = centers_y[mid]

    if median_h <= 1.0:
        return base_scale, float(ASCENDER)

    scale = target_body_height / median_h
    if p98_h * scale > MAX_GLYPH_HEIGHT_UPM:
        scale = MAX_GLYPH_HEIGHT_UPM / p98_h
    scale = max(scale, base_scale)

    y_offset = target_center_y + (median_cy * scale)
    return scale, y_offset


def _vectorize_and_parse_one(
    png_path: Path,
    svg_dir: Path,
) -> tuple[str, _ParsedSvgGlyph | None]:
    """Worker function for multicore PNG -> SVG vectorization and SVG path parsing."""
    match = _UNI_FILENAME_RE.match(png_path.stem)
    if not match:
        return "", None
    codepoint = int(match.group(1), 16)
    glyph_name = f"uni{codepoint:04X}"
    char = chr(codepoint)

    svg_path = svg_dir / f"{glyph_name}.svg"
    try:
        png_to_svg(png_path, svg_path)
        parsed = _parse_svg_recording(svg_path)
        if parsed is None:
            return char, None
        recording, svg_h, bounds = parsed
        return char, _ParsedSvgGlyph(
            codepoint=codepoint,
            glyph_name=glyph_name,
            char=char,
            recording=recording,
            svg_h=svg_h,
            bounds=bounds,
        )
    except Exception:
        return char, None


def build_ttf_from_pngs(
    glyph_png_dir: Path,
    output_ttf_path: Path,
    *,
    font_name: str = "FontMakeronPC",
    svg_dir: Path | None = None,
    sidebearing: int = DEFAULT_SIDEBEARING,
    auto_scale: bool = True,
    max_workers: int | None = None,
) -> FontBuildResult:
    """Vectorize all `uniXXXX.png` files in parallel across CPU cores and package into `.ttf`."""
    if svg_dir is None:
        svg_dir = output_ttf_path.parent / "svg"
    svg_dir.mkdir(parents=True, exist_ok=True)
    output_ttf_path.parent.mkdir(parents=True, exist_ok=True)

    png_files = sorted(glyph_png_dir.glob("uni*.png"))
    if not png_files:
        raise FontBuildError("벡터화할 글리프 PNG 파일이 없습니다.")

    # Pass 1: multicore parallel PNG -> SVG (Rust vtracer releases the GIL) & SVG parsing
    worker_count = max_workers or min(32, max(1, (os.cpu_count() or 2)))
    parsed_glyphs: list[_ParsedSvgGlyph] = []
    failed_chars: list[str] = []

    if worker_count > 1 and len(png_files) > 8:
        with ThreadPoolExecutor(max_workers=worker_count) as pool:
            futures = [pool.submit(_vectorize_and_parse_one, p, svg_dir) for p in png_files]
            for fut in futures:
                ch, parsed = fut.result()
                if not ch:
                    continue
                if parsed is None:
                    failed_chars.append(ch)
                else:
                    parsed_glyphs.append(parsed)
    else:
        for p in png_files:
            ch, parsed = _vectorize_and_parse_one(p, svg_dir)
            if not ch:
                continue
            if parsed is None:
                failed_chars.append(ch)
            else:
                parsed_glyphs.append(parsed)

    if not parsed_glyphs:
        raise FontBuildError(
            "유효한 벡터 글리프를 하나도 생성하지 못했습니다. 글씨가 너무 흐리거나 작지 않은지 확인해 주세요."
        )

    # Pass 2: compute uniform sheet-wide scale & build TrueType glyphs
    global_scale, global_y_offset = _compute_global_scale_and_offset(
        parsed_glyphs,
        auto_scale=auto_scale,
    )

    # Compute median Hangul syllable advance width for semi-proportional spacing rhythm
    hangul_widths_upm = sorted(
        (g.bounds[2] - g.bounds[0]) * global_scale
        for g in parsed_glyphs
        if 0xAC00 <= g.codepoint <= 0xD7A3
    )
    median_hangul_adv: float | None = None
    if len(hangul_widths_upm) >= 4:
        median_hangul_adv = hangul_widths_upm[len(hangul_widths_upm) // 2] + 2.0 * sidebearing

    glyph_order: list[str] = [".notdef", "space"]
    glyf_table: dict[str, Glyph] = {
        ".notdef": _make_notdef_glyph(),
        "space": _make_empty_glyph(),
    }
    hmtx_table: dict[str, tuple[int, int]] = {
        ".notdef": (500, 60),
        "space": (DEFAULT_SPACE_WIDTH, 0),
    }
    cmap_table: dict[int, str] = {0x0020: "space"}
    included_chars: list[str] = []

    for item in parsed_glyphs:
        try:
            is_ascii = _is_ascii_printable(item.codepoint)
            is_hangul = 0xAC00 <= item.codepoint <= 0xD7A3
            # Keep ASCII baseline-aligned (so '.', ',', 'g', 'y', quotes sit properly)
            # while optically centering Hangul/Jamo glyphs on the Korean midline.
            glyph_y_offset = global_y_offset if (is_ascii or not auto_scale) else None
            glyph_sb = max(35, sidebearing // 2) if is_ascii else sidebearing
            glyph_min_adv = 150 if is_ascii else MIN_ADVANCE_WIDTH

            target_adv: int | None = None
            if is_hangul and median_hangul_adv is not None and auto_scale:
                natural_adv = (item.bounds[2] - item.bounds[0]) * global_scale + 2.0 * glyph_sb
                target_adv = int(round(0.40 * natural_adv + 0.60 * median_hangul_adv))

            built = _recording_to_tt_glyph(
                item.recording,
                item.bounds,
                scale=global_scale,
                y_offset=glyph_y_offset,
                sidebearing=glyph_sb,
                min_advance_width=glyph_min_adv,
                target_advance_width=target_adv,
            )
            if built is None:
                failed_chars.append(item.char)
                continue

            glyph, advance_width, lsb = built
            glyph_order.append(item.glyph_name)
            glyf_table[item.glyph_name] = glyph
            hmtx_table[item.glyph_name] = (advance_width, lsb)
            cmap_table[item.codepoint] = item.glyph_name
            included_chars.append(item.char)
        except Exception:
            failed_chars.append(item.char)

    if not included_chars:
        raise FontBuildError(
            "유효한 벡터 글리프를 하나도 생성하지 못했습니다. 글씨가 너무 흐리거나 작지 않은지 확인해 주세요."
        )

    display_name, ps_name = _sanitize_font_name(font_name)

    try:
        fb = FontBuilder(UNITS_PER_EM, isTTF=True)
        fb.setupGlyphOrder(glyph_order)
        fb.setupCharacterMap(cmap_table)
        fb.setupGlyf(glyf_table)
        fb.setupHorizontalMetrics(hmtx_table)
        fb.setupHorizontalHeader(ascent=ASCENDER, descent=DESCENDER)
        fb.setupNameTable(
            {
                "familyName": display_name,
                "styleName": "Regular",
                "uniqueFontIdentifier": f"1.000;MFM;{ps_name}-Regular",
                "fullName": f"{display_name} Regular",
                "version": "Version 1.000",
                "psName": f"{ps_name}-Regular",
            }
        )
        fb.setupOS2(
            sTypoAscender=ASCENDER,
            sTypoDescender=DESCENDER,
            sTypoLineGap=0,
            usWinAscent=ASCENDER,
            usWinDescent=abs(DESCENDER),
        )
        fb.setupPost()
        fb.setupMaxp()

        font = fb.font
        font.save(str(output_ttf_path))
        font.close()
    except Exception as exc:
        raise FontBuildError(
            "TTF 폰트 파일 패키징 중 오류가 발생했습니다.",
            details={"reason": str(exc)},
        ) from exc

    return FontBuildResult(
        ttf_path=output_ttf_path,
        svg_dir=svg_dir,
        font_name=display_name,
        glyph_count=len(included_chars),
        included_chars=included_chars,
        failed_chars=failed_chars,
    )
