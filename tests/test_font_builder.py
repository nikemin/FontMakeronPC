"""Unit tests for core/font_builder.py including hollow counter (ㅇ/ㅁ) rendering verification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from core.font_builder import build_ttf_from_pngs, png_to_svg
from core.preprocess import save_image_safe


def test_build_ttf_preserves_hollow_counter_and_renders_via_pillow(tmp_path: Path) -> None:
    """Verify that a hollow square glyph (ㅁ) keeps its white interior hole when rendered."""
    glyph_dir = tmp_path / "glyphs"
    glyph_dir.mkdir()

    # Create a hollow square PNG for 'ㅁ' (U+3141) and a solid bar for 'ㅣ' (U+3163)
    hollow = np.full((256, 256), 255, dtype=np.uint8)
    hollow[40:216, 40:216] = 0
    hollow[84:172, 84:172] = 255
    hollow_path = glyph_dir / f"uni{ord('ㅁ'):04X}.png"
    save_image_safe(hollow, hollow_path)

    bar = np.full((256, 256), 255, dtype=np.uint8)
    bar[40:216, 110:146] = 0
    bar_path = glyph_dir / f"uni{ord('ㅣ'):04X}.png"
    save_image_safe(bar, bar_path)

    svg_path = tmp_path / "svg" / "uni3141.svg"
    png_to_svg(hollow_path, svg_path)
    assert svg_path.is_file()
    assert "<path" in svg_path.read_text(encoding="utf-8")

    ttf_path = tmp_path / "output" / "HollowTest.ttf"
    res = build_ttf_from_pngs(glyph_dir, ttf_path, font_name="HollowTest")
    assert res.ttf_path.is_file()
    assert res.glyph_count == 2
    assert set(res.included_chars) == {"ㅁ", "ㅣ"}

    # Verify TrueType tables via fontTools
    with TTFont(str(ttf_path)) as tt:
        cmap = tt.getBestCmap()
        assert ord("ㅁ") in cmap
        assert ord("ㅣ") in cmap
        assert 0x0020 in cmap
        glyf = tt["glyf"]
        assert glyf[cmap[ord("ㅁ")]].numberOfContours >= 2  # outer + inner hole
        assert glyf[cmap[ord("ㅣ")]].numberOfContours >= 1

    # Render 'ㅁ' with Pillow FreeType rasterizer and verify the center hole is white!
    pil_font = ImageFont.truetype(str(ttf_path), size=160)
    canvas = Image.new("L", (240, 240), color=255)
    draw = ImageDraw.Draw(canvas)
    draw.text((30, 30), "ㅁ", font=pil_font, fill=0)
    arr = np.asarray(canvas)

    black_ys, black_xs = np.where(arr < 128)
    assert len(black_xs) > 500, "Rendered glyph must contain visible black ink pixels"

    # Center of the rendered bounding box must be white (hollow interior preserved!)
    cx = int(round((black_xs.min() + black_xs.max()) / 2))
    cy = int(round((black_ys.min() + black_ys.max()) / 2))
    center_patch = arr[cy - 4 : cy + 5, cx - 4 : cx + 5]
    assert float(center_patch.mean()) > 200.0, (
        f"Expected white hollow center in 'ㅁ', got mean pixel value {center_patch.mean():.1f}"
    )
