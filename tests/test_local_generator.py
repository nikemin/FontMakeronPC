"""Unit tests for charset presets, LocalMXFontGenerator routing, ASCII calibration, and balance tuning."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from fontTools.ttLib import TTFont
from PIL import Image

import app as main_app
from core.charset import (
    FULL_KOREAN_CHARSET_COUNT,
    KSX1001_HANGUL_COUNT,
    get_charset_by_preset,
    get_full_korean_charset,
    get_ksx1001_hangul,
)
from core.font_builder import build_ttf_from_pngs
from core.generator import (
    LocalMXFontGenerator,
    PassthroughGenerator,
    _calibrate_ai_threshold,
    _find_local_ascii_handwriting_font,
    _make_calibrated_ascii_font,
    _measure_median_stroke_radius,
    _render_ascii_glyph,
    _scale_match_samples,
    get_local_gpu_status,
)


def test_ksx1001_and_full_11317_charsets() -> None:
    ksx = get_ksx1001_hangul()
    assert len(ksx) == KSX1001_HANGUL_COUNT == 2350
    assert ksx[0] == "가" and ksx[-1] == "힝"

    full = get_full_korean_charset()
    assert len(full) == FULL_KOREAN_CHARSET_COUNT == 11317
    for ch in ("가", "힣", "뷁", "ㅋ", "ㅠ", "A", "z", "0", "_", "!"):
        assert ch in full
    assert len(get_charset_by_preset("ksx2350")) == 2350
    assert len(get_charset_by_preset("full_11317")) == 11317


def test_get_local_gpu_status_and_api_config() -> None:
    status = get_local_gpu_status()
    assert isinstance(status["available"], bool)
    assert isinstance(status["has_cuda"], bool)
    assert isinstance(status["cpu_only_torch"], bool)
    assert isinstance(status["device"], str)

    client = TestClient(main_app.app)
    res = client.get("/api/config")
    assert res.status_code == 200
    data = res.json()
    assert "local_ai" in data
    assert "suggested_sentences" in data


def test_get_font_generator_routing() -> None:
    assert isinstance(main_app.get_font_generator("passthrough"), PassthroughGenerator)

    gen_2350 = main_app.get_font_generator("ai_2350")
    assert isinstance(gen_2350, LocalMXFontGenerator)
    assert gen_2350.charset_preset == "ksx2350"
    assert gen_2350.unify_with_ai is False

    gen_full = main_app.get_font_generator("ai_11317", unify_with_ai=True)
    assert isinstance(gen_full, LocalMXFontGenerator)
    assert gen_full.charset_preset == "full_11317"
    assert gen_full.unify_with_ai is True


def test_scale_match_and_stroke_calibration() -> None:
    user_arr = np.full((128, 128), 255, dtype=np.uint8)
    user_arr[44:84, 44:84] = 0
    matched = _scale_match_samples({"가": Image.fromarray(user_arr, mode="L")}, out_size=128, target_fill=0.70)
    out_arr = np.asarray(matched["가"], dtype=np.uint8)
    ys = np.where(out_arr < 180)[0]
    assert 84 <= int(ys.max() - ys.min() + 1) <= 96

    gray = np.full((128, 128), 255, dtype=np.uint8)
    for y in range(24, 104):
        for x in range(52, 76):
            gray[y, x] = min(255, 60 + abs(x - 64) * 18)

    thick_thr, _ = _calibrate_ai_threshold([gray], target_radius_256=14.0)
    thin_thr, _ = _calibrate_ai_threshold([gray], target_radius_256=3.0)
    assert thick_thr > thin_thr
    assert _measure_median_stroke_radius([np.where(gray < 150, 0, 255).astype(np.uint8)]) > 0


def test_all_94_ascii_glyphs_no_clipping_and_vectorize_cleanly(tmp_path: Path) -> None:
    font_path = _find_local_ascii_handwriting_font()
    assert font_path is not None

    cal_font = _make_calibrated_ascii_font(font_path, target_cap_height=136, baseline_y=198, size=256)
    glyph_dir = tmp_path / "glyphs"
    glyph_dir.mkdir()

    hangul = np.full((256, 256), 255, dtype=np.uint8)
    hangul[38:218, 38:218] = 0
    hangul[78:178, 78:178] = 255
    Image.fromarray(hangul, mode="L").save(glyph_dir / f"uni{ord('가'):04X}.png")

    for cp in range(0x21, 0x7F):
        ch = chr(cp)
        img = _render_ascii_glyph(ch, cal_font, size=256, baseline_y=198)
        ys = np.where(np.asarray(img, dtype=np.uint8) < 180)[0]
        assert ys.size > 0
        assert int(ys.min()) >= 2 and int(ys.max()) <= 253
        img.save(glyph_dir / f"uni{cp:04X}.png")

    built = build_ttf_from_pngs(glyph_dir, tmp_path / "ascii.ttf", font_name="AsciiCheck", auto_scale=True, max_workers=4)
    assert built.failed_chars == []
    assert "_" in built.included_chars
    assert built.glyph_count == 95


def test_hangul_semi_proportional_spacing(tmp_path: Path) -> None:
    glyph_dir = tmp_path / "spacing"
    glyph_dir.mkdir()
    for ch, x0, x1 in [("가", 40, 216), ("나", 40, 216), ("다", 40, 216), ("강", 85, 171)]:
        arr = np.full((256, 256), 255, dtype=np.uint8)
        arr[40:216, x0:x1] = 0
        arr[70:186, x0 + 20 : x1 - 20] = 255
        Image.fromarray(arr, mode="L").save(glyph_dir / f"uni{ord(ch):04X}.png")

    ttf_path = tmp_path / "spacing.ttf"
    build_ttf_from_pngs(glyph_dir, ttf_path, font_name="SpacingTest", auto_scale=True)
    hmtx = TTFont(str(ttf_path))["hmtx"].metrics
    assert hmtx[f"uni{ord('강'):04X}"][0] / hmtx[f"uni{ord('가'):04X}"][0] >= 0.72


def test_jamo_style_weights_prioritize_matching_components() -> None:
    from core.generator import _compute_jamo_style_weights, _decompose_hangul

    assert _decompose_hangul("가") == (0, 0, 0)
    assert _decompose_hangul("A") is None

    refs = ["강", "봄", "숲"]
    w = _compute_jamo_style_weights(["각"], refs)[0]
    assert np.isclose(w.sum(), 1.0)
    # '각' shares 초성 ㄱ + 중성 ㅏ with '강', so '강' must dominate over '봄'/'숲'
    assert w[0] > w[1] * 5.0 and w[0] > w[2] * 5.0

    gen_no_adapt = main_app.get_font_generator("ai_2350", style_adapt=False)
    assert isinstance(gen_no_adapt, LocalMXFontGenerator)
    assert gen_no_adapt.style_adapt is False

