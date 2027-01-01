"""End-to-end tests for Freehand Mode (no A4 grid / no ArUco markers) using RapidOCR."""

from __future__ import annotations

import shutil
from pathlib import Path

from fastapi.testclient import TestClient
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

import app as app_module


def _find_korean_test_font() -> str | None:
    for p in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
    ):
        if Path(p).is_file():
            return p
    return None


def _make_blank_paper_note(output_path: Path, lines: list[str]) -> Path:
    font_path = _find_korean_test_font()
    assert font_path is not None, "Korean test font required for freehand OCR test"
    pil_font = ImageFont.truetype(font_path, size=86)

    img = Image.new("RGB", (1280, 520), color=(252, 251, 248))
    draw = ImageDraw.Draw(img)
    y = 65
    for line in lines:
        draw.text((80, y), line, font=pil_font, fill=(20, 20, 25))
        y += 145
    img.save(output_path)
    return output_path


def test_freehand_analyze_review_and_generate_ttf(tmp_path: Path) -> None:
    client = TestClient(app_module.app)

    note_path = _make_blank_paper_note(
        tmp_path / "notebook_photo.jpg",
        ["안녕하세요 좋은 날", "한글 사랑 한글"],
    )

    session_id = None
    job_id = None
    try:
        # 1. Analyze blank-paper photo via RapidOCR Korean
        with note_path.open("rb") as f:
            res = client.post(
                "/api/freehand/analyze",
                data={"stroke_weight": "medium"},
                files={"file": ("note.jpg", f, "image/jpeg")},
            )
        assert res.status_code == 200, res.text
        data = res.json()
        session_id = data["session_id"]
        items = data["items"]
        assert len(items) >= 10

        # Duplicate '한', '글' should be deduplicated automatically
        selected_chars = [it["char"] for it in items if it["selected"]]
        assert len(selected_chars) == len(set(selected_chars))
        assert "한" in selected_chars
        assert "글" in selected_chars

        # 2. Verify crop thumbnail endpoint
        first_preview = items[0]["preview_url"]
        res_crop = client.get(first_preview)
        assert res_crop.status_code == 200
        assert res_crop.headers["content-type"] == "image/png"

        # 3. Generate TTF from approved selections
        selections = [
            {"crop_id": it["crop_id"], "char": it["char"]}
            for it in items
            if it["selected"] and it["char"]
        ]
        res_gen = client.post(
            f"/api/freehand/{session_id}/generate",
            json={
                "font_name": "FreehandTestFont",
                "mode": "passthrough",
                "selections": selections,
            },
        )
        assert res_gen.status_code == 200, res_gen.text
        gen_data = res_gen.json()
        job_id = gen_data["job_id"]
        assert gen_data["glyph_count"] == len(selections)
        assert gen_data["source_mode"] == "freehand"

        # 4. Download & validate generated .ttf
        res_ttf = client.get(gen_data["ttf_url"])
        assert res_ttf.status_code == 200
        ttf_file = tmp_path / "freehand.ttf"
        ttf_file.write_bytes(res_ttf.content)
        with TTFont(str(ttf_file)) as tt:
            cmap = tt.getBestCmap()
            assert ord("한") in cmap
            assert ord("글") in cmap
    finally:
        if session_id:
            shutil.rmtree(app_module.WORKSPACE_DIR / session_id, ignore_errors=True)
        if job_id:
            shutil.rmtree(app_module.WORKSPACE_DIR / job_id, ignore_errors=True)
