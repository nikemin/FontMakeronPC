"""FastAPI entrypoint for FontMakeronPC (v1.0 — Freehand OCR + Local PC GPU AI)."""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from core.exceptions import EmptySheetError, InvalidImageError, MyFontMakerError
from core.font_builder import build_ttf_from_pngs
from core.freehand import FREEHAND_SUGGESTED_SENTENCES, analyze_freehand_image
from core.generator import (
    BaseFontGenerator,
    LocalMXFontGenerator,
    PassthroughGenerator,
    get_local_gpu_status,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
WORKSPACE_DIR = BASE_DIR / "workspace"
WORKSPACE_DIR.mkdir(parents=True, exist_ok=True)

_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{6,64}$")
_SAFE_CROP_ID_RE = re.compile(r"^c\d{3,4}$")
_SAFE_FONT_FILE_RE = re.compile(r"^[a-zA-Z0-9_-]+\.ttf$")
_ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
_ALLOWED_STROKE_WEIGHTS = {"normal", "medium", "bold"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_WORKSPACE_DIRS = 20

app = FastAPI(
    title="FontMakeronPC",
    description="손글씨 사진 한 장으로 내 PC GPU에서 바로 만드는 한글 TrueType(.ttf) 폰트",
    version="1.0.0",
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _cleanup_old_workspace_dirs(*, keep: int = MAX_WORKSPACE_DIRS, exclude: set[str] | None = None) -> None:
    """Keep workspace disk usage bounded by removing oldest session/job directories."""
    protected = exclude or set()
    dirs = [
        p for p in WORKSPACE_DIR.iterdir()
        if p.is_dir() and p.name not in protected
    ]
    if len(dirs) <= keep:
        return
    dirs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    for stale_dir in dirs[keep:]:
        shutil.rmtree(stale_dir, ignore_errors=True)


def get_font_generator(
    mode: str = "passthrough",
    *,
    unify_with_ai: bool = False,
    style_adapt: bool = True,
) -> BaseFontGenerator:
    """Resolve the active glyph generator backend (Passthrough or LocalMXFontGenerator)."""
    normalized_mode = (mode or "passthrough").strip().lower()
    if normalized_mode == "ai_2350":
        return LocalMXFontGenerator(
            charset_preset="ksx2350",
            unify_with_ai=unify_with_ai,
            style_adapt=style_adapt,
        )
    if normalized_mode == "ai_11317":
        return LocalMXFontGenerator(
            charset_preset="full_11317",
            unify_with_ai=unify_with_ai,
            style_adapt=style_adapt,
        )
    return PassthroughGenerator()


def _safe_ttf_filename(font_name: str) -> str:
    ascii_stem = re.sub(r"[^A-Za-z0-9_-]", "", font_name.strip())
    if not ascii_stem:
        ascii_stem = "MyHandwriting"
    return f"{ascii_stem[:32]}.ttf"


@app.exception_handler(MyFontMakerError)
async def handle_pipeline_error(_request: Request, exc: MyFontMakerError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.to_dict())


@app.get("/", include_in_schema=False)
def serve_index() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend not found")
    return FileResponse(index_path)


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/config")
def get_public_config() -> dict[str, Any]:
    """Expose local GPU status and UI defaults."""
    return {
        "local_ai": get_local_gpu_status(),
        "default_stroke_weight": "medium",
        "suggested_sentences": FREEHAND_SUGGESTED_SENTENCES,
    }


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str) -> dict[str, Any]:
    if not _SAFE_ID_RE.match(job_id):
        raise HTTPException(status_code=400, detail="유효하지 않은 작업 ID입니다.")
    status_path = WORKSPACE_DIR / job_id / "status.json"
    if not status_path.is_file():
        raise HTTPException(status_code=404, detail="작업을 찾을 수 없습니다.")
    return json.loads(status_path.read_text(encoding="utf-8"))


@app.get("/api/fonts/{job_id}/{filename}")
def download_font(job_id: str, filename: str) -> FileResponse:
    if not _SAFE_ID_RE.match(job_id) or not _SAFE_FONT_FILE_RE.match(filename):
        raise HTTPException(status_code=400, detail="유효하지 않은 폰트 경로입니다.")
    ttf_path = (WORKSPACE_DIR / job_id / "output" / filename).resolve()
    workspace_root = WORKSPACE_DIR.resolve()
    if workspace_root not in ttf_path.parents or not ttf_path.is_file():
        raise HTTPException(status_code=404, detail="폰트 파일을 찾을 수 없습니다.")
    return FileResponse(
        ttf_path,
        media_type="font/ttf",
        filename=filename,
        headers={"Cache-Control": "no-store"},
    )


class FreehandSelectionItem(BaseModel):
    crop_id: str
    char: str


class FreehandGenerateRequest(BaseModel):
    font_name: str = "MyHandwriting"
    mode: str = "passthrough"
    unify_with_ai: bool = False
    style_adapt: bool = True
    selections: list[FreehandSelectionItem]


@app.post("/api/freehand/analyze")
def analyze_freehand(
    file: UploadFile = File(...),
    known_text: str | None = Form(default=None),
    stroke_weight: str = Form(default="medium"),
) -> dict[str, Any]:
    """Extract individual Korean syllable crops from any blank-paper handwriting photo via RapidOCR."""
    orig_name = file.filename or "freehand.jpg"
    ext = Path(orig_name).suffix.lower() or ".jpg"
    if ext not in _ALLOWED_IMAGE_EXTS:
        raise InvalidImageError(
            "지원하지 않는 파일 형식입니다. JPG, PNG, WEBP 이미지를 업로드해 주세요.",
            details={"filename": orig_name},
        )

    raw_bytes = file.file.read(MAX_UPLOAD_BYTES + 1)
    if not raw_bytes:
        raise InvalidImageError("업로드된 파일이 비어 있습니다.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise InvalidImageError(
            f"파일 크기가 너무 큽니다. 최대 {MAX_UPLOAD_BYTES // (1024 * 1024)}MB 이하의 이미지를 업로드해 주세요.",
            status_code=413,
        )

    weight = stroke_weight.strip().lower()
    if weight not in _ALLOWED_STROKE_WEIGHTS:
        weight = "medium"

    session_id = f"fh_{uuid.uuid4().hex[:10]}"
    _cleanup_old_workspace_dirs(exclude={session_id})
    session_dir = WORKSPACE_DIR / session_id
    crops_dir = session_dir / "crops"
    session_dir.mkdir(parents=True, exist_ok=True)

    input_path = session_dir / f"input{ext}"
    input_path.write_bytes(raw_bytes)

    analysis = analyze_freehand_image(
        input_path,
        crops_dir,
        session_id,
        known_text=known_text,
        stroke_weight=weight,
    )

    items_public = [item.to_public_dict(session_id) for item in analysis.items]
    unique_selected = len({item.char for item in analysis.items if item.selected and item.char})

    return {
        "session_id": session_id,
        "detected_lines": analysis.detected_lines,
        "items": items_public,
        "total_extracted": len(items_public),
        "unique_selected_count": unique_selected,
        "warnings": analysis.warnings,
        "suggested_sentences": FREEHAND_SUGGESTED_SENTENCES,
    }


@app.get("/api/freehand/{session_id}/crop/{crop_id}.png")
def get_freehand_crop(session_id: str, crop_id: str) -> FileResponse:
    if not _SAFE_ID_RE.match(session_id) or not _SAFE_CROP_ID_RE.match(crop_id):
        raise HTTPException(status_code=400, detail="유효하지 않은 크롭 경로입니다.")
    crop_path = (WORKSPACE_DIR / session_id / "crops" / f"{crop_id}.png").resolve()
    workspace_root = WORKSPACE_DIR.resolve()
    if workspace_root not in crop_path.parents or not crop_path.is_file():
        raise HTTPException(status_code=404, detail="크롭 이미지를 찾을 수 없습니다.")
    return FileResponse(crop_path, media_type="image/png", headers={"Cache-Control": "no-store"})


@app.post("/api/freehand/{session_id}/generate")
def generate_from_freehand(session_id: str, req: FreehandGenerateRequest) -> dict[str, Any]:
    """Generate a TTF font (selected chars, 2,350-char, or 11,317-char) from user-approved crops."""
    if not _SAFE_ID_RE.match(session_id):
        raise HTTPException(status_code=400, detail="유효하지 않은 세션 ID입니다.")

    session_crops_dir = (WORKSPACE_DIR / session_id / "crops").resolve()
    workspace_root = WORKSPACE_DIR.resolve()
    if workspace_root not in session_crops_dir.parents or not session_crops_dir.is_dir():
        raise HTTPException(status_code=404, detail="손글씨 세션을 찾을 수 없습니다.")

    job_id = uuid.uuid4().hex[:12]
    _cleanup_old_workspace_dirs(exclude={session_id, job_id})
    job_dir = WORKSPACE_DIR / job_id
    cropped_dir = job_dir / "cropped"
    glyphs_dir = job_dir / "glyphs"
    svg_dir = job_dir / "svg"
    output_dir = job_dir / "output"
    cropped_dir.mkdir(parents=True, exist_ok=True)

    adopted_chars: list[str] = []
    seen_codepoints: set[int] = set()
    for sel in req.selections:
        ch = sel.char.strip()
        if len(ch) != 1 or not _SAFE_CROP_ID_RE.match(sel.crop_id):
            continue
        cp = ord(ch)
        if cp in seen_codepoints:
            continue
        src = session_crops_dir / f"{sel.crop_id}.png"
        if not src.is_file():
            continue
        shutil.copy2(src, cropped_dir / f"uni{cp:04X}.png")
        seen_codepoints.add(cp)
        adopted_chars.append(ch)

    if not adopted_chars:
        raise EmptySheetError(
            "채택된 글자가 없습니다. 최소 1자 이상 글자를 확인하고 체크해 주세요."
        )

    try:
        generator = get_font_generator(
            mode=req.mode,
            unify_with_ai=req.unify_with_ai,
            style_adapt=req.style_adapt,
        )
        gen_res = generator.generate(cropped_dir, glyphs_dir)

        ttf_filename = _safe_ttf_filename(req.font_name)
        ttf_path = output_dir / ttf_filename
        build_res = build_ttf_from_pngs(
            gen_res.output_dir,
            ttf_path,
            font_name=req.font_name,
            svg_dir=svg_dir,
            auto_scale=True,
        )

        warnings: list[str] = []
        if build_res.failed_chars:
            warnings.append(
                f"벡터화에 실패한 글자 {len(build_res.failed_chars)}개: "
                + "".join(build_res.failed_chars[:20])
            )

        payload: dict[str, Any] = {
            "job_id": job_id,
            "status": "completed",
            "font_name": build_res.font_name,
            "ttf_filename": ttf_filename,
            "ttf_url": f"/api/fonts/{job_id}/{ttf_filename}",
            "glyph_count": build_res.glyph_count,
            "adopted_sample_count": len(adopted_chars),
            "processed_chars": build_res.included_chars[:60],
            "failed_chars": build_res.failed_chars[:20],
            "warnings": warnings,
            "generator": gen_res.generator_name,
            "source_mode": "freehand",
        }
        (job_dir / "status.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return payload

    except MyFontMakerError as exc:
        err_payload = {
            "job_id": job_id,
            "status": "failed",
            **exc.to_dict(),
        }
        (job_dir / "status.json").write_text(
            json.dumps(err_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        raise
