"""Freehand handwriting extraction & zero-cost Korean OCR pipeline (Priority 1).

Allows users to photograph handwriting written on ANY blank paper or notebook
(no A4 grid, no printer, no ArUco markers required):
  1. Detects & deskews handwritten text lines via RapidOCR (PP-OCRv6 det + PP-OCRv5 Korean rec,
     pure ONNX Runtime, zero PyTorch/PaddlePaddle dependency).
  2. Segments each binarized line into individual Korean syllable bounding boxes,
     using smart valley-splitting / closest-pair merging to align with OCR characters
     (or user-supplied known text).
  3. Normalizes each syllable into a clean 256x256 PNG for user review/adoption,
     automatically selecting the cleanest instance when duplicate characters occur.
"""

from __future__ import annotations

import difflib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from core.exceptions import EmptySheetError, InvalidImageError, MyFontMakerError
from core.preprocess import (
    GLYPH_CANVAS_SIZE,
    _apply_stroke_weight,
    _clean_cell_stray_dots,
    binarize_sheet,
    load_image_bgr,
    save_image_safe,
)

_OCR_ENGINE: Any = None
_REC_ONLY_ENGINE: Any = None
_HANGUL_OR_VALID_RE = re.compile(r"^[가-힣ㄱ-ㅣA-Za-z0-9]$")

FREEHAND_SUGGESTED_SENTENCES: list[str] = [
    "다람쥐 헌 쳇바퀴에 타고파",
    "안녕하세요 좋은 날 한글 폰트 만들기",
    "맑은 봄바람에 별과 꿈이 피어나요",
]


class FreehandOCRError(MyFontMakerError):
    code = "FREEHAND_OCR_ERROR"
    status_code = 422


@dataclass
class FreehandGlyphItem:
    crop_id: str
    char: str
    confidence: float
    selected: bool
    duplicate: bool
    low_confidence: bool
    line_index: int
    crop_path: Path
    ink_ratio: float

    def to_public_dict(self, session_id: str) -> dict[str, Any]:
        return {
            "crop_id": self.crop_id,
            "char": self.char,
            "confidence": round(self.confidence, 3),
            "selected": self.selected,
            "duplicate": self.duplicate,
            "low_confidence": self.low_confidence,
            "line_index": self.line_index,
            "preview_url": f"/api/freehand/{session_id}/crop/{self.crop_id}.png",
        }


@dataclass
class FreehandAnalysisResult:
    session_id: str
    crops_dir: Path
    items: list[FreehandGlyphItem] = field(default_factory=list)
    detected_lines: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _get_korean_ocr_engine() -> Any:
    """Lazily initialize and cache the zero-cost RapidOCR Korean ONNX engine."""
    global _OCR_ENGINE
    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    try:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

        _OCR_ENGINE = RapidOCR(
            params={
                "Global.use_cls": False,
                "Det.box_thresh": 0.35,
                "Det.unclip_ratio": 1.8,
                "Rec.lang_type": LangRec.KOREAN,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
            }
        )
        return _OCR_ENGINE
    except Exception as exc:
        raise FreehandOCRError(
            "한국어 OCR 엔진(RapidOCR)을 초기화하지 못했습니다. "
            "`pip install rapidocr onnxruntime` 설치 상태를 확인해 주세요.",
            status_code=500,
            details={"reason": str(exc)},
        ) from exc


def _get_rec_only_ocr_engine() -> Any:
    """Lazily initialize recognition-only RapidOCR for per-box fallback alignment."""
    global _REC_ONLY_ENGINE
    if _REC_ONLY_ENGINE is not None:
        return _REC_ONLY_ENGINE

    from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR

    _REC_ONLY_ENGINE = RapidOCR(
        params={
            "Global.use_det": False,
            "Global.use_cls": False,
            "Rec.lang_type": LangRec.KOREAN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
        }
    )
    return _REC_ONLY_ENGINE


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 polygon points as [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[np.argmin(s)],
            pts[np.argmin(diff)],
            pts[np.argmax(s)],
            pts[np.argmax(diff)],
        ],
        dtype=np.float32,
    )


def _warp_line_polygon(image_bgr: np.ndarray, quad: np.ndarray, pad_px: int = 12) -> np.ndarray:
    """Perspective-warp a detected text line polygon into a clean upright horizontal strip."""
    ordered = _order_quad_points(quad)
    tl, tr, br, bl = ordered
    w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    w = max(w, 16)
    h = max(h, 16)

    # Expand slightly around the detected box so tall strokes/batchim are never clipped
    dst = np.array(
        [
            [pad_px, pad_px],
            [w + pad_px - 1, pad_px],
            [w + pad_px - 1, h + pad_px - 1],
            [pad_px, h + pad_px - 1],
        ],
        dtype=np.float32,
    )
    M = cv2.getPerspectiveTransform(ordered, dst)
    return cv2.warpPerspective(
        image_bgr,
        M,
        (w + 2 * pad_px, h + 2 * pad_px),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


def _segment_line_into_syllables(
    binary_line: np.ndarray,
    expected_count: int = 0,
) -> list[tuple[int, int, int, int]]:
    """Segment a horizontal binarized line (black=0, white=255) into Korean syllable
    bounding boxes `(x0, y0, x1, y1)` sorted left-to-right.

    Never force-merges two distinct full-sized syllables (combined width > 1.32 * char_h),
    preventing cascade label shifts when line OCR drops a character.
    """
    h, w = binary_line.shape[:2]
    inv = cv2.bitwise_not(binary_line)
    num_labels, _labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)

    # 1. Collect non-tiny connected components, dropping stray fragments clipped at left/right border
    min_area = max(8, int(h * h * 0.002))
    raw_boxes: list[list[int]] = []
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x0 = int(stats[i, cv2.CC_STAT_LEFT])
        y0 = int(stats[i, cv2.CC_STAT_TOP])
        bw = int(stats[i, cv2.CC_STAT_WIDTH])
        bh = int(stats[i, cv2.CC_STAT_HEIGHT])
        x1 = x0 + bw
        y1 = y0 + bh
        # Drop thin border/desk slivers touching the extreme left/right warp margin (including pad_px)
        touches_x_edge = x0 <= 3 or x1 >= (w - 3)
        near_x_margin = x0 <= 22 or x1 >= (w - 22)
        if touches_x_edge and bw < max(14, int(h * 0.14)):
            continue
        if near_x_margin and bw <= 12 and bh >= max(40, bw * 5):
            continue
        if touches_x_edge and bw < int(h * 0.22) and area < int(h * h * 0.025):
            continue
        raw_boxes.append([x0, y0, x1, y1])

    if not raw_boxes:
        return []

    raw_boxes.sort(key=lambda b: b[0])

    # Estimate typical character height using the 85th percentile of component span
    all_y0 = min(b[1] for b in raw_boxes)
    all_y1 = max(b[3] for b in raw_boxes)
    char_h = max(16, min(h, all_y1 - all_y0))

    # 2. Merge horizontally overlapping components (vertical jamo like 초성+중성+종성)
    merged: list[list[int]] = [raw_boxes[0]]
    for b in raw_boxes[1:]:
        prev = merged[-1]
        overlap_x = min(prev[2], b[2]) - max(prev[0], b[0])
        min_w = max(1, min(prev[2] - prev[0], b[2] - b[0]))
        combined_w = max(prev[2], b[2]) - min(prev[0], b[0])
        if (overlap_x > -max(2, int(char_h * 0.05)) and combined_w <= int(char_h * 1.18)) or (
            overlap_x / min_w >= 0.35 and combined_w <= int(char_h * 1.32)
        ):
            prev[0] = min(prev[0], b[0])
            prev[1] = min(prev[1], b[1])
            prev[2] = max(prev[2], b[2])
            prev[3] = max(prev[3], b[3])
        else:
            merged.append(b)

    # 3. Merge split horizontal jamo (e.g., ㅇ + ㅏ = 아, ㄷ + ㅣ = 되, ㅅ + ㅔ = 세)
    #    ONLY while combined width stays within a plausible single Korean syllable (<= 1.28 * char_h).
    #    This guarantees two separate full syllables (e.g., 낭 + 당) are NEVER force-merged!
    max_syllable_w = int(char_h * 1.28)
    max_jamo_gap = max(6, int(char_h * 0.24))
    while len(merged) > 1:
        if expected_count > 0 and len(merged) <= expected_count:
            break
        best_idx = -1
        best_score = float("inf")
        for i in range(len(merged) - 1):
            a, b = merged[i], merged[i + 1]
            gap = max(0, b[0] - a[2])
            comb_w = max(a[2], b[2]) - min(a[0], b[0])
            if comb_w > max_syllable_w or gap > max_jamo_gap:
                continue
            # Also require vertical overlap so we don't merge unrelated fragments
            overlap_y = min(a[3], b[3]) - max(a[1], b[1])
            if overlap_y < -int(char_h * 0.15):
                continue
            score = gap * 2.0 + comb_w
            if score < best_score:
                best_score = score
                best_idx = i
        if best_idx < 0:
            break
        a, b = merged[best_idx], merged[best_idx + 1]
        merged[best_idx] = [
            min(a[0], b[0]),
            min(a[1], b[1]),
            max(a[2], b[2]),
            max(a[3], b[3]),
        ]
        merged.pop(best_idx + 1)

    # 4. If clearly fewer boxes than expected AND a box is abnormally wide (> 1.45 * char_h),
    #    split that wide box at its lowest vertical-projection ink valley.
    while expected_count > 0 and len(merged) < expected_count:
        widest_idx = max(range(len(merged)), key=lambda i: merged[i][2] - merged[i][0])
        bx0, by0, bx1, by1 = merged[widest_idx]
        bw = bx1 - bx0
        if bw < int(char_h * 1.35):
            break
        sub = inv[by0:by1, bx0:bx1]
        col_proj = sub.sum(axis=0)
        search_l = max(2, int(bw * 0.25))
        search_r = min(bw - 2, int(bw * 0.75))
        if search_r <= search_l:
            break
        split_rel = search_l + int(np.argmin(col_proj[search_l:search_r]))
        split_x = bx0 + split_rel
        merged[widest_idx : widest_idx + 1] = [
            [bx0, by0, split_x, by1],
            [split_x, by0, bx1, by1],
        ]

    # Filter out any remaining tiny isolated speck boxes (< 22% height and < 22% width)
    cleaned_boxes = [
        (b[0], b[1], b[2], b[3])
        for b in merged
        if not ((b[2] - b[0]) < int(char_h * 0.22) and (b[3] - b[1]) < int(char_h * 0.28))
    ]
    return cleaned_boxes


def _align_labels_no_shift(
    box_rois: list[np.ndarray],
    ocr_chars: list[str],
    line_score: float,
) -> list[tuple[str, float]]:
    """Align physical syllable boxes with line OCR characters without cascade shifting.

    When counts match, maps 1-to-1. When counts differ (e.g., line OCR dropped 1 char),
    runs fast per-box recognition and uses SequenceMatcher to anchor every matching box
    so a single dropped or extra box never shifts neighboring labels.
    """
    n_boxes = len(box_rois)
    if n_boxes == 0:
        return []
    if n_boxes == len(ocr_chars):
        return [(ch, line_score) for ch in ocr_chars]

    # Count mismatch -> recognize each box independently & align with line OCR via SequenceMatcher
    try:
        rec_engine = _get_rec_only_ocr_engine()
    except Exception:
        # Safe fallback if rec-only unavailable
        return [
            (ocr_chars[i] if i < len(ocr_chars) else "", line_score * 0.7)
            for i in range(n_boxes)
        ]

    per_box_chars: list[str] = []
    per_box_scores: list[float] = []
    for roi in box_rois:
        rgb = cv2.cvtColor(roi, cv2.COLOR_GRAY2RGB)
        r = rec_engine(rgb)
        txts = getattr(r, "txts", None)
        scores = getattr(r, "scores", None)
        if txts and len(txts) > 0 and str(txts[0]).strip():
            ch = str(txts[0]).strip()[0]
            sc = float(scores[0]) if (scores and len(scores) > 0) else 0.5
        else:
            ch = ""
            sc = 0.0
        per_box_chars.append(ch)
        per_box_scores.append(sc)

    aligned: list[tuple[str, float]] = list(zip(per_box_chars, per_box_scores))
    sm = difflib.SequenceMatcher(None, per_box_chars, ocr_chars, autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                aligned[i1 + k] = (ocr_chars[j1 + k], max(per_box_scores[i1 + k], line_score))
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            # Same span length -> trust line OCR context (much stronger than single-box OCR)
            for k in range(i2 - i1):
                aligned[i1 + k] = (ocr_chars[j1 + k], line_score * 0.9)
    return aligned


def _apply_known_text_alignment(
    extracted_raw: list[tuple[int, str, float, np.ndarray, float]],
    known_chars: list[str],
) -> tuple[list[tuple[int, str, float, np.ndarray, float]], str | None]:
    """Align extracted glyphs with user-provided known_text, even if counts differ by 1-2 chars."""
    if not known_chars:
        return extracted_raw, None

    if len(known_chars) == len(extracted_raw):
        updated = [
            (line_idx, known_chars[i], 0.99, img, ink)
            for i, (line_idx, _ch, _sc, img, ink) in enumerate(extracted_raw)
        ]
        return updated, None

    # Fuzzy alignment via SequenceMatcher: anchor matching chars and correct 1-to-1 replace spans
    ocr_seq = [ch for (_li, ch, _sc, _img, _ink) in extracted_raw]
    known_set = set(known_chars)
    updated = list(extracted_raw)
    sm = difflib.SequenceMatcher(None, ocr_seq, known_chars, autojunk=False)
    matched_count = 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                li, _ch, _sc, img, ink = updated[i1 + k]
                updated[i1 + k] = (li, known_chars[j1 + k], 0.99, img, ink)
                matched_count += 1
        elif tag == "replace" and (i2 - i1) == (j2 - j1):
            for k in range(i2 - i1):
                li, _ch, _sc, img, ink = updated[i1 + k]
                updated[i1 + k] = (li, known_chars[j1 + k], 0.95, img, ink)
                matched_count += 1
        elif tag in ("replace", "delete"):
            # Never keep garbage OCR characters (e.g., '2', '3') that don't even exist in known_text
            for k in range(i1, i2):
                li, ch, _sc, img, ink = updated[k]
                if ch not in known_set:
                    updated[k] = (li, "", 0.0, img, ink)

    warning = (
        f"입력하신 문장({len(known_chars)}자)과 추출된 글자({len(extracted_raw)}자) 수가 약간 달라 "
        f"일치하는 {matched_count}자는 자동 교정했습니다. 노란 테두리 글자만 확인해 주세요."
    )
    return updated, warning


def _normalize_crop_to_canvas(
    roi_binary: np.ndarray,
    *,
    canvas_size: int = GLYPH_CANVAS_SIZE,
    fill_ratio: float = 0.68,
    stroke_weight: str = "medium",
) -> tuple[np.ndarray, float]:
    """Clean stray dots, center-fit a syllable into a 256x256 binary canvas, and return (img, ink_ratio)."""
    cleaned = _clean_cell_stray_dots(roi_binary)
    ys, xs = np.where(cleaned == 0)
    if len(xs) == 0:
        return np.full((canvas_size, canvas_size), 255, dtype=np.uint8), 0.0

    tight = cleaned[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    th, tw = tight.shape[:2]
    target = float(canvas_size) * fill_ratio
    scale = min(target / max(tw, 1), target / max(th, 1))
    nw = max(1, min(canvas_size - 20, int(round(tw * scale))))
    nh = max(1, min(canvas_size - 20, int(round(th * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(tight, (nw, nh), interpolation=interp)
    _, crisp = cv2.threshold(resized, 180, 255, cv2.THRESH_BINARY)

    canvas = np.full((canvas_size, canvas_size), 255, dtype=np.uint8)
    ox = (canvas_size - nw) // 2
    oy = (canvas_size - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = crisp
    canvas = _apply_stroke_weight(canvas, stroke_weight)

    ink_ratio = float(np.count_nonzero(canvas == 0)) / float(canvas.size)
    return canvas, ink_ratio


def _extract_rows_via_opencv_projection(
    image_bgr: np.ndarray,
    *,
    stroke_weight: str = "medium",
) -> tuple[list[tuple[int, str, float, np.ndarray, float]], list[str]]:
    """Fallback row + syllable extractor for cursive, thin-pen, or widely spaced handwriting
    where printed-text line detectors (PP-OCR det) miss text lines.
    """
    h, w = image_bgr.shape[:2]
    binary = binarize_sheet(image_bgr)
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Mask out only genuinely dark desk/table borders (wood/black desk is <65; shaded paper is >80)
    blur = cv2.GaussianBlur(gray, (31, 31), 0)
    p90 = float(np.percentile(blur, 90))
    dark_cutoff = min(65, max(35, int(p90 * 0.35)))
    if float(np.mean(blur < dark_cutoff)) > 0.003:
        paper_mask = np.where(blur >= dark_cutoff, 255, 0).astype(np.uint8)
        paper_mask = cv2.erode(paper_mask, np.ones((21, 21), np.uint8), iterations=1)
    else:
        paper_mask = np.full((h, w), 255, dtype=np.uint8)

    inv = cv2.bitwise_and(cv2.bitwise_not(binary), paper_mask)
    row_sum = inv.sum(axis=1) / 255.0
    min_row_ink = max(14.0, float(w) * 0.007)
    in_row = row_sum > min_row_ink

    rows: list[tuple[int, int]] = []
    start: int | None = None
    for y, active in enumerate(in_row):
        if active and start is None:
            start = y
        elif not active and start is not None:
            if y - start >= 24:
                rows.append((start, y))
            start = None
    if start is not None and h - start >= 24:
        rows.append((start, h))

    median_row_h = float(np.median([y1 - y0 for y0, y1 in rows])) if rows else 0.0

    rec_engine = _get_rec_only_ocr_engine()
    extracted: list[tuple[int, str, float, np.ndarray, float]] = []
    detected_lines: list[str] = []
    thick_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    min_ink_ratio = 0.0015 if stroke_weight == "normal" else 0.003

    line_idx = 0
    for y0, y1 in rows:
        row_h = y1 - y0
        # Skip partial cut-off lines touching/near the top or bottom photo edge
        if y0 <= 12 or y1 >= h - 12:
            continue
        if (y0 < 30 or y1 > h - 30) and median_row_h > 0 and row_h < median_row_h * 0.6:
            continue

        pad = 12
        ry0, ry1 = max(0, y0 - pad), min(h, y1 + pad)
        strip_bin = np.where(paper_mask[ry0:ry1, :] > 0, binary[ry0:ry1, :], 255).astype(np.uint8)

        syllable_boxes = _segment_line_into_syllables(strip_bin, expected_count=0)
        if not syllable_boxes:
            continue

        lh, lw = strip_bin.shape[:2]
        line_rois: list[np.ndarray] = []
        valid_canvases: list[tuple[np.ndarray, float]] = []
        packed_tiles: list[np.ndarray] = []

        for (x0, by0, x1, by1) in syllable_boxes:
            cpad = 4
            roi = strip_bin[
                max(0, by0 - cpad) : min(lh, by1 + cpad),
                max(0, x0 - cpad) : min(lw, x1 + cpad),
            ]
            canvas_img, ink_ratio = _normalize_crop_to_canvas(
                roi,
                canvas_size=GLYPH_CANVAS_SIZE,
                stroke_weight=stroke_weight,
            )
            if ink_ratio < min_ink_ratio:
                continue
            line_rois.append(roi)
            valid_canvases.append((canvas_img, ink_ratio))

            # Build compact tile for context-aware Korean sequence OCR
            c_thick = cv2.erode(roi, thick_kernel, iterations=1)
            ch_h, ch_w = c_thick.shape[:2]
            scale = 48.0 / max(ch_h, ch_w, 1)
            nw, nh = max(1, int(ch_w * scale)), max(1, int(ch_h * scale))
            rz = cv2.resize(c_thick, (nw, nh), interpolation=cv2.INTER_AREA)
            tile = np.full((64, nw + 12), 255, dtype=np.uint8)
            oy = (64 - nh) // 2
            tile[oy : oy + nh, 6 : 6 + nw] = rz
            packed_tiles.append(tile)

        if not valid_canvases:
            continue

        packed_txt = ""
        packed_score = 0.65
        if packed_tiles:
            packed_img = np.hstack(packed_tiles)
            rr = rec_engine(cv2.cvtColor(packed_img, cv2.COLOR_GRAY2BGR))
            r_txts = getattr(rr, "txts", None)
            r_scores = getattr(rr, "scores", None)
            if r_txts:
                packed_txt = str(r_txts[0]).strip()
            if r_scores:
                packed_score = float(r_scores[0])

        detected_lines.append(packed_txt)
        clean_chars = [ch for ch in packed_txt if not ch.isspace()]
        aligned_labels = _align_labels_no_shift(line_rois, clean_chars, packed_score)

        for (canvas_img, ink_ratio), (label_char, char_conf) in zip(valid_canvases, aligned_labels):
            extracted.append((line_idx, label_char, char_conf, canvas_img, ink_ratio))
        line_idx += 1

    return extracted, detected_lines


def analyze_freehand_image(
    image_path: Path,
    crops_dir: Path,
    session_id: str,
    *,
    known_text: str | None = None,
    stroke_weight: str = "medium",
    ocr_engine: Any | None = None,
) -> FreehandAnalysisResult:
    """Detect handwritten lines, segment Korean syllables, label via RapidOCR (or known_text),
    and save normalized 256x256 review crops without cascade label shifts.
    """
    image_bgr = load_image_bgr(image_path)
    h, w = image_bgr.shape[:2]
    if min(h, w) < 300:
        raise InvalidImageError(
            f"이미지 해상도가 너무 낮습니다({w}x{h}). 더 선명한 손글씨 사진을 올려주세요."
        )

    # Normalize ultra-high-res smartphone photos (12MP/48MP -> 4000~6000px) to a canonical
    # max_side=2000px scale so adaptive thresholding, stroke continuity, and OCR behave identically.
    max_side = 2000
    if max(h, w) > max_side:
        scale = float(max_side) / float(max(h, w))
        image_bgr = cv2.resize(
            image_bgr,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = image_bgr.shape[:2]

    engine = ocr_engine if ocr_engine is not None else _get_korean_ocr_engine()
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    ocr_res = engine(image_rgb)

    boxes = getattr(ocr_res, "boxes", None)
    txts = getattr(ocr_res, "txts", None)
    scores = getattr(ocr_res, "scores", None)

    crops_dir.mkdir(parents=True, exist_ok=True)
    result = FreehandAnalysisResult(session_id=session_id, crops_dir=crops_dir)

    known_chars: list[str] = []
    if known_text and known_text.strip():
        known_chars = [ch for ch in known_text if not ch.isspace()]

    extracted_raw: list[tuple[int, str, float, np.ndarray, float]] = []

    if boxes is not None and txts is not None and len(txts) > 0:
        # Sort detected text lines in natural reading order (top-to-bottom, then left-to-right)
        line_records: list[tuple[float, float, np.ndarray, str, float]] = []
        for quad, txt, score in zip(boxes, txts, scores):
            quad_arr = np.asarray(quad, dtype=np.float32).reshape(4, 2)
            cy = float(quad_arr[:, 1].mean())
            cx = float(quad_arr[:, 0].min())
            line_records.append((cy, cx, quad_arr, str(txt), float(score)))

        line_records.sort(key=lambda r: (round(r[0] / 45.0), r[1]))

        for line_idx, (_cy, _cx, quad_arr, raw_txt, line_score) in enumerate(line_records):
            clean_chars = [ch for ch in raw_txt if not ch.isspace()]
            if not clean_chars:
                continue
            result.detected_lines.append(raw_txt.strip())

            warped_line_bgr = _warp_line_polygon(image_bgr, quad_arr, pad_px=14)
            binary_line = binarize_sheet(warped_line_bgr, min_component_area=8)

            syllable_boxes = _segment_line_into_syllables(binary_line, expected_count=len(clean_chars))
            if not syllable_boxes:
                continue

            lh, lw = binary_line.shape[:2]
            line_rois: list[np.ndarray] = []
            valid_canvases: list[tuple[np.ndarray, float]] = []
            for (x0, y0, x1, y1) in syllable_boxes:
                pad = 4
                roi = binary_line[
                    max(0, y0 - pad) : min(lh, y1 + pad),
                    max(0, x0 - pad) : min(lw, x1 + pad),
                ]
                canvas_img, ink_ratio = _normalize_crop_to_canvas(
                    roi,
                    canvas_size=GLYPH_CANVAS_SIZE,
                    stroke_weight=stroke_weight,
                )
                if ink_ratio < (0.0015 if stroke_weight == "normal" else 0.003):
                    continue
                line_rois.append(roi)
                valid_canvases.append((canvas_img, ink_ratio))

            if not valid_canvases:
                continue

            aligned_labels = _align_labels_no_shift(line_rois, clean_chars, line_score)
            for (canvas_img, ink_ratio), (label_char, char_conf) in zip(valid_canvases, aligned_labels):
                extracted_raw.append((line_idx, label_char, char_conf, canvas_img, ink_ratio))

    # Automatic fallback for cursive / thin-pen / widely spaced handwriting missed by PP-OCR det
    need_cv_check = (
        len(extracted_raw) < 8
        or (known_chars and len(extracted_raw) < int(len(known_chars) * 0.75))
    )
    if need_cv_check:
        cv_raw, cv_lines = _extract_rows_via_opencv_projection(
            image_bgr,
            stroke_weight=stroke_weight,
        )
        use_cv = False
        if cv_raw:
            if known_chars:
                use_cv = abs(len(cv_raw) - len(known_chars)) < abs(len(extracted_raw) - len(known_chars))
            else:
                use_cv = len(cv_raw) > int(len(extracted_raw) * 1.25) or len(extracted_raw) == 0
        if use_cv:
            extracted_raw = cv_raw
            result.detected_lines = cv_lines

    if not extracted_raw:
        raise EmptySheetError(
            "사진에서 손글씨를 찾지 못했습니다. 흰 종이에 진한 검은색 펜으로 또렷하게 쓴 사진을 올려주세요."
        )

    if known_chars:
        extracted_raw, align_warn = _apply_known_text_alignment(extracted_raw, known_chars)
        if align_warn:
            result.warnings.append(align_warn)

    # Pick the best instance per unique character (highest confidence + healthy ink density)
    best_idx_by_char: dict[str, int] = {}
    best_score_by_char: dict[str, float] = {}
    for idx, (_line_idx, ch, conf, _img, ink) in enumerate(extracted_raw):
        if not _HANGUL_OR_VALID_RE.match(ch):
            continue
        quality = conf + min(ink, 0.12)
        if ch not in best_score_by_char or quality > best_score_by_char[ch]:
            best_score_by_char[ch] = quality
            best_idx_by_char[ch] = idx

    seen_chars: set[str] = set()
    for idx, (line_idx, ch, conf, canvas_img, ink_ratio) in enumerate(extracted_raw):
        crop_id = f"c{idx + 1:03d}"
        crop_path = crops_dir / f"{crop_id}.png"
        save_image_safe(canvas_img, crop_path)

        is_valid = bool(_HANGUL_OR_VALID_RE.match(ch))
        is_duplicate = ch in seen_chars and is_valid
        if is_valid:
            seen_chars.add(ch)

        is_selected = is_valid and best_idx_by_char.get(ch) == idx
        is_low_conf = (not is_valid) or (conf < 0.80)

        result.items.append(
            FreehandGlyphItem(
                crop_id=crop_id,
                char=ch if is_valid else "",
                confidence=conf,
                selected=is_selected,
                duplicate=is_duplicate,
                low_confidence=is_low_conf,
                line_index=line_idx,
                crop_path=crop_path,
                ink_ratio=ink_ratio,
            )
        )

    return result
