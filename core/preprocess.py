"""Image preprocessing utilities for handwriting extraction:
EXIF-corrected loading, Windows-safe image saving, illumination-flattened binarization,
stray pen dot removal (Union-Find spatial clustering), and stroke weight adjustment.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from core.exceptions import InvalidImageError

GLYPH_CANVAS_SIZE = 256
DEFAULT_MIN_COMPONENT_AREA = 18


def save_image_safe(image: np.ndarray, path: Path) -> None:
    """Save an OpenCV image safely on Windows even when paths contain non-ASCII chars."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        raise InvalidImageError(f"이미지 인코딩에 실패했습니다: {path.name}")
    path.write_bytes(encoded.tobytes())


def load_image_bgr(image_path: Path) -> np.ndarray:
    """Load an image via Pillow with EXIF orientation correction and return BGR uint8 array."""
    if not image_path.is_file():
        raise InvalidImageError("업로드된 이미지 파일을 찾을 수 없습니다.")

    try:
        with Image.open(image_path) as pil_img:
            pil_img = ImageOps.exif_transpose(pil_img)
            rgb_img = pil_img.convert("RGB")
            rgb_arr = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImageError(
            "유효한 이미지 파일(JPG, PNG 등)을 업로드해 주세요.",
            details={"reason": str(exc)},
        ) from exc

    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise InvalidImageError("지원하지 않는 이미지 채널 형식입니다.")

    return cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)


def binarize_sheet(
    image_bgr: np.ndarray,
    *,
    min_component_area: int = DEFAULT_MIN_COMPONENT_AREA,
) -> np.ndarray:
    """Flatten uneven illumination, binarize to black(0)/white(255), and denoise."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    # Estimate slow illumination background using a large Gaussian blur and divide
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=45, sigmaY=45)
    bg = np.clip(bg, 1, 255)
    normalized = np.clip((gray.astype(np.float32) / bg.astype(np.float32)) * 255.0, 0, 255).astype(
        np.uint8
    )

    binary = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=51,
        C=30,
    )
    binary[normalized >= 205] = 255

    # Remove tiny isolated dust/noise specks via connected components on inverted mask
    inv = cv2.bitwise_not(binary)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    cleaned_inv = np.zeros_like(inv)
    for label_idx in range(1, num_labels):
        if stats[label_idx, cv2.CC_STAT_AREA] >= min_component_area:
            cleaned_inv[labels == label_idx] = 255

    return cv2.bitwise_not(cleaned_inv)


def _clean_cell_stray_dots(roi: np.ndarray) -> np.ndarray:
    """Remove isolated stray pen/palm touch dots far from the main character strokes."""
    inv = cv2.bitwise_not(roi)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
    if num_labels <= 2:
        return roi

    cell_h, cell_w = roi.shape[:2]
    gap_x = max(24, int(cell_w * 0.16))
    gap_y = max(24, int(cell_h * 0.16))

    n_comps = num_labels - 1
    boxes = [
        (
            int(stats[i, cv2.CC_STAT_LEFT]),
            int(stats[i, cv2.CC_STAT_TOP]),
            int(stats[i, cv2.CC_STAT_LEFT] + stats[i, cv2.CC_STAT_WIDTH]),
            int(stats[i, cv2.CC_STAT_TOP] + stats[i, cv2.CC_STAT_HEIGHT]),
            int(stats[i, cv2.CC_STAT_AREA]),
        )
        for i in range(1, num_labels)
    ]

    parent = list(range(n_comps))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n_comps):
        ax0, ay0, ax1, ay1, _ = boxes[i]
        for j in range(i + 1, n_comps):
            bx0, by0, bx1, by1, _ = boxes[j]
            dx = max(0, ax0 - bx1, bx0 - ax1)
            dy = max(0, ay0 - by1, by0 - ay1)
            if dx <= gap_x and dy <= gap_y:
                union(i, j)

    cluster_area: dict[int, int] = {}
    for i in range(n_comps):
        root = find(i)
        cluster_area[root] = cluster_area.get(root, 0) + boxes[i][4]

    if len(cluster_area) <= 1:
        return roi

    main_cluster = max(cluster_area, key=lambda r: cluster_area[r])
    main_area = cluster_area[main_cluster]

    cleaned_inv = inv.copy()
    for i in range(n_comps):
        root = find(i)
        if root != main_cluster and cluster_area[root] < main_area * 0.15:
            cleaned_inv[labels == (i + 1)] = 0

    return cv2.bitwise_not(cleaned_inv)


def _apply_stroke_weight(binary_glyph: np.ndarray, stroke_weight: str) -> np.ndarray:
    """Optionally thicken thin pen/stylus strokes for better legibility at 12pt."""
    weight = (stroke_weight or "medium").strip().lower()
    if weight == "normal":
        return binary_glyph
    iterations = 1 if weight == "medium" else 2
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.erode(binary_glyph, kernel, iterations=iterations)
