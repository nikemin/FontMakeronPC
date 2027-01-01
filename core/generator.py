"""Few-shot AI font generator interface and local Windows GPU implementation.

- `BaseFontGenerator`: abstract interface so external backends can be plugged in anytime
- `PassthroughGenerator`: passes user-written sample glyphs straight through (instant)
- `LocalMXFontGenerator`: runs MIT-licensed `HERIUN/mxfontpp-korean-handwriting` directly on
  the user's local Windows NVIDIA GPU (~1.2 GB VRAM via cached single-pass style encoding),
  with automatic stroke-width calibration, 1:1 height matching, and calibrated ASCII baseline.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.charset import get_charset_by_preset
from core.exceptions import MyFontMakerError

_SAFE_GLYPH_PNG_RE = re.compile(r"^uni([0-9A-Fa-f]{4,6})\.png$")
_LOCAL_MODEL_ID = os.environ.get("MXFONTPP_MODEL_ID", "HERIUN/mxfontpp-korean-handwriting").strip()
_CACHED_LOCAL_MODEL: Any = None
_CACHED_LOCAL_DEVICE: str | None = None
_LOCAL_GPU_LOCK = threading.Lock()


def _default_python_cmd() -> str:
    return r".\.venv\Scripts\python.exe" if sys.platform.startswith("win") else "./.venv/bin/python"


def _default_install_cmd() -> str:
    return f"{_default_python_cmd()} scripts/install_gpu.py"


class GeneratorAPIError(MyFontMakerError):
    code = "AI_GENERATOR_ERROR"
    status_code = 502


@dataclass
class GenerationResult:
    """Output metadata from a glyph generator stage."""

    output_dir: Path
    glyph_files: list[Path] = field(default_factory=list)
    generator_name: str = ""


class BaseFontGenerator(ABC):
    """Abstract base class for Few-shot glyph generation backends."""

    @abstractmethod
    def generate(
        self,
        input_dir: Path,
        output_dir: Path,
        target_chars: list[str] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> GenerationResult:
        """Transform cropped sample glyph PNGs (`uniXXXX.png`) in `input_dir`
        into target glyph PNGs (`uniXXXX.png`) in `output_dir`.
        """


class PassthroughGenerator(BaseFontGenerator):
    """Passes user-written cropped PNGs through unchanged."""

    def generate(
        self,
        input_dir: Path,
        output_dir: Path,
        target_chars: list[str] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> GenerationResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        allowed_names: set[str] | None = None
        if target_chars is not None:
            allowed_names = {f"uni{ord(ch):04X}.png" for ch in target_chars}

        copied: list[Path] = []
        same_dir = input_dir.resolve() == output_dir.resolve()

        for src in sorted(input_dir.glob("uni*.png")):
            if allowed_names is not None and src.name not in allowed_names:
                continue
            dst = output_dir / src.name
            if not same_dir:
                shutil.copy2(src, dst)
            copied.append(dst)

        if progress_callback:
            progress_callback(100, f"샘플 글자 {len(copied)}자 준비 완료")

        return GenerationResult(
            output_dir=output_dir,
            glyph_files=copied,
            generator_name="PassthroughGenerator",
        )


# ---------------------------------------------------------------------------
# Local Windows GPU / CPU MX-Font++ Generator (Primary Default Engine)
# ---------------------------------------------------------------------------

def get_local_gpu_status() -> dict[str, Any]:
    """Check whether local PyTorch + transformers + einops (and CUDA GPU) are ready."""
    install_cmd = _default_install_cmd()
    missing: list[str] = []
    for mod in ("torch", "torchvision", "transformers", "einops", "safetensors"):
        try:
            __import__(mod)
        except Exception:
            missing.append(mod)

    if missing:
        return {
            "available": False,
            "has_cuda": False,
            "cpu_only_torch": False,
            "device": "미설치",
            "vram_gb": None,
            "missing_packages": missing,
            "install_hint": install_cmd,
        }

    import torch  # type: ignore

    torch_ver = str(getattr(torch, "__version__", "unknown"))
    cuda_build = getattr(torch.version, "cuda", None)

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        vram_gb = round(props.total_memory / (1024 ** 3), 1)
        return {
            "available": True,
            "has_cuda": True,
            "cpu_only_torch": False,
            "torch_version": torch_ver,
            "cuda_build": cuda_build,
            "device": f"{props.name} ({vram_gb} GB)",
            "vram_gb": vram_gb,
            "missing_packages": [],
            "model_id": _LOCAL_MODEL_ID,
        }

    cpu_only = cuda_build is None
    if cpu_only:
        device_msg = f"CPU 전용 PyTorch({torch_ver})가 설치됨 — CUDA 버전으로 재설치 필요"
        fix_hint = (
            f"{_default_python_cmd()} -m pip install --force-reinstall --no-deps "
            "torch torchvision --index-url https://download.pytorch.org/whl/cu126"
        )
    else:
        device_msg = f"CPU (PyTorch CUDA {cuda_build} 설치됨 · NVIDIA 드라이버 미감지)"
        fix_hint = install_cmd

    return {
        "available": True,
        "has_cuda": False,
        "cpu_only_torch": cpu_only,
        "torch_version": torch_ver,
        "cuda_build": cuda_build,
        "device": device_msg,
        "vram_gb": None,
        "missing_packages": [],
        "model_id": _LOCAL_MODEL_ID,
        "install_hint": install_cmd,
        "fix_hint": fix_hint,
    }


def _find_local_korean_font() -> Path | None:
    candidates = [
        r"C:\Windows\Fonts\malgun.ttf",
        r"C:\Windows\Fonts\gulim.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/truetype/noto/NotoSansKR-Regular.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    ]
    for p in candidates:
        path = Path(p)
        if path.is_file():
            return path
    return None


def _find_local_ascii_handwriting_font() -> Path | None:
    candidates = [
        r"C:\Windows\Fonts\segoepr.ttf",  # Segoe Print (Windows built-in handwriting style)
        r"C:\Windows\Fonts\NanumPen.ttf",
        r"C:\Windows\Fonts\malgun.ttf",
        "/usr/share/fonts/truetype/nanum/NanumPen.ttf",
        "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ]
    for p in candidates:
        path = Path(p)
        if path.is_file():
            return path
    return _find_local_korean_font()


def _normalize_glyph_centered(img_l: Image.Image, size: int = 128, fill_ratio: float = 0.72) -> Image.Image:
    arr = np.asarray(img_l.convert("L"), dtype=np.uint8)
    ys, xs = np.where(arr < 180)
    if len(xs) == 0:
        return Image.new("L", (size, size), color=255)
    crop = img_l.convert("L").crop(
        (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    )
    cw, ch = crop.size
    target = int(size * fill_ratio)
    scale = min(target / max(cw, 1), target / max(ch, 1))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))
    resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (size, size), color=255)
    canvas.paste(resized, ((size - nw) // 2, (size - nh) // 2))
    return canvas


def _scale_match_samples(
    sample_images: dict[str, Image.Image],
    *,
    out_size: int = 256,
    target_fill: float = 0.70,
) -> dict[str, Image.Image]:
    """Uniformly scale all user-written sample glyphs so their median height matches
    AI-generated glyphs (~70% of 256x256) while preserving relative character proportions.
    """
    bboxes: list[tuple[str, Image.Image, int, int, int, int]] = []
    for ch, img in sample_images.items():
        l_img = img.convert("L")
        arr = np.asarray(l_img, dtype=np.uint8)
        ys, xs = np.where(arr < 180)
        if len(xs) > 0:
            bboxes.append((ch, l_img, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))

    if not bboxes:
        return {}

    median_h = float(np.median([y1 - y0 for _, _, _, y0, _, y1 in bboxes]))
    scale = (float(out_size) * target_fill) / max(median_h, 1.0)
    max_dim = float(out_size - 16)

    matched: dict[str, Image.Image] = {}
    for ch, l_img, x0, y0, x1, y1 in bboxes:
        crop = l_img.crop((x0, y0, x1, y1))
        cw, ch_h = max(1, x1 - x0), max(1, y1 - y0)
        eff_scale = min(scale, max_dim / cw, max_dim / ch_h)
        nw = max(1, int(round(cw * eff_scale)))
        nh = max(1, int(round(ch_h * eff_scale)))
        resized = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        canvas = Image.new("L", (out_size, out_size), color=255)
        canvas.paste(resized, ((out_size - nw) // 2, (out_size - nh) // 2))
        arr = np.where(np.asarray(canvas, dtype=np.uint8) < 170, 0, 255).astype(np.uint8)
        matched[ch] = Image.fromarray(arr)
    return matched


def _render_content_glyph(ch: str, pil_font: ImageFont.FreeTypeFont, size: int = 128) -> Image.Image:
    tmp = Image.new("L", (256, 256), color=255)
    draw = ImageDraw.Draw(tmp)
    bbox = draw.textbbox((0, 0), ch, font=pil_font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((256 - tw) // 2 - bbox[0], (256 - th) // 2 - bbox[1]), ch, font=pil_font, fill=0)
    return _normalize_glyph_centered(tmp, size=size, fill_ratio=0.72)


def _make_calibrated_ascii_font(
    font_path: Path,
    *,
    target_cap_height: int = 136,
    baseline_y: int = 198,
    size: int = 256,
) -> ImageFont.FreeTypeFont:
    """Auto-size any TrueType font so uppercase 'H' has exact pixel height `target_cap_height`
    and descenders ('g', 'y', '_') stay safely inside `[6, size - 6]` when drawn with anchor='ls'.
    """
    probe_size = 160
    probe = ImageFont.truetype(str(font_path), size=probe_size)
    tmp = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(tmp)

    cap_box = draw.textbbox((0, baseline_y), "H", font=probe, anchor="ls")
    cap_h = max(1, cap_box[3] - cap_box[1])
    calibrated = int(round(probe_size * (target_cap_height / float(cap_h))))
    calibrated = max(36, min(220, calibrated))

    font = ImageFont.truetype(str(font_path), size=calibrated)
    # Guard against fonts with unusually deep descenders (e.g., Segoe Print '_', 'g', 'j')
    for sample in ("g", "y", "_"):
        b = draw.textbbox((0, baseline_y), sample, font=font, anchor="ls")
        if b[3] > size - 8:
            overflow = b[3] - baseline_y
            max_below = max(12, (size - 8) - baseline_y)
            shrink = max_below / float(max(overflow, 1))
            calibrated = max(36, int(calibrated * shrink))
            font = ImageFont.truetype(str(font_path), size=calibrated)
    return font


def _render_ascii_glyph(
    ch: str,
    pil_font: ImageFont.FreeTypeFont,
    size: int = 256,
    baseline_y: int = 198,
) -> Image.Image:
    """Render an ASCII glyph anchored strictly on typographic baseline `baseline_y`."""
    canvas = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(canvas)
    bbox = draw.textbbox((0, baseline_y), ch, font=pil_font, anchor="ls")
    tw = bbox[2] - bbox[0]
    x = (size - tw) // 2 - bbox[0]
    y = baseline_y

    # Clamp vertically only if an extreme symbol would clip outside the canvas
    if bbox[3] > size - 6:
        y -= bbox[3] - (size - 6)
    elif bbox[1] < 6:
        y += 6 - bbox[1]

    draw.text((x, y), ch, font=pil_font, fill=0, anchor="ls")
    arr = np.where(np.asarray(canvas, dtype=np.uint8) < 175, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _get_local_mxfontpp_model() -> tuple[Any, str]:
    global _CACHED_LOCAL_MODEL, _CACHED_LOCAL_DEVICE
    if _CACHED_LOCAL_MODEL is not None and _CACHED_LOCAL_DEVICE is not None:
        return _CACHED_LOCAL_MODEL, _CACHED_LOCAL_DEVICE

    status = get_local_gpu_status()
    if not status["available"]:
        raise GeneratorAPIError(
            "내 PC 로컬 GPU AI 패키지가 아직 설치되지 않았습니다. "
            f"터미널에서 `{_default_install_cmd()}`를 실행해 주세요.",
            status_code=400,
            details={"missing_packages": status["missing_packages"]},
        )

    import torch  # type: ignore
    from transformers import AutoModel  # type: ignore

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModel.from_pretrained(_LOCAL_MODEL_ID, trust_remote_code=True).eval().to(device)
    _CACHED_LOCAL_MODEL = model
    _CACHED_LOCAL_DEVICE = device
    return model, device


def _measure_median_stroke_radius(binary_arrays: list[np.ndarray]) -> float:
    """Estimate median stroke half-width (pixels) via OpenCV distance transform."""
    import cv2

    radii: list[float] = []
    for arr in binary_arrays:
        fg = (arr < 175).astype(np.uint8)
        if int(fg.sum()) < 25:
            continue
        dist = cv2.distanceTransform(fg, cv2.DIST_L2, 3)
        nz = dist[dist > 0]
        if nz.size > 0:
            # 75th percentile of foreground distance approximates centerline half-width
            radii.append(float(np.percentile(nz, 75)))
    return float(np.median(radii)) if radii else 3.2


def _apply_morph_thickness(binary_256: np.ndarray, morph_delta: int) -> np.ndarray:
    """Fine-tune black ink thickness on a 256x256 binary glyph (-1=thinner, 0=keep, +1=thicker)."""
    if morph_delta == 0:
        return binary_256
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    if morph_delta < 0:
        # Ink is black (0) on white (255), so dilate expands white -> thins black ink
        return cv2.dilate(binary_256, kernel, iterations=abs(morph_delta))
    return cv2.erode(binary_256, kernel, iterations=morph_delta)


def _calibrate_ai_threshold(
    ai_gray_128_list: list[np.ndarray],
    target_radius_256: float,
    *,
    candidates: tuple[int, ...] = (55, 75, 95, 115, 135, 155, 175, 195),
) -> tuple[int, int]:
    """Choose `(threshold, morph_delta)` on upscaled 256x256 AI glyphs whose median stroke
    thickness best matches the user's handwritten samples (from 0.3mm fine pens to markers).
    """
    if not ai_gray_128_list or target_radius_256 <= 0.5:
        return 145, 0

    upscaled = [
        np.asarray(
            Image.fromarray(g).resize((256, 256), Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        for g in ai_gray_128_list[:24]
    ]

    best_thr = 145
    best_morph = 0
    best_diff = float("inf")
    for thr in candidates:
        bins = [np.where(u < thr, 0, 255).astype(np.uint8) for u in upscaled]
        rad = _measure_median_stroke_radius(bins)
        diff = abs(rad - target_radius_256)
        if diff < best_diff:
            best_diff = diff
            best_thr = thr
            best_morph = 0

    # If still noticeably thicker or thinner at the extreme threshold, test +/-1px morphology
    if best_diff > 0.65:
        base_bins = [np.where(u < best_thr, 0, 255).astype(np.uint8) for u in upscaled]
        for delta in (-1, 1):
            adj_bins = [_apply_morph_thickness(b, delta) for b in base_bins]
            rad = _measure_median_stroke_radius(adj_bins)
            diff = abs(rad - target_radius_256)
            if diff < best_diff - 0.15:
                best_diff = diff
                best_morph = delta

    return best_thr, best_morph


def _decompose_hangul(ch: str) -> tuple[int, int, int] | None:
    """Decompose a modern Hangul syllable into (choseong, jungseong, jongseong) indices."""
    code = ord(ch)
    if 0xAC00 <= code <= 0xD7A3:
        off = code - 0xAC00
        return (off // 588, (off % 588) // 28, off % 28)
    return None


def _compute_jamo_style_weights(target_chars: list[str], ref_chars: list[str]) -> np.ndarray:
    """Compute a (len(target_chars), len(ref_chars)) normalized weight matrix that boosts
    user reference glyphs sharing the same choseong, jungseong, or jongseong.
    """
    ref_decomp = [_decompose_hangul(c) for c in ref_chars]
    mat = np.full((len(target_chars), len(ref_chars)), 0.35, dtype=np.float32)

    for i, tch in enumerate(target_chars):
        t = _decompose_hangul(tch)
        if t is None:
            continue
        for j, r in enumerate(ref_decomp):
            if r is None:
                continue
            w = 0.35
            if t[0] == r[0]:
                w += 2.5
            if t[1] == r[1]:
                w += 1.5
            if t[2] == r[2] and t[2] != 0:
                w += 1.4
            elif (t[2] == 0) == (r[2] == 0):
                w += 0.4
            mat[i, j] = w

    row_sums = mat.sum(axis=1, keepdims=True)
    return mat / np.maximum(row_sums, 1e-6)


class LocalMXFontGenerator(BaseFontGenerator):
    """Runs `HERIUN/mxfontpp-korean-handwriting` directly on the user's local Windows GPU.

    Features:
    - Component-aware jamo style weighting (preserves user's specific 초성/중성/종성 habits)
    - Optional fast Test-Time Fine-Tuning (20 steps of Soft-Dice + L1 on frozen-encoder
      `recon_blocks + decoder`, ~5s on RTX GPU, <1.5 GB VRAM, restores weights after run)
    - Auto-calibrated AI stroke thickness + 1:1 measured height matching + calibrated ASCII baseline
    """

    def __init__(
        self,
        *,
        charset_preset: str = "ksx2350",
        batch_size: int | None = None,
        unify_with_ai: bool = False,
        style_adapt: bool = True,
        adapt_steps: int = 20,
    ) -> None:
        self.charset_preset = charset_preset
        self.batch_size = batch_size
        self.unify_with_ai = unify_with_ai
        self.style_adapt = style_adapt
        self.adapt_steps = max(0, int(adapt_steps))

    def generate(
        self,
        input_dir: Path,
        output_dir: Path,
        target_chars: list[str] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> GenerationResult:
        with _LOCAL_GPU_LOCK:
            return self._generate_locked(
                input_dir,
                output_dir,
                target_chars=target_chars,
                progress_callback=progress_callback,
            )

    def _generate_locked(
        self,
        input_dir: Path,
        output_dir: Path,
        target_chars: list[str] | None = None,
        progress_callback: Callable[[int, str], None] | None = None,
    ) -> GenerationResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        chars = target_chars if target_chars is not None else get_charset_by_preset(self.charset_preset)

        sample_images: dict[str, Image.Image] = {}
        for p in sorted(input_dir.glob("uni*.png")):
            m = _SAFE_GLYPH_PNG_RE.match(p.name)
            if not m:
                continue
            ch = chr(int(m.group(1), 16))
            with Image.open(p) as im:
                sample_images[ch] = im.convert("L").copy()

        if not sample_images:
            raise GeneratorAPIError("로컬 AI 생성에 사용할 샘플 손글씨 이미지가 없습니다.", status_code=400)

        model, device = _get_local_mxfontpp_model()
        base_font_path = _find_local_korean_font()
        if base_font_path is None:
            raise GeneratorAPIError("기본 한글 폰트(malgun.ttf 또는 NanumGothic)를 찾을 수 없습니다.", status_code=500)

        import torch  # type: ignore
        from torchvision import transforms  # type: ignore

        written: list[Path] = []
        # Provisional user sample scaling (used to measure target stroke thickness)
        provisional_user = _scale_match_samples(sample_images, out_size=256, target_fill=0.66)
        user_stroke_radius = _measure_median_stroke_radius(
            [np.asarray(im, dtype=np.uint8) for im in list(provisional_user.values())[:36]]
        )

        if self.unify_with_ai:
            ai_chars = [ch for ch in chars if not (0x21 <= ord(ch) <= 0x7E)]
            ascii_chars = [ch for ch in chars if 0x21 <= ord(ch) <= 0x7E]
        else:
            unseen = [ch for ch in chars if ch not in provisional_user]
            ai_chars = [ch for ch in unseen if not (0x21 <= ord(ch) <= 0x7E)]
            ascii_chars = [ch for ch in unseen if 0x21 <= ord(ch) <= 0x7E]

        # 1. Generate Hangul + Jamo via component-aware MX-Font++ (+ optional fast GPU fine-tuning)
        ai_hangul_heights: list[int] = []
        did_adapt = False
        if ai_chars:
            pil_font = ImageFont.truetype(str(base_font_path), size=180)
            tf = transforms.Compose(
                [
                    transforms.Resize((128, 128)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.5], [0.5]),
                ]
            )
            ref_items = list(sample_images.items())[:48]
            ref_chars = [ch for ch, _ in ref_items]
            ref_imgs_128 = [_normalize_glyph_centered(im, size=128, fill_ratio=0.72) for _, im in ref_items]
            ref_tensors = torch.stack([tf(im) for im in ref_imgs_128]).to(device)
            gen = model.generator
            effective_bs = self.batch_size or (32 if device == "cuda" else 8)
            calibrated_thr: int | None = None
            morph_delta: int = 0

            with torch.no_grad():
                style_facts_all = gen.factorize(gen.encode(ref_tensors), 0)
                style_flat = {
                    k: v.detach().reshape(len(ref_chars), -1)
                    for k, v in style_facts_all.items()
                }
                style_shapes = {k: v.shape[1:] for k, v in style_facts_all.items()}
                del ref_tensors

            # Fast Test-Time Fine-Tuning on CUDA GPU (20 steps on recon_blocks + decoder only)
            saved_weights: list[tuple[Any, Any]] = []
            run_adapt = (
                self.style_adapt
                and self.adapt_steps > 0
                and device == "cuda"
                and len(ref_chars) >= 8
                and hasattr(gen, "recon_blocks")
                and hasattr(gen, "decoder")
            )

            try:
                if run_adapt:
                    ref_targets_01 = torch.stack([transforms.ToTensor()(im) for im in ref_imgs_128]).to(device)
                    ref_content_t = torch.stack(
                        [tf(_render_content_glyph(c, pil_font, size=128)) for c in ref_chars]
                    ).to(device)
                    with torch.no_grad():
                        ref_char_facts = {
                            k: v.detach()
                            for k, v in gen.factorize(gen.encode(ref_content_t), 1).items()
                        }
                    del ref_content_t

                    # Leave-one-out jamo weights so fine-tuning generalizes cleanly to unseen chars
                    w_ref_np = _compute_jamo_style_weights(ref_chars, ref_chars)
                    np.fill_diagonal(w_ref_np, 0.0)
                    w_ref_np = w_ref_np / np.maximum(w_ref_np.sum(axis=1, keepdims=True), 1e-6)
                    w_ref_t = torch.tensor(w_ref_np, dtype=torch.float32, device=device)
                    ref_style_loo = {
                        k: (w_ref_t @ style_flat[k]).reshape(len(ref_chars), *style_shapes[k])
                        for k in style_flat
                    }

                    for p in gen.parameters():
                        p.requires_grad_(False)
                    trainable_params = []
                    orig_params = []
                    for mod in (gen.recon_blocks, gen.decoder):
                        for p in mod.parameters():
                            saved_weights.append((p, p.detach().cpu().clone()))
                            p.requires_grad_(True)
                            trainable_params.append(p)
                            orig_params.append(p.detach().clone())

                    opt = torch.optim.AdamW(trainable_params, lr=2e-4, weight_decay=1e-4)
                    n_ref = len(ref_chars)
                    ft_bs = min(16, n_ref)
                    for _ in range(self.adapt_steps):
                        idx = torch.randperm(n_ref, device=device)[:ft_bs]
                        s_b = {k: v[idx] for k, v in ref_style_loo.items()}
                        c_b = {k: v[idx] for k, v in ref_char_facts.items()}
                        y_b = ref_targets_01[idx]
                        pred = gen.decode(gen.defactorize([s_b, c_b])).clamp(0, 1)

                        l1_loss = torch.abs(pred - y_b).mean()
                        p_ink = 1.0 - pred
                        y_ink = 1.0 - y_b
                        inter = (p_ink * y_ink).sum(dim=(1, 2, 3))
                        dice_loss = (
                            1.0 - (2.0 * inter + 1.0) / (p_ink.sum(dim=(1, 2, 3)) + y_ink.sum(dim=(1, 2, 3)) + 1.0)
                        ).mean()
                        reg_loss = sum(((p - p0) ** 2).mean() for p, p0 in zip(trainable_params, orig_params))
                        loss = 0.5 * l1_loss + 0.5 * dice_loss + 3.0 * reg_loss

                        opt.zero_grad()
                        loss.backward()
                        opt.step()

                    for p in trainable_params:
                        p.requires_grad_(False)
                    del opt, orig_params, ref_targets_01, ref_char_facts, ref_style_loo
                    did_adapt = True

                with torch.no_grad():
                    for start in range(0, len(ai_chars), effective_bs):
                        chunk = ai_chars[start : start + effective_bs]
                        content_tensors = [tf(_render_content_glyph(ch, pil_font, size=128)) for ch in chunk]
                        char_batch = torch.stack(content_tensors).to(device)
                        char_facts = gen.factorize(gen.encode(char_batch), 1)

                        # Component-aware jamo-weighted style combination per target character
                        w_chunk = torch.tensor(
                            _compute_jamo_style_weights(chunk, ref_chars),
                            dtype=torch.float32,
                            device=device,
                        )
                        m_style_b = {
                            k: (w_chunk @ style_flat[k]).reshape(len(chunk), *style_shapes[k])
                            for k in style_flat
                        }

                        out_batch = gen.decode(gen.defactorize([m_style_b, char_facts]))
                        out_np = (out_batch[:, 0].clamp(0, 1).cpu().numpy() * 255.0).astype(np.uint8)

                        if calibrated_thr is None:
                            calibrated_thr, morph_delta = _calibrate_ai_threshold(list(out_np), user_stroke_radius)

                        for ch, glyph_128 in zip(chunk, out_np):
                            gray_256 = np.asarray(
                                Image.fromarray(glyph_128).resize((256, 256), Image.Resampling.BICUBIC),
                                dtype=np.uint8,
                            )
                            crisp = np.where(gray_256 < calibrated_thr, 0, 255).astype(np.uint8)
                            crisp = _apply_morph_thickness(crisp, morph_delta)

                            if len(ai_hangul_heights) < 200 and 0xAC00 <= ord(ch) <= 0xD7A3:
                                ys = np.where(crisp < 175)[0]
                                if ys.size > 0:
                                    ai_hangul_heights.append(int(ys.max() - ys.min() + 1))

                            dst = output_dir / f"uni{ord(ch):04X}.png"
                            Image.fromarray(crisp).save(dst)
                            written.append(dst)
            finally:
                # Always restore pretrained decoder weights so cached model stays pristine
                if saved_weights:
                    with torch.no_grad():
                        for p, orig_cpu in saved_weights:
                            p.copy_(orig_cpu.to(p.device))
                            p.requires_grad_(False)
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # 2. Save user original samples scaled 1:1 to measured AI Hangul height (unless unify_with_ai)
        if not self.unify_with_ai:
            measured_fill = (
                float(np.clip(float(np.median(ai_hangul_heights)) / 256.0, 0.56, 0.78))
                if ai_hangul_heights
                else 0.66
            )
            matched_user = _scale_match_samples(sample_images, out_size=256, target_fill=measured_fill)
            for ch, img in matched_user.items():
                dst = output_dir / f"uni{ord(ch):04X}.png"
                img.save(dst)
                written.append(dst)

        # 3. Render ASCII cleanly on calibrated typographic baseline (no bottom clipping)
        if ascii_chars:
            ascii_font_path = _find_local_ascii_handwriting_font() or base_font_path
            ascii_font = _make_calibrated_ascii_font(ascii_font_path, target_cap_height=136, baseline_y=198, size=256)
            for ch in ascii_chars:
                dst = output_dir / f"uni{ord(ch):04X}.png"
                _render_ascii_glyph(ch, ascii_font, size=256, baseline_y=198).save(dst)
                written.append(dst)

        mode_tag = "unified" if self.unify_with_ai else "balanced"
        adapt_tag = "+adapted" if did_adapt else "+jamo"
        return GenerationResult(
            output_dir=output_dir,
            glyph_files=sorted(set(written)),
            generator_name=f"LocalMXFontGenerator ({device}, {mode_tag}{adapt_tag})",
        )
