"""One-command NVIDIA GPU (CUDA) installer for FontMakeronPC.

Avoids pip's `--extra-index-url` pitfall where PyPI's CPU-only PyTorch wheel
silently overrides the CUDA build. Run with:
    .\\.venv\\Scripts\\python.exe scripts/install_gpu.py   (Windows)
    ./.venv/bin/python scripts/install_gpu.py             (Linux)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
REQ_GPU = ROOT_DIR / "requirements-gpu.txt"
CUDA_INDEXES = [
    ("cu126", "https://download.pytorch.org/whl/cu126"),
    ("cu124", "https://download.pytorch.org/whl/cu124"),
]


def _run(cmd: list[str]) -> int:
    print(">>>", " ".join(cmd), flush=True)
    return subprocess.call(cmd)


def main() -> int:
    py = sys.executable
    installed_cuda = False

    for tag, idx_url in CUDA_INDEXES:
        print(f"\n[1/2] CUDA PyTorch ({tag}) 설치 시도 중...", flush=True)
        rc = _run([
            py, "-m", "pip", "install",
            "--force-reinstall",
            "torch", "torchvision",
            "--index-url", idx_url,
        ])
        if rc == 0:
            installed_cuda = True
            break
        print(f"[안내] {tag} 설치 실패 (코드 {rc}), 다음 CUDA 인덱스로 재시도합니다...", flush=True)

    if not installed_cuda:
        print("\n[오류] CUDA PyTorch 설치에 실패했습니다. Python 버전(3.10~3.13) 및 네트워크를 확인해 주세요.")
        return 1

    print("\n[2/2] MX-Font++ AI 의존성 설치 중...", flush=True)
    rc = _run([py, "-m", "pip", "install", "-r", str(REQ_GPU)])
    if rc != 0:
        return rc

    print("\n[검증] PyTorch CUDA GPU 감지 확인:", flush=True)
    verify_code = (
        "import torch; "
        "print('  torch:', torch.__version__, '| cuda build:', torch.version.cuda, '| cuda available:', torch.cuda.is_available()); "
        "print('  GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '미감지 (NVIDIA 드라이버 확인 필요)')"
    )
    return _run([py, "-c", verify_code])


if __name__ == "__main__":
    raise SystemExit(main())
