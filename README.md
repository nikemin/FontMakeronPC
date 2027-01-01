# MyFontMaker (v1.0)

노트에 쓴 **손글씨 사진 한 장**을 올리면, 내 Windows PC의 **NVIDIA GPU(`MX-Font++`)**에서 원클릭으로 **12pt에서도 선명하게 읽히는 한글 TrueType 폰트(`.ttf`)**를 만들어 주는 웹 애플리케이션입니다.

> **지원 범위 (3가지):**
> 1. **채택 글자만:** 인식된 내 손글씨만 즉시 변환 (약 2초)
> 2. **완성형 한글 2,350자 (추천):** 일상 한글 2,350자 전체를 내 필체로 생성 (약 15~30초)
> 3. **풀세트 11,317자:** 현대 한글 전체 11,172자(`가`~`힣`) + 단독 자모 51자(`ㅋㅋ`, `ㅠㅠ`) + 영문·숫자·기호 94자

---

## 핵심 기능
- **프린터·양식 없는 자유 손글씨 인식 (`core/freehand.py`)** — 무료 한국어 OCR(`RapidOCR`) 자동 글자 분리·인식, 밀림 방지 정렬, "내가 쓴 문장" 오인식 자동 교정, 웹 검수 그리드.
- **내 PC NVIDIA GPU 원클릭 AI 생성 (`core/generator.py`)** — `HERIUN/mxfontpp-korean-handwriting` (MIT) 자동 다운로드, 스타일 1회 캐싱(**VRAM ~1.2GB**, 4GB/6GB GPU 안전), 사용자 펜 굵기·크기 1:1 자동 밸런스 맞춤 + **전체 글자 100% AI 통일 생성** 옵션, 영문·숫자·기호 기준선 자동 보정.
- **멀티코어 병렬 TTF 빌드 (`core/font_builder.py`)** — `vtracer` + `fontTools`, 12pt 자동 크기 정규화, 한글 반고정폭 자간 리듬 통일, 내부 구멍(`ㅇ`, `ㅁ`, `ㅎ`, `ㅂ`) 보존.
- **단일 화면 3단계 웹 UI (`app.py`, `static/`)** — 사진 올리기 → 글자 검수 및 생성 → 실시간 웹 폰트 미리보기(`12pt~48pt`) & `.ttf` 다운로드.

---

## 빠른 실행 (Windows PC · NVIDIA GPU)

PowerShell에서 가상환경 활성화(`Activate.ps1`) 없이 `.\.venv\Scripts\python.exe`로 바로 실행합니다.

### 최초 1회 설치
```powershell
cd MyFontMaker
git pull origin main

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/install_gpu.py
```

### 실행 (매번 이 1줄만)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 47291 --reload
```
브라우저에서 `http://localhost:47291` 접속 (같은 Wi-Fi 스마트폰: `http://<PC 로컬 IP>:47291`).

---

## 테스트 실행 (`pytest`)
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 디렉터리 구조
```text
MyFontMaker/
├── app.py                  # FastAPI 웹 서버
├── requirements.txt        # 기본 웹/OCR/폰트 빌드 의존성
├── requirements-gpu.txt    # 로컬 GPU AI 모델 의존성
├── scripts/
│   └── install_gpu.py      # Windows CUDA PyTorch + AI 의존성 1줄 설치
├── core/
│   ├── exceptions.py       # 커스텀 예외
│   ├── charset.py          # 2,350자 / 11,317자 문자셋 정의
│   ├── preprocess.py       # EXIF 보정, 이진화, 점 노이즈 제거, 획 굵기 보정
│   ├── freehand.py         # 자유 손글씨 OCR 분리·정렬·크롭
│   ├── generator.py        # 로컬 GPU MX-Font++ AI 생성 및 자동 밸런스 튜닝
│   └── font_builder.py     # 멀티코어 병렬 SVG 벡터화 및 TTF 패키징
├── static/                 # 단일 화면 3단계 웹 UI (HTML/CSS/Vanilla JS)
├── tests/                  # pytest 단위/통합 테스트
├── GUIDE.md                # 간단 사용 가이드
└── workspace/              # 임시 작업 파일 (.gitkeep만 추적)
```

> *(참고: 이전 A4 격자 양식 및 Colab/Modal 외부 워커 버전은 Git 태그 `v0.9.1`에 그대로 백업되어 있습니다.)*
