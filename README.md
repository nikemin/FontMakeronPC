# FontMakeronPC

> Local PC Korean handwriting font (`.ttf`) maker powered by **RapidOCR** and **MX-Font++** GPU AI.

노트에 쓴 **손글씨 사진 한 장**을 올리면, 내 PC의 **NVIDIA GPU(`MX-Font++`)**에서 원클릭으로 **12pt에서도 선명하게 읽히는 한글 TrueType 폰트(`.ttf`)**를 만들어 주는 웹 애플리케이션입니다. 프린터나 전용 격자 양식 없이 흰 종이나 노트에 자유롭게 쓴 글씨만으로 동작합니다.

> **지원 범위 (3가지):**
> 1. **채택 글자만:** 인식된 내 손글씨만 즉시 변환 (약 2초, GPU 불필요)
> 2. **완성형 한글 2,350자 (추천):** 일상 한글 2,350자 전체를 내 필체로 생성 (약 15~30초)
> 3. **풀세트 11,317자:** 현대 한글 전체 11,172자(`가`~`힣`) + 단독 자모 51자(`ㅋㅋ`, `ㅠㅠ`) + 영문·숫자·기호 94자

---

## 핵심 기능

- **프린터·양식 없는 자유 손글씨 인식 (`core/freehand.py`)**
  - 무료 한국어 OCR(`RapidOCR` ONNX) 기반 자동 글자 분리·인식
  - 밀림 방지 정렬(`SequenceMatcher`), "내가 쓴 문장" 입력 시 오인식 자동 교정, 웹 검수 그리드
- **내 PC GPU 원클릭 AI 생성 (`core/generator.py`)**
  - `HERIUN/mxfontpp-korean-handwriting` (MIT) 자동 다운로드 및 스타일 1회 캐싱(**VRAM ~1.2GB**, 4GB/6GB GPU 안전)
  - 자모별 스타일 가중치 + 즉석 미세학습(`내 필체 정밀 학습`, 약 5초)으로 필체 유사도 향상
  - 사용자 펜 굵기·크기 1:1 자동 밸런스 맞춤 + **전체 글자 100% AI 통일 생성** 옵션, 영문·숫자·기호 기준선 자동 보정
- **멀티코어 병렬 TTF 빌드 (`core/font_builder.py`)**
  - `vtracer` + `fontTools` 기반 고속 벡터화, 12pt 자동 크기 정규화, 한글 반고정폭 자간 리듬 통일, 내부 구멍(`ㅇ`, `ㅁ`, `ㅎ`, `ㅂ`) 보존
- **단일 화면 3단계 웹 UI (`app.py`, `static/`)**
  - 사진 올리기 → 글자 검수 및 생성 → 실시간 웹 폰트 미리보기(`12pt~48pt`) & `.ttf` 다운로드

---

## 사전 요구사항

| 항목 | 권장 사양 | 비고 |
| --- | --- | --- |
| **OS** | Windows 10/11 (Linux CUDA 호환) | Windows PowerShell 기준 설치 스크립트 제공 |
| **Python** | 3.10 ~ 3.13 (64-bit) | PyTorch CUDA 휠 호환 버전 |
| **GPU** | NVIDIA GPU (VRAM 4GB 이상) | 미설치 시에도 `채택 글자만` 모드 및 CPU 폴백 동작 |
| **최초 다운로드** | 인터넷 연결 필요 (최초 1회) | `RapidOCR` ONNX 모델 + Hugging Face `HERIUN/mxfontpp-korean-handwriting` (~120MB) 자동 다운로드 |

> **참고:** `MX-Font++` 모델은 커스텀 모델 아키텍처를 사용하므로 Hugging Face `transformers` 로드 시 `trust_remote_code=True`가 적용됩니다.

---

## 빠른 시작 (Windows PowerShell)

가상환경 활성화(`Activate.ps1`) 없이 `.\.venv\Scripts\python.exe`로 바로 실행합니다.

### 1. 최초 1회 설치
```powershell
git clone https://github.com/nikemin/FontMakeronPC.git
cd FontMakeronPC

python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/install_gpu.py
```

<details>
<summary>Linux (NVIDIA GPU) 설치 명령어</summary>

```bash
git clone https://github.com/nikemin/FontMakeronPC.git
cd FontMakeronPC

python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python scripts/install_gpu.py
```
</details>

### 2. 서버 실행
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 47291
```
브라우저에서 **`http://localhost:47291`**에 접속합니다. *(8000/8080 충돌을 피하기 위해 포트 `47291` 사용)*

> **같은 Wi-Fi 스마트폰에서 접속하려면:** 신뢰할 수 있는 가정 내 네트워크에서만 `--host 0.0.0.0`으로 실행한 뒤, 스마트폰 브라우저에서 `http://<PC 로컬 IP>:47291`로 접속하세요.

---

## 사용 방법 (3단계)

1. **손글씨 사진 올리기**
   - 흰 종이나 노트에 검은 펜으로 20~50자 정도 쓰고 촬영해 업로드합니다.
   - *내가 쓴 문장*을 함께 입력하면 OCR 오인식이 자동으로 교정됩니다.
2. **글자 검수 및 생성**
   - 잘못 인식된 글자만 클릭해 수정하고, 모양이 어색한 글자는 체크를 해제합니다.
   - **`완성형 한글 2,350자`** 또는 **`풀세트 11,317자`**를 선택합니다.
   - 원본/AI 간 차이를 없애고 균일한 톤을 원한다면 **`전체 글자 100% AI 통일 생성`**을 체크합니다.
   - **`내 폰트 만들기 (.ttf)`** 클릭 *(최초 1회만 MX-Font++ 모델 ~120MB 자동 다운로드)*
3. **미리보기 및 설치**
   - `12pt`~`48pt`로 자유롭게 문장을 쳐보고 **`TTF 폰트 다운로드`**를 눌러 OS에 설치합니다.

---

## 테스트 실행 (`pytest`)

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 디렉터리 구조

```text
FontMakeronPC/
├── app.py                  # FastAPI 웹 서버 (업로드 제한, 작업 폴더 자동 정리)
├── requirements.txt        # 기본 웹/OCR/폰트 빌드 의존성
├── requirements-gpu.txt    # 로컬 GPU AI 모델 의존성
├── scripts/
│   └── install_gpu.py      # CUDA PyTorch + AI 의존성 원클릭 설치
├── core/
│   ├── exceptions.py       # 커스텀 예외
│   ├── charset.py          # 2,350자 / 11,317자 문자셋 정의
│   ├── preprocess.py       # EXIF 보정, 이진화, 점 노이즈 제거, 획 굵기 보정
│   ├── freehand.py         # 자유 손글씨 OCR 분리·정렬·크롭
│   ├── generator.py        # 로컬 GPU MX-Font++ AI 생성 및 자동 밸런스 튜닝
│   └── font_builder.py     # 멀티코어 병렬 SVG 벡터화 및 TTF 패키징
├── static/                 # 단일 화면 3단계 웹 UI (HTML/CSS/Vanilla JS)
├── tests/                  # pytest 단위/통합 테스트
├── workspace/              # 임시 작업 파일 (.gitkeep만 추적, 최근 20개 자동 유지)
└── LICENSE                 # MIT License
```

---

## 오픈소스 및 모델 출처

- **MX-Font++ Korean Handwriting Model:** [`HERIUN/mxfontpp-korean-handwriting`](https://huggingface.co/HERIUN/mxfontpp-korean-handwriting) (MIT License)
- **OCR:** [`RapidOCR`](https://github.com/RapidAI/RapidOCR) (Apache-2.0 License)
- **Vectorization & Font Packaging:** [`vtracer`](https://github.com/visioncortex/vtracer) (MIT License), [`fontTools`](https://github.com/fonttools/fonttools) (MIT License)

## 라이선스

이 프로젝트는 [MIT License](LICENSE)를 따릅니다.
