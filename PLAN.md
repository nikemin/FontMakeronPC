# MyFontMaker 아키텍처 설계 및 구현 계획 (`PLAN.md`)

> **Revision 2 반영 사항:** 자가 검토에서 도출된 6가지 보완점(한글 내부 구멍 Winding Order 처리, 셀 기준 고정 스케일 유지, 인쇄 안전 여백·EXIF 정규화·CLAHE 재시도, FastAPI 스레드풀 처리, `.gitignore` 정적 SVG 예외, 36자 샘플 세트 구성)을 설계에 반영했습니다.

## 1. 프로젝트 개요 및 목표
**MyFontMaker**는 사용자가 전용 A4 격자 양식에 손글씨를 작성하고 스마트폰으로 촬영해 업로드하면, 이를 자동으로 전처리·벡터화하여 설치 가능한 한글 TrueType 폰트(`.ttf`)로 생성해 주는 웹 애플리케이션입니다.

- **Phase 1 (MVP):** AI 생성 없이 사용자가 양식에 직접 작성한 샘플 글자(기본 36자, 28~40자 범위 커스텀 가능)를 사진 촬영 → 보정/크롭 → 벡터화 → `.ttf` 생성 → 웹 미리보기(`@font-face`) 및 다운로드까지 연결하는 엔드투엔드 파이프라인 구축.
- **Phase 2 (AI 확장 준비):** 소량(28~40자)의 크롭된 손글씨를 입력받아 KS X 1001 완성형 2,350자를 생성하는 Few-shot AI 추론 인터페이스(`core/generator.py`)를 분리 설계. 로컬 GPU(VRAM 6GB 제약) 또는 외부 API(Colab/원격 서버) 백엔드로 교체 가능하도록 구성(Phase 1에서는 `PassthroughGenerator`로 연결).

---

## 2. 전체 시스템 아키텍처

### 2.1 파이프라인 데이터 흐름
```text
[1. 템플릿 생성 (core/template_gen.py)]
   └─> A4 PDF 양식 (15mm 안전 여백, ArUco 마커 4개 + Quiet Zone + 6x6 격자 + 가이드 라벨)
   └─> template_meta.json (표준 캔버스 크기, 마커 ID/좌표, 셀별 유니코드·ROI 좌표)

[2. 사진 업로드 (static/ -> app.py)]
   └─> workspace/<job_id>/input.<ext>

[3. 이미지 전처리 (core/preprocess.py)]
   ├─> 안전한 이미지 로드 (Windows 한글 경로 대응 + EXIF Orientation 정규화) & 해상도 검증
   ├─> ArUco 마커 4개 탐지 (ID 0~3, 실패 시 CLAHE 대비 보정 후 1회 재시도) -> 원근 변환
   ├─> 조명 평탄화 + 적응형 이진화 (Adaptive Thresholding) + 노이즈 제거
   └─> 셀 기준 고정 스케일 크롭 (크기·기준선 비율 보존) -> 빈 칸 판별 -> cropped/uniXXXX.png

[4. 폰트 글리프 생성기 인터페이스 (core/generator.py)]
   ├─> Phase 1: PassthroughGenerator (cropped/ -> glyphs/ 그대로 전달)
   └─> Phase 2: LocalGPUGenerator (VRAM 6GB 청크 추론) / RemoteAPIGenerator (Colab 등)

[5. 벡터화 및 TTF 빌드 (core/font_builder.py)]
   ├─> PNG -> SVG 일괄 벡터화 (vtracer 기본, potrace 옵션)
   ├─> SVG Path 파싱 -> 내부 구멍(Counter/Hole) 보존 & TrueType Winding Order(외곽 CW / 구멍 CCW) 정규화
   ├─> Y축 반전 -> 셀 기준 Baseline 정렬 + 글자별 수평 좌우 여백(Sidebearing/Advance Width) 계산
   ├─> Cubic -> Quadratic 베지어 변환 (Cu2QuPen) -> TrueType 글리프 작성 (TTGlyphPen)
   └─> .ttf 패키징 (fontTools FontBuilder) -> workspace/<job_id>/output/<font_name>.ttf

[6. 결과 제공 (app.py -> static/)]
   └─> 생성 통계(성공/빈 칸/경고) 반환 + @font-face 실시간 타이핑 미리보기 + TTF 다운로드
```

### 2.2 디렉터리 구조
```text
MyFontMaker/
├── .gitignore                 # 가상환경, 임시 파일, 산출물, AI 모델 가중치 제외
├── README.md                  # Windows 환경 구성 및 실행 가이드
├── PLAN.md                    # 아키텍처 설계 및 검증 계획 (본 문서)
├── app.py                     # FastAPI 엔트리포인트 및 API 라우터
├── requirements.txt           # Python 의존성 목록
├── core/
│   ├── __init__.py
│   ├── exceptions.py          # 파이프라인 전용 커스텀 예외 및 에러 코드 정의
│   ├── template_gen.py        # A4 PDF 양식 및 좌표 메타데이터 JSON 생성
│   ├── preprocess.py          # EXIF 정규화, ArUco 보정, 이진화, 고정 스케일 크롭
│   ├── generator.py           # AI 생성기 추상 클래스(BaseFontGenerator) 및 Passthrough 구현
│   └── font_builder.py        # SVG 변환, 구멍/방향 정규화 및 fontTools 기반 TTF 패키징
├── static/
│   ├── index.html             # 모바일 대응 단일 페이지 UI
│   ├── styles.css             # 반응형 스타일시트
│   └── app.js                 # 업로드, 상태 표시, @font-face 미리보기 로직
├── tests/
│   ├── __init__.py
│   ├── synthetic_sheet.py     # 가상 손글씨 + 원근/조명 왜곡 테스트 이미지 생성기
│   ├── test_template_gen.py   # PDF/JSON 생성 및 좌표 정합성 테스트
│   ├── test_preprocess.py     # ArUco 보정, 크롭, 예외 상황(마커 누락/저해상도/빈 칸) 테스트
│   ├── test_font_builder.py   # SVG 변환, 내부 구멍(ㅇ/ㅁ) 유지, TTF 빌드/렌더링 검증 테스트
│   └── test_pipeline_e2e.py   # 가상 촬영본 -> TTF 전체 파이프라인 및 FastAPI 엔드포인트 테스트
└── workspace/
    └── .gitkeep               # 작업별 임시 폴더(<job_id>/) 루트 (.gitkeep만 Git 추적)
```

---

## 3. 모듈별 상세 설계

### 3.1 템플릿 생성 모듈 (`core/template_gen.py`)
- **표준 캔버스 규격:** A4 (210mm × 297mm), **300 DPI 기준 `2480 × 3508 px`**를 표준 정규화 좌표계로 사용.
- **인쇄 안전 여백 및 ArUco 마커 배치:**
  - 일반 가정용 프린터의 인쇄 불가 영역(5~10mm)을 고려해 사방 최소 **15mm (`~177 px`) 안전 여백** 확보.
  - 사전(Dictionary): `cv2.aruco.DICT_4X4_50`.
  - 4개 모서리에 고유 ID 배치: 좌상단 `ID=0`, 우상단 `ID=1`, 우하단 `ID=2`, 좌하단 `ID=3`.
  - 각 마커 주변에 최소 마커 1~2셀 이상의 **흰색 Quiet Zone**을 두어 인식률 극대화.
  - 각 마커의 기준점(중심 또는 외곽 코너) 좌표를 `template_meta.json`에 명시하여 생성과 인식 간 좌표 오차 제거.
- **격자 및 기본 36자 샘플 세트 (6열 × 6행):**
  - 기본 36자는 웹 미리보기에서 자연스러운 문장을 테스트할 수 있고, 내부 구멍(`ㅇ`, `ㅁ`, `ㅎ`, `ㅂ`)과 받침 구조가 골고루 포함되도록 구성 (커스텀 28~40자 입력도 지원):
    - 기본 36자 예시: `가 나 다 라 마 바 사 아 자 차 카 타 파 하 고 노 도 로 모 보 소 오 한 글 폰 트 만 들 기 안 녕 하 세 요 좋 은` (중복 제거된 36자: `가나다라마바사아자차카타파하고노도로모보소오한글폰트만들기안녕세요좋은날`)
  - 각 칸은 **상단 라벨 영역(글자 표기)** + **하단 필기 박스(정사각형)**로 분리하여 필기 영역 크롭 시 라벨 텍스트가 글씨에 섞이지 않도록 설계.
  - 필기 박스 내부에는 아주 연한 회색의 십자 보조선(기준선 가이드 포함)을 인쇄하되, 크롭 시 박스 테두리 안쪽 패딩(약 8~10%)을 적용해 테두리 선을 물리적으로 배제.
- **PDF 생성 라이브러리:** `reportlab` (순수 Python, Windows `.venv` 완벽 호환).
  - 한글 라벨 출력을 위한 OS별 폰트 자동 탐색:
    1. Windows: `C:\Windows\Fonts\malgun.ttf` (맑은 고딕) / `gulim.ttc`
    2. Linux/macOS (테스트·CI 환경): `/usr/share/fonts/truetype/nanum/NanumGothic.ttf`, `NotoSansCJK` 등 탐색 후 미발견 시 코드포인트(`U+XXXX`) 라벨로 안전 폴백.

### 3.2 이미지 전처리 모듈 (`core/preprocess.py`)
- **안전한 이미지 로딩, EXIF 정규화 및 해상도 검증:**
  - Windows 한글 경로 미지원 버그를 피하기 위해 `PIL.Image.open()` + `ImageOps.exif_transpose()`로 로드하여 **스마트폰 EXIF 회전 메타데이터를 먼저 정규화**한 뒤 NumPy BGR 배열로 변환(저장 시에는 `cv2.imencode` + `Path.write_bytes` 사용).
  - 최소 해상도 검증: 단변 `1000px` 미만(또는 감지된 마커 영역 폭 `800px` 미만)일 경우 `LowResolutionError` 반환.
- **ArUco 마커 탐지 및 원근 변환:**
  - OpenCV 4.7+ 표준 API (`cv2.aruco.ArucoDetector`) 사용.
  - **2단계 탐지(Fallback):** 1차 원본 그레이스케일에서 4개 마커가 모두 검출되지 않으면, **CLAHE(대비 제한 적응 히스토그램 평활화)**를 적용해 자동으로 1회 재탐지 시도.
  - 최종적으로 4개 마커(`0, 1, 2, 3`) 중 하나라도 누락되면 누락 위치(좌상단/우상단/우하단/좌하단)를 명시한 `MarkerDetectionError` 반환.
  - `cv2.getPerspectiveTransform()` + `cv2.warpPerspective()`로 표준 캔버스(`2480 × 3508 px`)에 정합.
- **조명 보정 및 이진화:**
  - 그림자·조명 불균형 제거를 위해 배경 평탄화(큰 커널 Morphological Close 또는 Gaussian Blur 기반 정규화) 적용.
  - `cv2.adaptiveThreshold(..., ADAPTIVE_THRESH_GAUSSIAN_C, THRESH_BINARY, blockSize, C)`로 글씨(검정 `0`)와 배경(흰색 `255`) 분리.
  - Connected Components 면적 필터링으로 미세 점 노이즈 제거.
- **셀 기준 고정 스케일 크롭 및 빈 칸 판별:**
  - `template_meta.json`의 각 필기 박스 좌표에서 내부 마진(테두리 제외)을 적용해 ROI 추출.
  - 전경(검은 픽셀) 비율이 임계값(예: `< 0.3%`) 미만이면 **빈 칸**으로 판별하여 경고 목록(`skipped_chars`)에 기록하고 스킵.
  - **크기·기준선 비율 보존:** 개별 글자를 Tight Bounding Box로 억지 확대하지 않고, **셀 내부 영역을 고정 스케일로 `256 × 256 px` 정규화**하여 `uniXXXX.png`(예: `가` → `uniAC00.png`)로 저장. 이를 통해 글자 간 상대 크기(`ㅡ` vs `한`)와 수직 기준선(Baseline) 일관성을 유지.
  - 인식된 유효 글자가 0개일 경우 `EmptySheetError` 반환.

### 3.3 AI 생성기 인터페이스 (`core/generator.py`)
Phase 2 확장을 고려한 전략 패턴(Strategy Pattern) 구조:
```python
class BaseFontGenerator(ABC):
    @abstractmethod
    def generate(
        self,
        input_dir: Path,
        output_dir: Path,
        target_chars: list[str] | None = None,
    ) -> GenerationResult:
        """크롭된 소량 손글씨 PNG 디렉터리를 받아 목표 글자 PNG 디렉터리를 생성한다."""
```
- **Phase 1 구현체 (`PassthroughGenerator`):**
  - `input_dir`의 `uniXXXX.png` 파일들을 그대로 `output_dir`로 전달하여 파이프라인 검증.
- **Phase 2 확장 설계 (인터페이스 분리, Phase 1 완료 후 별도 구현):**
  - `LocalMXFontGenerator`: VRAM 6GB 환경에 맞춰 소규모 배치(`batch_size=8~16`), `fp16` 혼합 정밀도, 청크 단위 추론 및 캐시 정리(`torch.cuda.empty_cache()`) 지원.
  - `RemoteAPIGenerator`: Google Colab 또는 원격 GPU 서버의 HTTP API 호출로 전환 가능.

### 3.4 벡터화 및 TTF 빌드 모듈 (`core/font_builder.py`)
- **PNG → SVG 벡터화:**
  - **기본 엔진: `vtracer` (Python 패키지)** — Rust 기반 고속 벡터화, Windows 사전 빌드 휠 제공(외부 바이너리 불필요).
  - **선택적 대체 엔진: `potrace` CLI** — 추상화된 `Vectorizer` 인터페이스로 분리해 필요 시 `potrace.exe` 호출 가능.
- **내부 구멍(Counter/Hole) 보존 및 Winding Order 정규화 (핵심 품질 포인트):**
  - 한글의 `ㅇ`, `ㅁ`, `ㅎ`, `ㅂ` 등 닫힌 고리가 검게 메워지지 않도록 SVG 파싱 시 **검은색 전경 경로(Compound Path 포함)만 정확히 추출**하고, 각 윤곽선(Contour)의 포함 관계(바깥 외곽선 vs 안쪽 구멍)를 계산하여 TrueType 표준 방향(**외곽선: 시계방향 CW / 내부 구멍: 반시계방향 CCW**)으로 명시적 정규화(`AreaPen` / `ReverseContourPen` 활용).
- **SVG → TTF 패키징 (`fontTools` 순수 Python 스택):**
  - Windows `.venv`에 네이티브 설치되는 `fontTools` (`FontBuilder`, `SVGPath`, `Cu2QuPen`, `TTGlyphPen`, `TransformPen`) 사용.
  - **메트릭 및 좌표 정규화:**
    - `unitsPerEm = 1000`, `ascender = 800`, `descender = -200`, `baseline = 0`.
    - SVG(Y-down) → TrueType(Y-up) 변환 적용.
    - **수직 위치:** 셀 기준 고정 스케일을 그대로 매핑하여 글자 간 기준선(Baseline) 일관성 유지.
    - **수평 여백(Sidebearing):** 각 글리프의 실제 수평 바운딩 박스(`xMin`, `xMax`)를 기준으로 일관된 좌우 여백(`LSB`, `RSB`, 예: 각 60~80 units)을 부여해 자연스러운 자간(`advanceWidth`) 계산.
    - 필수 글리프 자동 포함: `.notdef`(빈 사각형), `space`(`U+0020`, 폭 500).
    - TrueType 필수 테이블(`head`, `hhea`, `maxp`, `OS/2`, `hmtx`, `cmap`, `loca`, `glyf`, `name`, `post`) 구성 및 `TTFont.save()` 출력.

### 3.5 웹 인터페이스 (`app.py`, `static/`)
- **FastAPI 엔드포인트 (CPU 집약 작업은 일반 `def` 핸들러로 스레드풀 실행, 이벤트 루프 블로킹 방지):**
  - `GET /`: 정적 프론트엔드(`static/index.html`) 서빙.
  - `GET /api/template/pdf`: 기본(또는 커스텀) 글자 세트의 A4 PDF 다운로드.
  - `GET /api/template/meta`: 현재 템플릿의 글자 목록 및 격자 정보 반환.
  - `POST /api/generate`: 업로드 사진(`multipart/form-data`) + 폰트 이름(`font_name`) 수신 → `workspace/<job_id>/` 생성 → 상태 메타데이터(`status.json`) 기록 → 전처리 → 생성기(Passthrough) → TTF 빌드 실행 → JSON 결과 반환 (`job_id`, `ttf_url`, `processed_chars`, `skipped_chars`, `warnings`).
  - `GET /api/jobs/{job_id}`: 작업 상태 및 결과 조회 (Phase 2 비동기 폴링 확장 대비).
  - `GET /api/fonts/{job_id}/{filename}`: 생성된 `.ttf` 파일 다운로드 및 `@font-face` 로딩용 서빙 (`Content-Type: font/ttf`).
- **모바일 대응 프론트엔드 (`static/`):**
  - 별도 빌드 도구 없이 HTML5 / CSS3 / Vanilla JS로 작성.
  - 3단계 직관적 UX:
    1. **양식 다운로드** (A4 100% 배율 인쇄 권장 + 4개 모서리 마커 촬영 가이드)
    2. **사진 업로드** (모바일 카메라 촬영 및 앨범 선택 지원, 업로드 미리보기, 처리 상태 표시)
    3. **실시간 미리보기 및 다운로드** (`FontFace` API로 동적 로드 후 문장 입력 테스트 + `.ttf` 다운로드 버튼).

---

## 4. `.gitignore` 구성안
가상환경, 캐시, `workspace/` 임시 산출물, AI 모델 가중치, 환경 변수 파일을 제외하되 `static/` 내 정적 SVG 자산은 보호하도록 구성합니다.

```gitignore
# Python & Virtual Environments
.venv/
venv/
env/
__pycache__/
*.py[cod]
*$py.class
*.egg-info/
.pytest_cache/
.coverage
htmlcov/

# Environment & Secrets
.env
.env.*

# Workspace & Generated Outputs (keep workspace dir via .gitkeep)
workspace/*
!workspace/.gitkeep
*.ttf
*.otf
*.woff
*.woff2
*.pdf
*.svg
!static/**/*.svg

# AI Model Weights (Phase 2)
*.pt
*.pth
*.onnx
*.safetensors
*.ckpt
*.bin

# IDE & OS
.vscode/
.idea/
.DS_Store
Thumbs.db
```

---

## 5. 의존성 및 외부 바이너리 설치 방법 (Windows 기준)

### 5.1 Python 패키지 (`requirements.txt`)
모든 핵심 패키지는 Windows(Python 3.10+, 64-bit)용 사전 빌드 휠(Wheel)을 제공하여 별도 외부 바이너리 없이 `.venv`에 즉시 설치됩니다.

| 패키지 | 용도 | Windows 호환성 |
|---|---|---|
| `fastapi>=0.115.0` | 백엔드 웹 프레임워크 | 순수 Python |
| `uvicorn[standard]>=0.30.0` | ASGI 웹 서버 | Windows wheel 지원 |
| `python-multipart>=0.0.9` | 이미지 파일 업로드 파싱 | 순수 Python |
| `opencv-python>=4.9.0` | ArUco 탐지, 원근 변환, 이진화 | Windows wheel 지원 (`cv2.aruco` 내장) |
| `numpy>=1.26.0` | 이미지 행렬 연산 | Windows wheel 지원 |
| `Pillow>=10.3.0` | EXIF 회전 보정, 이미지 I/O, 테스트 렌더링 | Windows wheel 지원 |
| `reportlab>=4.2.0` | A4 PDF 양식 생성 | 순수 Python |
| `vtracer>=0.6.11` | PNG → SVG 고속 벡터화 | Windows Rust wheel 지원 (외부 바이너리 불필요) |
| `fonttools>=4.53.0` | SVG 파싱, Cu2Qu 변환, TTF 패키징 | 순수 Python / Windows wheel 지원 |
| `pytest>=8.2.0` | 단위 및 E2E 테스트 | 순수 Python |
| `httpx>=0.27.0` | FastAPI `TestClient` 테스트용 | 순수 Python |

### 5.2 Windows 가상환경 구성 명령어 (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 47291 --reload
```

### 5.3 (선택) 외부 바이너리 설치 안내 — Potrace
기본 파이프라인은 `vtracer`를 사용하므로 **별도 설치가 필요 없습니다**. 추후 `potrace` 엔진을 선택적으로 사용할 경우:
1. [Potrace 공식 배포 페이지](https://potrace.sourceforge.net/#downloading)에서 Windows 64-bit ZIP(`potrace-1.16.win64.zip`) 다운로드.
2. 압축 해제 후 `potrace.exe` 경로를 Windows 시스템 환경 변수 `PATH`에 추가 (또는 `.env`에 `POTRACE_PATH=C:\tools\potrace\potrace.exe` 지정).
3. PowerShell에서 `potrace --version`으로 인식 확인.

---

## 6. Windows 환경 호환성 검증 방안
1. **한글 경로 및 경로 구분자(`\` vs `/`):**
   - 모든 경로는 `pathlib.Path` 사용.
   - OpenCV의 Windows 한글 경로 미지원 버그 회피를 위해 `cv2.imread`/`cv2.imwrite` 직접 호출을 금지하고, Pillow(`Image.open` + `exif_transpose`) 및 `cv2.imencode` + `Path.write_bytes` 유틸리티로 통일.
2. **UTF-8 인코딩 강제:**
   - 모든 JSON/SVG/텍스트 파일 I/O에 `encoding="utf-8"` 명시 (Windows 기본 `cp949` 로케일 오류 방지).
3. **한글 폰트 자동 탐색:**
   - PDF 템플릿 생성 시 `C:\Windows\Fonts\malgun.ttf` 우선 탐색, Linux/macOS 환경에서는 시스템 한글 폰트 또는 유니코드 라벨 폴백으로 OS 무관 동작 보장.
4. **파일 잠금(`PermissionError`) 방지:**
   - 모든 파일/이미지/폰트 핸들은 `with` 컨텍스트 매니저로 즉시 닫고, 작업별 `workspace/<job_id>/`로 격리.

---

## 7. 오류 처리 설계 (`core/exceptions.py`)

| 예외 클래스 | HTTP 코드 | 발생 조건 | 사용자 안내 메시지 예시 |
|---|---|---|---|
| `InvalidImageError` | 400 | 손상된 파일, 미지원 이미지 포맷 | "유효한 이미지 파일(JPG, PNG)을 업로드해 주세요." |
| `LowResolutionError` | 400 | 단변 `< 1000px` 또는 마커 영역 폭 `< 800px` | "이미지 해상도가 너무 낮습니다. 더 가까이서 선명하게 촬영해 주세요." |
| `MarkerDetectionError` | 422 | ArUco 마커 4개 중 1개 이상 미인식 | "양식 모서리의 마커를 인식할 수 없습니다(누락: 우하단). 4개 모서리가 모두 보이도록 촬영해 주세요." |
| `EmptySheetError` | 422 | 모든 격자 칸이 비어 있거나 잉크가 감지되지 않음 | "인식된 손글씨가 없습니다. 진한 펜으로 칸 안에 글씨를 작성해 주세요." |
| `FontBuildError` | 500 | 벡터화 또는 TTF 패키징 중 내부 오류 | "폰트 파일 생성 중 오류가 발생했습니다. 다시 시도해 주세요." |

---

## 8. 자가 검증 및 테스트 전략 (`tests/`)
실제 카메라 촬영 없이도 전체 파이프라인의 정확성과 품질을 `pytest`로 자동 증명합니다.

1. **가상 테스트 양식 이미지 생성기 (`tests/synthetic_sheet.py`):**
   - `template_gen.py`의 메타데이터를 바탕으로 ArUco 마커 4개와 격자가 그려진 A4 이미지를 생성.
   - 각 필기 칸에 가상 손글씨(속이 빈 고리 형태 `ㅇ`/`ㅁ` 도형 포함)를 렌더링하고, 일부 칸은 의도적으로 비워 빈 칸 스킵 로직도 검증.
   - 실제 스마트폰 촬영 환경을 모사하기 위해 **원근 왜곡(Perspective Warp) + 미세 회전 + 조명 그라데이션(그림자) + 가우시안 노이즈**를 적용한 테스트 사진 생성.
2. **자동화 테스트 스위트 (`pytest`):**
   - `test_template_gen.py`: PDF 파일 유효성(`%PDF-`), 15mm 여백 및 `template_meta.json` 스키마·마커 좌표 검증.
   - `test_preprocess.py`:
     - 왜곡·그림자 가상 촬영본에서 4개 마커 탐지(CLAHE 폴백 포함) → 보정 → `uniXXXX.png` 고정 스케일 크롭 검증.
     - 빈 칸 스킵 여부 검증.
     - 예외 케이스: 마커 1개 가림(`MarkerDetectionError`), 저해상도(`LowResolutionError`), 빈 양식(`EmptySheetError`).
   - `test_font_builder.py`:
     - PNG → SVG 변환 출력 검증.
     - TTF 생성 후 `fontTools.ttLib.TTFont`로 재로딩하여 `cmap` 매핑, 윤곽선(`numberOfContours > 0`), `hmtx` 메트릭 검증.
     - **내부 구멍(Counter) 렌더링 검증:** 속이 빈 도형(`ㅁ`/`ㅇ` 형태)을 TTF로 변환한 뒤 `PIL.ImageFont.truetype()`으로 실제 렌더링하여 외곽선은 검정, **중앙 내부 구멍 픽셀은 흰색으로 정상 유지됨**을 증명.
   - `test_pipeline_e2e.py`:
     - FastAPI `TestClient`로 `/api/template/pdf` → `/api/generate` → `/api/jobs/{job_id}` → `/api/fonts/...` 전체 API 흐름 검증.

---

## 9. 단계별 실행 계획
- **Step 0 (현재):** 수정된 `PLAN.md` 최종 검토 및 승인 대기.
- **Step 1 (Phase 1 구현):**
  1. `.gitignore`, `requirements.txt`, `workspace/.gitkeep`, `core/exceptions.py` 작성.
  2. `core/template_gen.py` 구현.
  3. `core/preprocess.py` 구현.
  4. `core/generator.py` (`BaseFontGenerator` + `PassthroughGenerator`) 구현.
  5. `core/font_builder.py` (`vtracer` + `fontTools`, 구멍/Winding Order 정규화 포함) 구현.
  6. `app.py` 및 `static/` (모바일 대응 웹 UI + `@font-face` 미리보기) 구현.
  7. `tests/` 가상 촬영본 생성기 및 전체 `pytest` 검증 실행.
  8. `README.md` 작성 (Windows 실행 가이드).
- **Step 2 (Phase 2 — Phase 1 완료 및 별도 승인 후 진행):**
  - Few-shot AI 모델(`LocalMXFontGenerator` / `RemoteAPIGenerator`) 연동 및 KS X 1001 2,350자 확장.
