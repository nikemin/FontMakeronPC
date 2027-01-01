# MyFontMaker 간단 사용 가이드 (`GUIDE.md`)

## 1. 최초 1회 설치 (Windows PowerShell)
```powershell
cd MyFontMaker
git pull origin main
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/install_gpu.py
```

## 2. 서버 실행 (매번 이 1줄만)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 0.0.0.0 --port 47291 --reload
```
브라우저에서 **`http://localhost:47291`**을 엽니다. *(보안을 위해 8000/8080 대신 비표준 포트 `47291` 사용)*

## 3. 폰트 만들기 (3단계)
1. **손글씨 사진 올리기:** 흰 종이나 노트에 검은 펜으로 20~50자 쓰고 촬영해 업로드합니다. *(내가 쓴 문장을 함께 입력하면 오인식이 자동 교정됩니다.)*
2. **글자 검수 및 생성:**
   - 잘못 인식된 글자만 클릭해 수정합니다.
   - **`완성형 한글 2,350자`** 또는 **`풀세트 11,317자`**를 선택합니다.
   - 원본/AI 간 차이를 아예 없애고 싶다면 **`전체 글자 100% AI 통일 생성`**을 체크합니다.
   - **`내 폰트 만들기 (.ttf)`** 클릭! *(최초 1회만 MX-Font++ 모델 ~120MB 자동 다운로드)*
3. **미리보기 및 설치:** `12pt`~`48pt`로 문장을 쳐보고 **`TTF 폰트 다운로드`**를 눌러 설치합니다.
