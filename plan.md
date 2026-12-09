# 구현 계획서 (plan.md)

- **작성일**: 2026-12-09
- **기준 문서**: [prd.md](prd.md), [AGENTS.md](AGENTS.md)
- **운영 방식**: 각 단계는 약 **30분 크기**로 설계하며, **한 단계 구현 → 확인 방법 실행 → 사용자 승인 → `status.md` 갱신** 순서로 진행한다.
- **실행 환경 원칙**: 모든 명령은 Windows PowerShell 기준이며, 반드시 이 폴더의 `.venv`(`.\.venv\Scripts\...`)만 사용한다.

> **C++ 개발자를 위한 Python 환경 간단 안내**
> - `.venv`: 프로젝트 전용 독립 라이브러리 폴더(C++의 로컬 `vcpkg` 트리나 프로젝트별 SDK 디렉터리와 같은 역할).
> - `requirements.txt`: 설치할 패키지 목록(`CMakeLists.txt`의 의존성 선언과 유사).
> - `pytest`: 자동화 테스트 프레임워크(GoogleTest / Catch2와 같은 역할).

---

## 전체 단계 요약 (총 9단계 · 약 4시간 30분)

| 단계 | 예상 시간 | 단계명 | 핵심 산출물 |
| --- | :---: | --- | --- |
| 1단계 | 30분 | 개발 환경(`.venv`) 및 프로젝트 골격 구성 | `.venv`, `requirements*.txt`, `.gitignore`, 패키지 골격 |
| 2단계 | 30분 | 메모리 기반 이미지 로더 및 `answers.csv` 정답 확정 | `specs.py`, `io_utils.py`, 정답이 채워진 `answers.csv` |
| 3단계 | 30분 | `refer` 이미지 기반 동전 레퍼런스/특징 추출 | `reference.py` (10신/구·50·100·500원 레퍼런스) |
| 4단계 | 30분 | 비겹침 동전 검출·분류 베이스라인 (`test1·test5`) 및 단일 이미지 CLI 로드 | `detector.py` / `classifier.py` 1차, `pipeline.py` 1차, `predict.py` |
| 5단계 | 30분 | 겹침·적층·밀집 접촉 후보 분리 고도화 (`test2·test3·test4`) | `detector.py` 2차 (Watershed + 원호/타원 추정) |
| 6단계 | 30분 | 부분 가시(Partial Occlusion) 분류 및 배치 정확도 평가 | `classifier.py` 2차, `evaluator.py`, 정확도 리포트 |
| 7단계 | 30분 | Streamlit 웹 앱 UI 구현 및 프라이버시 안전 연결 | `app.py` (RAM 전용 처리, 오버레이, CSV 다운로드) |
| 8단계 | 30분 | GitHub & Streamlit Community Cloud 게시 준비 (선택 B) | `.python-version`, `.streamlit/config.toml`, `packages.txt`, `README.md` |
| 9단계 | 30분 | `pytest` 자동화 테스트 작성 및 최종 검증 *(마지막 단계)* | `tests/` 전체 테스트 스위트 (단위·회귀·프라이버시) |

---

## 1단계: 개발 환경(`.venv`) 및 프로젝트 골격 구성 (30분)

### 목표
프로젝트 전용 `.venv`를 생성하고, 로컬과 Streamlit Community Cloud 양쪽에서 호환되는 패키지 구성과 디렉터리 골격을 만든다.

### 작업 내용
1. 확정된 Python 버전(**Python 3.13**, D-2)으로 루트 폴더에 `.venv` 생성.
2. `requirements.txt`(런타임: `streamlit`, `opencv-python-headless`, `numpy`, `Pillow`, AVIF 지원 패키지 등) 및 `requirements-dev.txt`(`-r requirements.txt`, `pytest`) 작성.
3. `.\.venv\Scripts\pip.exe`로 의존성 설치.
4. `src/coin_counter/__init__.py`, `tests/` 폴더 및 `.gitignore` 초안 생성.

### 확인 방법
```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import sys, cv2, numpy, PIL, streamlit, pytest; print(sys.executable); print('cv2:', cv2.__version__, 'PIL:', PIL.__version__)"
```
- **통과 기준**: 출력된 `sys.executable`이 반드시 `...\261209\.venv\Scripts\python.exe`이고, 모든 라이브러리가 오류 없이 import된다.

---

## 2단계: 메모리 기반 이미지 로더 및 `answers.csv` 정답 확정 (30분)

### 목표
확장자와 실제 포맷이 다른 파일(`WebP`/`JPEG`가 `.png`로 저장됨, `refer`는 `AVIF`)을 디스크 저장 없이 메모리에서 안전하게 읽는 로더와 `answers.csv` 스키마 모듈을 구현하고, 테스트 이미지 정답을 확정해 기록한다.

### 작업 내용
1. `src/coin_counter/specs.py`: 한국은행 공식 규격(지름·비율·액면가·구형/신형 10원 정보)과 합계 금액 계산 순수 함수 작성.
2. `src/coin_counter/io_utils.py`:
   - `decode_image_bytes(data: bytes) -> np.ndarray`: `io.BytesIO`로 RAM에서 포맷 자동 판별·디코딩 (`PNG`, `JPEG`, `WebP`, `AVIF` 지원, 디스크 I/O 없음).
   - `answers.csv` 읽기/쓰기 및 검증 함수 (`file name,n_10,n_50,n_100,n_500,count,total_won,note` 헤더 준수, `count`와 `total_won` 산술 정합성 체크).
3. 사용자와 함께 `test1.png`~`test6.png`의 육안 정답을 확정해 `answers.csv`에 기입.

### 확인 방법
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.coin_counter.io_utils import load_image_from_path, load_answers_csv; print([(p.name, load_image_from_path(p).shape) for p in Path('sample image/refer').iterdir()]); print([(p.name, load_image_from_path(p).shape) for p in Path('sample image/test').iterdir()]); print(load_answers_csv(Path('sample image/answers.csv')))"
```
- **통과 기준**: `refer` 5장(`front.avif`, `back.avif`, `500won_back.png`, `new_refer.png`, `new_refer_blight.png`)과 `test` 6장(`test1~test6`, 내부 `webp`/`jpeg`/`avif`)이 모두 3채널 RGB/BGR 배열로 정상 로드되며, `answers.csv` 모든 행의 `count`·`total_won` 산술 검증이 통과한다.

---

## 3단계: `refer` 이미지 기반 동전 레퍼런스/특징 추출 (30분)

### 목표
`refer` 폴더의 5개 참조 이미지(`front.avif`, `back.avif`, `500won_back.png`, `new_refer.png`, `new_refer_blight.png`)에서 대상 권종(10원 신·구형, 50원, 100원, 500원)의 앞·뒷면 개별 동전 패치와 멀티 조명 특징(색상 분포, 국소 특징점)을 메모리 내에서 추출하는 모듈을 구현한다.

### 작업 내용
1. `src/coin_counter/reference.py` 구현:
   - `front.avif`·`back.avif`(각 10개 격자), `new_refer.png`(구형 10원 포함 2×6 격자, 자연 톤), `new_refer_blight.png`(신형 10원 포함 2×6 격자, 밝은 톤)에서 각 동전 영역을 분리하고 권종·앞뒷면·조명 톤 메타데이터 매핑.
   - 1원·5원은 합계 대상 외이므로 자동 제외.
   - 단일 동전 이미지 `refer/500won_back.png`를 500원 뒷면 고해상도 레퍼런스로 등록(D-4 A안 확정 반영).
   - 각 레퍼런스 동전별 HSV/Lab 대표 색상 분포 및 SIFT/AKAZE 국소 특징점(Keypoints/Descriptors) 추출 및 메모리 캐싱.

### 확인 방법
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.coin_counter.reference import build_reference_bank; bank = build_reference_bank(Path('sample image/refer')); print('total refs:', len(bank)); print([(r.label, r.side, r.variant, r.source, len(r.keypoints)) for r in bank])"
```
- **통과 기준**: 1원·5원이 제외되고 10(신/구)·50·100·500원의 앞·뒷면 멀티 조명 레퍼런스가 모두 등록되며, 각 레퍼런스에서 충분한 국소 특징점(예: 30개 이상)이 추출된다.

---

## 4단계: 비겹침 동전 검출·분류 베이스라인 (`test1·test5`) 및 단일 이미지 CLI 로드 (30분)

### 목표
비겹침 이미지(`test1.png`, `test5.png`)를 기준으로 종단간 파이프라인(전처리 → 검출 → 분류 → 합계 계산)을 우선 완성하고, **사용자가 원하는 임의의 이미지를 직접 로드해 결과와 `answers.csv` 포맷 행(및 등록 시 정답 비교)을 출력하는 CLI(`predict.py`)**를 함께 제공한다.

### 작업 내용
1. `src/coin_counter/detector.py` (1차):
   - 하단 배너(단색/텍스트 띠) 자동 제외 전처리.
   - 전경 분리 및 기본 원/윤곽 검출(비겹침 및 경미한 접촉 동전의 중심·반지름·마스크 추출).
2. `src/coin_counter/classifier.py` (1차):
   - 색상(적갈색·황동색·은백색) 1차 분기 + 상대 지름 비율(`specs.py`) + `reference.py` 국소 특징점 매칭으로 권종 판정.
3. `src/coin_counter/pipeline.py` (1차):
   - 바이트 입력(`bytes`) → `AnalysisResult`(검출 목록, 권종별 개수, 총 개수, 총 금액, 메모리 오버레이 이미지, `AnswerRow` 변환) 반환.
4. `src/coin_counter/predict.py`:
   - `.\.venv\Scripts\python.exe -m src.coin_counter.predict <이미지경로>` 실행 시 이미지를 RAM으로 로드해 권종별 개수·합계 금액·`answers.csv` 포맷 1줄을 출력하고, `--answers` 파일에 해당 파일명이 있으면 정답 대비 오차도 함께 출력(이미지 미저장).

### 확인 방법
```powershell
.\.venv\Scripts\python.exe -m src.coin_counter.predict "sample image/test/test1.png" --answers "sample image/answers.csv"
.\.venv\Scripts\python.exe -m src.coin_counter.predict "sample image/test/test5.png" --answers "sample image/answers.csv"
```
- **통과 기준**: `test1.png`와 `test5.png`의 예측 권종별 개수·총 개수·총 합계 금액이 `answers.csv` 정답과 **100% 일치**하고, `answers.csv`에 없는 임의 이미지를 넣어도 오류 없이 예측 결과와 `answers.csv` 포맷 행이 출력된다.

---

## 5단계: 겹침·적층·밀집 접촉 후보 분리 고도화 (`test2·test3·test4`) (30분)

### 목표
동전이 쌓이거나 서로 겹쳐 있는 `test2.png`(비스듬한 각도·적층), `test3.png`(정면·심한 겹침), 그리고 81개 동전이 빽빽하게 맞닿아 있는 `test4.png`(9×9 접촉 격자)에서 개별 동전의 가시 영역과 추정 원/타원을 분리한다.

### 작업 내용
1. `src/coin_counter/detector.py` (2차):
   - 전경 마스크에서 워터마크·배경 노이즈 제거.
   - 겹침·접촉 군집(Connected Component) 내부를 **거리 변환(Distance Transform) + 국소 극댓값 + Watershed** 및 **부분 원호(Arc) / 타원 피팅**으로 개별 동전 후보 분리.
   - 비스듬한 촬영 각도(타원 종횡비) 보정 및 중복 검출(NMS) 제거.
   - 각 후보에 `visible_mask`(실제 보이는 픽셀 마스크), `estimated_radius`(원호 추정 반지름), `occlusion_ratio`(가림 추정치) 기록.

### 확인 방법
```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; from src.coin_counter.pipeline import analyze_image_bytes; [print(name, len(analyze_image_bytes(Path('sample image/test/' + name).read_bytes()).detections)) for name in ['test1.png', 'test2.png', 'test3.png', 'test4.png', 'test5.png']]"
```
- **통과 기준**:
  - `test1.png`, `test5.png` 정확도가 회귀(하락)하지 않는다.
  - `test4.png`의 접촉된 81개 동전이 개별 후보로 분리되며, `test2.png`·`test3.png`에서도 단일 덩어리로 뭉개지지 않고 주요 동전 위치가 타당하게 잡힌다.

---

## 6단계: 부분 가시(Partial Occlusion) 분류 및 배치 정확도 평가 (30분)

### 목표
일부만 보이는 동전에서도 가시 영역의 색상·추정 지름·부분 특징점을 조합해 분류 정확도를 높이고, 전체 테스트 이미지 대상 정량 평가 도구를 완성한다.

### 작업 내용
1. `src/coin_counter/classifier.py` (2차):
   - `visible_mask` 내부 픽셀만 사용한 HSV/Lab 색상 분석 (신형 10원 적갈색, 구형 10원 황동색, 은백색 50/100/500원 판별 — 그림자/반사 극단값 제외).
   - 겹침·원근 왜곡을 감안한 상대 지름 확률 점수(가우시안 우도) + 가시 영역 내 국소 특징점/부분 패치 매칭 점수 결합.
   - 각 후보의 최종 신뢰도(`confidence: 0.0~1.0`)와 판별 근거(색상/지름/특징점 점수) 기록.
2. `src/coin_counter/evaluator.py`:
   - `test` 폴더 전체를 `answers.csv`와 비교해 파일별 예측/정답, 권종별 오차, 총액 오차(원), 처리 시간(초)을 콘솔 표로 출력.

### 확인 방법
```powershell
.\.venv\Scripts\python.exe -m src.coin_counter.evaluator --test-dir "sample image/test" --answers "sample image/answers.csv"
```
- **통과 기준**:
  - `test1.png`, `test5.png` 100% 일치 유지.
  - `test6.png`(3개 겹침)에서 10·100·500원 3개를 모두 정확히 분리·분류한다.
  - `test4.png`의 단일 권종(50원)이 상대 크기 편향 없이 50원으로 판별된다.
  - `test3.png`에서 구형·신형 10원이 모두 `10원`으로 집계된다.
  - 전체 테스트 이미지(`test1~test6`)의 오차 원인과 개선 한계가 수치로 정리되어 사용자에게 보고된다.

---

## 7단계: Streamlit 웹 앱 UI 구현 및 프라이버시 안전 연결 (30분)

### 목표
사용자가 브라우저에서 동전 사진을 올리면 즉시 합계 금액, 권종별 표, 오버레이 이미지를 보여 주는 Streamlit 앱을 완성한다.

### 작업 내용
1. `app.py` 구현:
   - 상단에 **"업로드된 사진은 저장되거나 외부로 전송되지 않으며, 브라우저 세션 메모리에서만 처리됩니다"** 안내 배너 표시.
   - `st.file_uploader`로 이미지 업로드 (`png`, `jpg`, `jpeg`, `webp`, `avif`) → `uploaded.getvalue()` 바이트를 `analyze_image_bytes`에 직접 전달.
   - 결과 표시: 총 합계 금액·총 개수 메트릭 카드, 권종별 개수·소계 표, 검출 번호·권종·신뢰도가 표시된 오버레이 이미지(메모리 `np.ndarray`를 `st.image`로 직접 출력).
   - 신뢰도 낮은 후보에 대한 "확인 필요" 경고, **`answers.csv` 포맷 결과 행 화면 표시**, 메모리 CSV 다운로드(`st.download_button`), 그리고 업로드 파일명이 로컬 `answers.csv`에 존재할 경우 정답 대비 오차 비교 표시(선택 토글)를 제공한다.
   - 사이드바에 동전 규격 참고표(한국은행 출처 포함) 및 디버그 보기 토글(원호/신뢰도 표시) 제공.

### 확인 방법
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
- 브라우저에서 `test1.png`~`test5.png`를 차례로 업로드하여 결과 화면, 합계 금액, CSV 다운로드 동작을 확인한다.
- 업로드 전후 프로젝트 폴더 및 `%TEMP%`에 업로드 이미지 복사본이 생성되지 않았음을 확인한다.

---

## 8단계: GitHub & Streamlit Community Cloud 게시 준비 (선택 B) (30분)

### 목표
GitHub 공개/비공개 저장소에 깔끔하게 올리고 Streamlit Community Cloud에서 원클릭 배포할 수 있는 모든 설정과 문서를 마무리한다.

### 작업 내용
1. 배포 설정 파일 정비:
   - `requirements.txt`: `opencv-python-headless` 등 Linux 클라우드 호환 버전 핀닝 확인.
   - `packages.txt`: Linux 컨테이너에서 AVIF/OpenCV 등에 필요한 시스템 패키지 유무 확인 후 작성(불필요 시 빈 파일 대신 생략 또는 주석 정리).
   - `.python-version`: `3.13` 명시 (D-2 확정).
   - `.streamlit/config.toml`: 기본 설정(예: 최대 업로드 크기, 테마).
2. `.gitignore` 최종 점검:
   - `.venv/`, `__pycache__/`, `.pytest_cache/`, `.vscode/` 제외.
   - 기존 비관련 수업 연습 파일(`1-1_02_Python_영상기초.ipynb`, `inspection_pipeline_plan.*`, `test.py`, `test.ipynb`) 제외.
   - **GitHub 비공개(Private) 저장소(D-5 확정)** 기준으로 `sample image/` 포함 여부 및 Streamlit Cloud 독립 실행용 정적 참조 자산(`sample image/refer/`) 경로 확인.
   - 모든 코드에서 절대 경로 미사용(상대 경로 `Path(__file__).resolve()` 기준) 검증.
3. `README.md` 작성: 프로젝트 소개, 한국은행 동전 규격 출처, 로컬(`.venv`) 실행법, Streamlit Community Cloud 배포 방법, 프라이버시(미저장·외부 미전송) 원칙 안내.

### 확인 방법
```powershell
git status
.\.venv\Scripts\python.exe -c "from pathlib import Path; targets = [Path('app.py')] + list(Path('src').rglob('*.py')) + list(Path('tests').rglob('*.py')); bad = [str(p) for p in targets if p.exists() and (('C:' + chr(92)) in p.read_text(encoding='utf-8') or 'C:/' in p.read_text(encoding='utf-8'))]; print('hardcoded paths:', bad)"
```
- **통과 기준**: `git status`에 `.venv`·캐시·제외 대상 파일이 노출되지 않고, `app.py`·`src/`·`tests/`에 하드코딩된 Windows 절대 경로가 0건이며, `requirements.txt` 단독 환경에서도 `streamlit run app.py`가 경고 없이 기동된다.

---

## 9단계: `pytest` 자동화 테스트 작성 및 최종 검증 (30분 · 마지막 단계)

### 목표
핵심 로직, 정확도 회귀, 그리고 프라이버시(디스크 미저장·외부 미전송) 규칙을 자동으로 보장하는 `pytest` 테스트 스위트를 완성하고 전체 통과시킨다.

### 작업 내용
1. `tests/test_specs_and_io.py`:
   - 한국은행 규격 상수, 합계 금액 계산, `answers.csv` 파싱/직렬화 및 산술 불일치 예외 테스트.
   - `PNG`/`JPEG`/`WebP`/`AVIF` 바이트 메모리 디코딩 테스트.
2. `tests/test_pipeline_accuracy.py`:
   - `test1.png`, `test5.png` 100% 정확도 검증.
   - `test2.png`, `test3.png`, `test4.png` 회귀 테스트(확정 목표: 정확도 90% 이상 / 오차 10% 이하, 단일 권종 50원 판별 및 구·신 10원 `n_10` 합산 검증).
   - 로컬 스톡 테스트 이미지가 없는 클린 클론 환경(예: GitHub에서 제외된 경우)에서는 명확한 사유와 함께 `skipif` 처리하고, 합성/최소 단위 테스트는 항상 실행.
   - 단일 이미지 로드·예측(`predict.py`)에서 `answers.csv` 포맷 행 출력 및 정답 존재/미존재 케이스 분기 검증.
   - 빈 이미지/동전 없는 이미지 입력 시 오류 없이 `0원` 반환 검증.
3. `tests/test_privacy_and_deploy.py`:
   - **디스크 미저장 검증**: `analyze_image_bytes` 실행 전후 작업 디렉터리 및 임시 디렉터리에 새 파일이 생성되지 않고, `cv2.imwrite` / `PIL.Image.Image.save`가 호출되지 않음을 `monkeypatch`로 검증.
   - **외부 전송 금지 검증**: `socket.create_connection` / HTTP 클라이언트가 호출되지 않음을 `monkeypatch`로 검증.
   - **배포 설정 검증**: `requirements.txt`에 `opencv-python-headless` 포함(GUI용 `opencv-python` 미포함), `app.py` 존재, `.python-version` 존재 확인.

### 확인 방법
```powershell
.\.venv\Scripts\pytest.exe -v
```
- **통과 기준**: 모든 테스트 케이스 `PASSED` (실패 0건, 스킵 사유 없는 누락 0건).

---

## 변경 관리 규칙
- 요구사항이나 데이터셋 구조가 변경되면 구현보다 먼저 [prd.md](prd.md)와 이 문서(`plan.md`)를 수정하고, 변경 사유를 [status.md](status.md)에 남긴다.
