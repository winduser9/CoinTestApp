# 프로젝트 진행 기록 (status.md)

- **마지막 갱신일**: 2026-12-09
- **현재 상태**: 8단계 완료 (GitHub `winduser9/CoinTestApp` 연결·병합·푸시 완료 · 마지막 9단계 `pytest` 진행 승인 대기)
- **현재 활성 단계**: 없음 (9단계 착수 전 사용자 확인 대기)
- **기준 문서**: [prd.md](prd.md) · [plan.md](plan.md) · [AGENTS.md](AGENTS.md) · [CLAUDE.md](CLAUDE.md)

---

## 1. 단계별 진행 현황

| 단계 | 단계명 | 상태 | 완료일 | 비고 / 확인 결과 |
| :---: | --- | :---: | :---: | --- |
| 0단계 | 초기 문서 5종 작성 및 모순 점검 | 완료 | 2026-12-09 | `prd.md`, `plan.md`, `AGENTS.md`, `status.md`, `CLAUDE.md` 작성 및 교차 점검 완료 (코드 미작성) |
| 1단계 | 개발 환경(`.venv`) 및 프로젝트 골격 구성 | 완료 | 2026-12-09 | Python 3.13.16 `.venv` 생성, 패키지 6종(`streamlit 1.68.0`, `cv2 5.1.0`, `numpy 2.5.5`, `PIL 13.0.0`, `pillow-avif-plugin 1.6.0`, `pytest 9.2.0`) import 통과, `.gitignore` 확인 완료 |
| 2단계 | 메모리 기반 이미지 로더 및 `answers.csv` 정답 확정 | 완료 | 2026-12-09 | `specs.py`, `io_utils.py` 구현 완료, `refer` 5장·`test` 6장(`test6.png` 추가 반영) 메모리 디코딩 통과, `answers.csv` 6행 산술 검증 통과 |
| 3단계 | `refer` 이미지 기반 동전 레퍼런스/특징 추출 | 완료 | 2026-12-09 | `reference.py` 완료(5장 통합 31개 멀티 조명 레퍼런스, 최소 SIFT 특징점 224개, 사용자 확인 완료) |
| 4단계 | 비겹침 동전 검출·분류 베이스라인 (`test1·test5`) 및 단일 이미지 CLI 로드 | 완료 | 2026-12-09 | `detector.py`·`classifier.py`·`pipeline.py`·`predict.py` 완료 (`test1` 1,300원·`test5` 970원 100% 일치, 미등록 이미지 동작 확인) |
| 5단계 | 겹침·적층·밀집 접촉 후보 분리 고도화 (`test2·test3·test4·test6`) | 완료 | 2026-12-09 | `detector.py` 2차 완료 (`test1` 5/5, `test4` 81/81, `test5` 16/16, `test6` 3/3, `test2` 18/16, `test3` 29/26; `test1·5` 회귀 0건) |
| 6단계 | 부분 가시(Partial Occlusion) 분류 및 배치 정확도 평가 | 완료 | 2026-12-09 | `classifier.py` 2차(마스크드 극좌표 에지 FFT NCC + 중심 제약 SIFT + 선형 원근 스케일 모델)·`evaluator.py` 완료. 전체 금액 정확도 **93.89%**(파일 평균 **96.33%**), `test1·4·5·6` 100% 일치 |
| 7단계 | Streamlit 웹 앱 UI 구현 및 프라이버시 안전 연결 | 완료 | 2026-12-09 | [app.py](app.py) 구현 및 `http://localhost:8501` 크롬 실행 확인 완료 (`width="stretch"` 정리 포함) |
| 8단계 | GitHub & Streamlit Community Cloud 게시 준비 (선택 B) | 완료 | 2026-12-09 | `.python-version`, `.streamlit/config.toml`, `README.md`, `requirements.txt` 완료, 하드코딩 경로 0건, `winduser9/CoinTestApp` `main` 병합·푸시 완료 |
| 9단계 | `pytest` 자동화 테스트 작성 및 최종 검증 | 대기 | - | 단위·회귀·프라이버시·배포 설정 테스트 |

---

## 2. 사용자 의사결정 대기 항목 (1단계 착수 전 확인 필요)

| 번호 | 결정 항목 | 현재 확인된 사실 | 선택지 / 권장안 | 결정 결과 |
| :---: | --- | --- | --- | :---: |
| D-1 | 데이터 폴더 및 `answers.csv` 경로 통일 | 실제 폴더는 `sample image/answers.csv`, 요청 메모는 `sample_images/coins/answers.csv` | A안: `sample image/` 유지 / B안: `sample_images/coins/`로 경로 재구성 | **확정 (A안: `sample image/` 유지)** |
| D-2 | `.venv` Python 버전 선택 | 로컬에 Python 3.12, 3.13, 3.14 설치됨 | Python 3.12 / Python 3.13 | **확정 (Python 3.13)** |
| D-3 | 중복 테스트 파일(`test4.png`) 처리 | `test4.png`가 50원 9×9(81개, AVIF) 이미지로 교체되고 `test5.png`(10원 7+100원 9, WebP) 추가됨. 5개 파일 모두 고유 해시 확인 | A안: 교체 완료 / B안: 유지 | **확정 (A안: `test4` 교체·`test5` 추가 완료)** |
| D-4 | `refer/back.avif`에 누락된 500원 뒷면 처리 | `refer/500won_back.png` 추가 확인 (2011년 500원 뒷면 단일 이미지, 실제 포맷 JPEG, 워터마크 없음) | A안: 500원 뒷면 레퍼런스 이미지 1장 추가 / B안: 크기·숫자 특징으로 보완 | **확정 (A안: `500won_back.png` 추가 완료)** |
| D-5 | GitHub 공개 시 저작권 스톡 이미지 및 기존 연습 파일 처리 | `test1,2,3,5.png`에 워터마크 존재(`test4`·`refer` 5장은 없음); 루트에 수업 노트북(`*.ipynb`, `inspection_pipeline_plan.*`) 존재 | A안: 스톡 제외 후 공개 / B안: 비공개(Private) 저장소 사용 | **확정 (B안: 비공개 프로젝트로 생성, 연습 파일·캐시는 `.gitignore` 제외)** |
| D-6 | 구형 10원(22.86mm 황동) 및 `refer` 통합 기준 | `test3.png`에 구형·신형 10원 혼재, `refer` 5장 구비 | A안: 구·신 10원 모두 `n_10` 합산 및 `refer` 5장 통합 사용 / B안: 신형만 집계 | **확정 (A안: 구·신 10원 및 `refer` 통합 합산)** |
| D-7 | 목표 정확도 기준 | `test1~5` (비겹침·밀집 접촉·겹침·적층 포함) | 정확도 90% 이상 (오차 10% 이하) 목표 | **확정 (정확도 90% 이상 / 오차 10% 이하)** |

---

## 3. 작업 로그

### 2026-12-09 (8단계)
- **수행 작업**:
  - 배포 설정 파일([.python-version](.python-version), [.streamlit/config.toml](.streamlit/config.toml), [README.md](README.md), [requirements.txt](requirements.txt)) 정비 및 하드코딩 절대 경로 0건 검증.
  - `origin` → `https://github.com/winduser9/CoinTestApp.git` 연결, 초기 커밋(`a71f253`, 35개 파일) 생성, `origin/main` 병합 및 `main` 브랜치 푸시.
- **확인 결과**:
  - `hardcoded paths: []`, `.venv/`·캐시·기존 연습 파일 `.gitignore` 정상 제외.
  - `winduser9` 재인증 후 `origin/main`과 무충돌 병합 및 푸시 완료.
- **다음 예정 작업**:
  - 사용자 승인 후 마지막 **9단계(`pytest` 자동화 테스트 작성 및 실행)** 진행.

### 2026-12-09 (7단계)
- **수행 작업**:
  - [app.py](app.py): 프라이버시 안내 배너, RAM 전용 `st.file_uploader`, 로컬 샘플 빠른 테스트 사이드바, 한국은행 동전 규격표, 검출 오버레이·권종별 집계·`answers.csv` 정답 비교, `answers.csv` 포맷 결과 표시 및 메모리 CSV 다운로드(`st.download_button`), 개별 동전 상세 표 구현.
  - `@st.cache_resource`로 31개 통합 레퍼런스 뱅크 메모리 캐싱 및 Streamlit 1.68 `width="stretch"` 규격 적용.
- **확인 결과**:
  - `.\.venv\Scripts\streamlit.exe run app.py --server.port 8501` 실행 및 크롬(`http://localhost:8501`) 접속 확인 완료.
- **다음 예정 작업**:
  - 8단계: 배포 설정 파일(`.python-version`, `.streamlit/config.toml`, `README.md`) 작성 및 `https://github.com/winduser9/CoinTestApp` 연결·커밋·푸시.

### 2026-12-09 (6단계)
- **수행 작업**:
  - [classifier.py](src/coin_counter/classifier.py) (2차): 순수 가시 영역 Lab 색상(적갈색 구리 `da/db>=0.52` vs 황동 `da/db<0.52` 분리), 마스크드 극좌표 에지 FFT 교차상관(코어 `0.08R~0.80R`), 중심 제약 SIFT RANSAC, 선형 원근 스케일 모델 `px_per_mm(y)` 및 단일 크기 군집 적응 구현.
  - [detector.py](src/coin_counter/detector.py) 소폭 보강: 구슬 링(내부) vs 실제 외곽 테두리(외부) 동심원 우선 선택 및 Pass 2 저가시 유령 필터 강화.
  - [evaluator.py](src/coin_counter/evaluator.py): 전체 테스트셋 배치 정확도 평가 CLI 구현.
- **확인 결과**:
  - `.\.venv\Scripts\python.exe -m src.coin_counter.evaluator --test-dir "sample image/test" --answers "sample image/answers.csv"` 실행:
    - `test1.png`: 100.0% (`1,300원`, 0.15s)
    - `test2.png`: 88.5% (`3,850원` vs `4,350원`, 개수 16/16 일치, 1.64s)
    - `test3.png`: 89.4% (`3,810원` vs `4,260원`, 구·신 10원 6/6 일치, 2.94s)
    - `test4.png`: 100.0% (`4,050원`, 50원 81/81 일치, 2.35s)
    - `test5.png`: 100.0% (`970원`, 16/16 일치, 0.30s)
    - `test6.png`: 100.0% (`610원`, 3개 겹침 3/3 일치, 0.15s)
    - **전체 합계 기준 금액 정확도: 93.89% (누적 오차율 6.11%) | 파일 평균 정확도: 96.33% | 총 7.54초** (D-7 목표 90% 이상 달성).
- **다음 예정 작업**:
  - 7단계: Streamlit 웹 앱([app.py](app.py)) 구현 및 크롬 실행.

### 2026-12-09 (5단계)
- **수행 작업**:
  - [detector.py](src/coin_counter/detector.py) (2차): 하단 배너 제거 보강, 배경 Lab 색차 기반 내부 구멍 보존(`test4` 81개 틈 유지), 2단계 하이브리드 원호/접촉 검출(앵커 `HOUGH_GRADIENT_ALT` + 면적 가중 반지름 대역 + 숫자 `0` 내부 원 억제 + 부분 원호/타원 보정), Z-순서(앞/뒤 가림) 가시 마스크 차감 구현.
- **확인 결과**:
  - PowerShell 직접 실행 검증: `test1` 5/5(`1,300원`), `test2` 18/16(`occ=12`), `test3` 29/26(`occ=19`), `test4` 81/81, `test5` 16/16(`970원`), `test6` 3/3(`occ=2`). 사용자 7단계까지 연속 진행 승인.
- **다음 예정 작업**:
  - 6단계(`classifier.py` 2차, `evaluator.py`) → 7단계(`app.py` 구현 및 크롬 실행).

### 2026-12-09 (4단계)
- **수행 작업**:
  - [detector.py](src/coin_counter/detector.py) (1차): 하단 스톡 배너 자동 제외, Lab 색차 전경 분리(내부 배경 구멍 보존), 거리 변환 + 반지름 정규화 보로노이 분할 구현.
  - [classifier.py](src/coin_counter/classifier.py) (1차): Lab 색상 계열 + 31개 멀티 조명 레퍼런스 CLAHE-SIFT(유사변환 RANSAC) + 고신뢰 앵커 기반 물리 스케일(`px/mm`) 및 한국은행 규격 지름 비율 결합.
  - [pipeline.py](src/coin_counter/pipeline.py) & [predict.py](src/coin_counter/predict.py): RAM 전용 종단간 분석·오버레이 렌더링 및 임의 이미지 CLI 로드·`answers.csv` 포맷·정답 비교 출력 구현.
- **확인 결과**:
  - `test1.png`: 100원 3 + 500원 2 = 5개, 1,300원 (오차 0.0%, 완전일치 YES, 1.02초).
  - `test5.png`: 10원 7 + 100원 9 = 16개, 970원 (오차 0.0%, 완전일치 YES, 1.32초).
  - `500won_back.png`(미등록): 500원 1개, 500원 (신뢰도 99.2%) 및 미등록 안내 정상 출력. 사용자 확인 완료.
- **다음 예정 작업**:
  - 5단계: 겹침·적층(`test2`, `test3`, `test6`) 및 밀집 접촉(`test4` 81개) 후보 분리 고도화(`detector.py` 2차).

### 2026-12-09 (3단계)
- **수행 작업**:
  - [reference.py](src/coin_counter/reference.py): `refer` 5장(`front.avif`, `back.avif`, `500won_back.png`, `new_refer.png`, `new_refer_blight.png`)을 메모리에서 통합 분석해 1원·5원 제외 후 10(신·구)·50·100·500원 앞·뒷면 멀티 조명 레퍼런스 31개 구축.
  - 각 레퍼런스 동전별 256×256 원형 패치, HSV/Lab 색상 통계·히스토그램, CLAHE 보강 SIFT 특징점 추출 및 `@lru_cache` RAM 캐싱 구현.
- **확인 결과**:
  - 총 31개 레퍼런스(`10원 10, 50원 8, 100원 7, 500원 6`, 전 권종 앞·뒷면 확보), 최소 특징점 224개(기준 30 이상 통과), Lab 색상 분리 확인 및 사용자 승인 완료.
- **다음 예정 작업**:
  - 4단계(`detector.py`, `classifier.py`, `pipeline.py`, `predict.py`) 구현 및 `test1.png`·`test5.png` 100% 일치 검증.

### 2026-12-09 (2단계)
- **수행 작업**:
  - [specs.py](src/coin_counter/specs.py): 한국은행 공식 동전 규격(`CoinSpec`, 구·신 10원 포함), 상대 지름 비율 테이블, 권종별 합계 계산 함수 작성.
  - [io_utils.py](src/coin_counter/io_utils.py): 바이트 헤더 기반 RAM 전용 이미지 디코더(`decode_image_bytes`, `detect_image_format`, `load_image_from_path` — PNG/JPEG/WebP/AVIF 지원, EXIF 회전·투명 배경 보정), `answers.csv` 파싱/검증/메모리 직렬화(`AnswerRow`, `load_answers_csv`, `serialize_answers_csv`) 작성.
  - 추가된 `test6.png`(구형 10원 1 + 100원 1 + 500원 1 겹침, JPEG) 확인 및 `prd.md`·`plan.md` 동기화.
  - [answers.csv](sample%20image/answers.csv)에 `test1~test6` 6행 기입(`test1·4·5·6` 확정, `test2·3` 육안 초안 — 사용자 검수 요청).
- **확인 결과**:
  - `refer` 5장(`500won_back.png`, `back.avif`, `front.avif`, `new_refer.png`, `new_refer_blight.png`) 및 `test` 6장(`test1~test6`, 내부 포맷 `WEBP`/`JPEG`/`AVIF`) 전량 3채널 `uint8` 배열로 메모리 디코딩 통과.
  - `answers.csv` 6행 모두 헤더(`file name,n_10,n_50,n_100,n_500,count,total_won,note`) 및 `count`·`total_won` 산술 검증 통과.
- **다음 예정 작업**:
  - 사용자 확인(`test2`·`test3` 정답 수정 사항 반영 포함) 및 승인 후 3단계(`refer` 5장 기반 통합 동전 레퍼런스/특징 추출기 `reference.py`) 진행.

### 2026-12-09 (1단계)
- **수행 작업**:
  - `Python 3.13.16`으로 루트 `.venv` 생성.
  - [requirements.txt](requirements.txt)(`streamlit`, `opencv-python-headless`, `numpy`, `Pillow`, `pillow-avif-plugin`) 및 [requirements-dev.txt](requirements-dev.txt)(`pytest`) 작성 및 `.venv` 내 설치.
  - 프로젝트 패키지 골격(`src/__init__.py`, `src/coin_counter/__init__.py`, `tests/__init__.py`) 및 `.gitignore` 생성.
- **확인 결과**:
  - `.\.venv\Scripts\python.exe` 실행 경로가 `C:\Users\user\Desktop\261209\.venv\Scripts\python.exe`임을 확인.
  - `cv2 5.1.0`, `numpy 2.5.5`, `PIL 13.0.0`, `pillow_avif`, `streamlit 1.68.0`, `pytest 9.2.0` import 모두 통과.
  - `git status -s`에서 `.venv/`, `.vscode/`, 기존 비관련 연습 파일(`*.ipynb`, `inspection_pipeline_plan.md`, `test.py`) 제외 확인.
- **다음 예정 작업**:
  - 사용자 승인 후 2단계(메모리 기반 이미지 로더 `io_utils.py`, 규격 모듈 `specs.py`, `answers.csv` 정답 확정) 진행.

### 2026-12-09 (0단계)
- **수행 작업**:
  - 작업 공간 파일, 샘플 이미지(`refer/front.avif`, `refer/back.avif`, `test/test1~4.png`), `sample image/answers.csv`, Python 설치 현황, Git 상태 점검.
  - 한국은행 공식 현용 주화 규격(500·100·50·신/구 10원) 조회 및 출처 정리.
  - `prd.md`, `plan.md`, `AGENTS.md`, `status.md`, `CLAUDE.md` 작성.
- **확인 결과**:
  - 코드는 일절 작성하지 않음(요청 준수).
  - 5개 문서 간 경로·단계·규칙·배포 요구사항 교차 점검 완료.
- **다음 예정 작업**:
  - 사용자 의사결정(D-1 ~ D-7) 확정 및 `prd.md`/`plan.md` 반영 → 1단계 승인 후 `.venv` 구성 착수.

---

## 4. 이슈 및 문서 변경 이력

| 날짜 | 구분 | 내용 | 조치 상태 |
| :---: | :---: | --- | :---: |
| 2026-12-09 | 사전 발견 | `sample image/test/test1,2,4.png`의 실제 포맷은 WebP, `test3.png`는 JPEG임 | `prd.md`·`plan.md`에 바이트 기반 메모리 로더 요구사항 반영 |
| 2026-12-09 | 사전 발견 | `test2.png`와 `test4.png`가 SHA-256 동일 중복 파일임 | 해결 완료 (`test4.png` 교체 및 `test5.png` 추가 확인) |
| 2026-12-09 | 사전 발견 | `refer/back.avif`에 500원 뒷면이 누락되어 있음(1980년 구형 100원 뒷면 포함) | 해결 완료 (`refer/500won_back.png` 추가 및 `prd.md`·`plan.md` 반영) |
| 2026-12-09 | 사전 발견 | `answers.csv` 실제 경로(`sample image/answers.csv`)와 요청 문구(`sample_images/coins/answers.csv`) 불일치 | 의사결정 D-1에 등록 |
| 2026-12-09 | 사전 발견 | 테스트 이미지에 스톡 워터마크(Shutterstock/Dreamstime/Vecteezy) 포함 | GitHub 공개 전 제외 여부 의사결정 D-5에 등록 |
| 2026-12-09 | 모순 점검 | 5개 문서 교차 점검 후 5건 보정 완료: (1) `prd.md` 트리 `packages.txt` 누락 보완, (2) 클라우드 런타임 정적 참조 자산 vs 스톡 테스트 이미지 분리 명시, (3) `plan.md` 8단계 하드코딩 경로 점검 대상을 `app.py`/`src`/`tests` 전체 및 안전한 이스케이프로 보강, (4) `plan.md` 3·9단계를 의사결정 D-4/D-5/D-6 결과와 무관하게 충돌 없도록 조정, (5) `AGENTS.md` 규칙 4와 클라우드 배포 자산의 경계 명확화 | 완료 |
| 2026-12-09 | 문서 갱신 | 사용자 `sample image/refer/500won_back.png` 추가 확인(단일 동전 500원 뒷면, 실제 바이너리 JPEG, 워터마크 없음) → D-4 A안 확정 및 `prd.md`·`plan.md`·`status.md` 동기화 | 완료 |
| 2026-12-09 | 문서 갱신 | `refer/new_refer.png`·`new_refer_blight.png`(멀티 조명 2×6 격자, JPEG) 추가, `test4.png`(50원 9×9=81개 접촉, AVIF) 교체, `test5.png`(신형 10원 7+100원 9, WebP) 추가 확인 → D-3 확정 및 `prd.md`·`plan.md`·`status.md` 동기화 | 완료 |
| 2026-12-09 | 문서 갱신 | 의사결정 D-1(`sample image/` 유지), D-2(Python 3.13), D-5(GitHub 비공개 저장소), D-6(구·신 10원 및 `refer` 통합 합산), D-7(정확도 90% 이상 / 오차 10% 이하) 확정 및 `prd.md`·`plan.md`·`status.md` 반영 완료. 1단계 착수. | 완료 |
| 2026-12-09 | 문서 갱신 | `sample image/test/test6.png`(구형 10원 1+100원 1+500원 1 겹침, JPEG) 신규 확인 → `prd.md`·`plan.md`·`answers.csv`에 6번째 테스트 이미지로 반영 | 완료 |
| 2026-12-09 | 요구사항 추가 | 사용자 요청 반영: 원하는 임의의 이미지를 직접 로드(웹 업로드 + CLI `predict.py`)해 예측 결과·`answers.csv` 포맷 행을 출력하고, `answers.csv`에 등록된 파일명이면 정답 대비 비교도 함께 표시하도록 `prd.md`·`plan.md` 갱신 (사진 미저장·외부 미전송 규칙 유지) | 완료 |
| 2026-12-09 | 이슈 해결 | `git push` 403(`LSB-01` vs `winduser9`) 및 원격 초기 커밋 차이 해결: `winduser9` 재인증 + 원격 `README.md` 삭제 후 `--allow-unrelated-histories` 무충돌 병합·푸시 완료 | 완료 |
