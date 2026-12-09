# 🪙 한국 동전 인식 · 합계 계산기 (CoinTestApp)

동전 사진에서 대한민국 현용 주화(**10원·50원·100원·500원**, 구형·신형 10원 포함)를 찾아 권종별 개수와 **총 합계 금액(원)**을 계산해 보여 주는 Streamlit 웹 애플리케이션입니다.

- **겹침·적층·밀집 접촉 대응**: 원호 기반 멀티패스 검출 + Z-순서(앞/뒤 가림) 가시 마스크 분리 + 마스크드 극좌표 에지 FFT 상관 + 중심 제약 SIFT + 한국은행 공식 지름 비율(원근 보정)을 결합해 일부만 보이는 동전도 판별합니다.
- **프라이버시 우선 (메모리 전용 처리)**: 사용자가 업로드한 사진은 디스크(임시 폴더 포함)에 저장하지 않으며, 외부 AI/VLM API나 제3자 서버로 전송하지 않습니다.

---

## 1. 한국은행 공식 동전 규격 기준

출처: **한국은행(Bank of Korea, `https://www.bok.or.kr`)** 현용 주화 규격 안내 및 주화의 변천

| 권종 | 구분 | 지름 (mm) | 무게 (g) | 소재 / 외관 색상 | 도안 (앞면 / 뒷면) |
| --- | --- | ---: | ---: | --- | --- |
| **500원** | 현용 (1982~) | 26.50 | 7.70 | 백동 / 은백색 | 학 / `500` |
| **100원** | 현용 (1970~, 개정 1983~) | 24.00 | 5.42 | 백동 / 은백색 | 충무공 이순신 / `100` |
| **50원** | 현용 (1972~, 개정 1983~) | 21.60 | 4.16 | 양백 / 은백색 | 벼이삭 / `50` |
| **10원 (신형)** | 라 10원화 (2006.12.18~) | 18.00 | 1.22 | 구리씌움 알루미늄 / 적갈색 | 다보탑 / `10` |
| **10원 (구형)** | 가·나·다 10원화 (1966~2006, 통용 유효) | 22.86 | 4.06 | 황동 / 황동색 | 다보탑 / `10` |

---

## 2. 로컬 실행 방법 (Windows PowerShell · `.venv` 전용)

```powershell
# 1) 가상환경 생성 (Python 3.13)
python -m venv .venv

# 2) 의존성 설치
.\.venv\Scripts\pip.exe install -r requirements-dev.txt

# 3) Streamlit 웹 앱 실행
.\.venv\Scripts\streamlit.exe run app.py
```

### CLI 실행 예시
```powershell
# 단일 이미지 로드 및 예측(answers.csv 포맷 출력 + 정답 비교)
.\.venv\Scripts\python.exe -m src.coin_counter.predict "sample image/test/test1.png" --answers "sample image/answers.csv"

# 전체 테스트셋 배치 정확도 평가
.\.venv\Scripts\python.exe -m src.coin_counter.evaluator --test-dir "sample image/test" --answers "sample image/answers.csv"

# 자동화 테스트 실행 (9단계 완료 후)
.\.venv\Scripts\pytest.exe -v
```

---

## 3. Streamlit Community Cloud 배포 방법

1. [Streamlit Community Cloud](https://share.streamlit.io/)에 GitHub 계정으로 로그인합니다.
2. **Create app** → 저장소 `winduser9/CoinTestApp`, 브랜치 `main`, **Main file path**: `app.py` 선택.
3. `.python-version`(`3.13`), `requirements.txt`(`opencv-python-headless` 포함), `.streamlit/config.toml`이 자동으로 인식되어 배포됩니다.

---

## 4. 개인정보 및 보안 정책

- 업로드된 사진은 `io.BytesIO` / `numpy.ndarray`로 RAM 안에서만 디코딩·분석되며 디스크에 기록되지 않습니다.
- 결과 CSV 다운로드는 서버 디스크에 파일을 생성하지 않고 메모리 문자열 버퍼(`st.download_button`)로 전달됩니다.
- 모든 인식 알고리즘은 외부 API 호출 없이 앱 프로세스 내부에서만 실행됩니다.
