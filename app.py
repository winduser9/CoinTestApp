r"""한국 동전 인식 및 합계 계산 Streamlit 웹 앱 (7단계).

실행 방법 (Windows PowerShell):
    .\.venv\Scripts\streamlit.exe run app.py

프라이버시 원칙 (AGENTS.md 규칙 4):
- 사용자가 업로드한 사진은 디스크(임시 폴더 포함)에 절대 저장하지 않는다.
- 모든 이미지 디코딩·분석·오버레이 렌더링·CSV 다운로드 생성은 RAM 안에서만 수행한다.
- 외부 AI/VLM API나 제3자 서버로 사진을 전송하지 않는다.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from src.coin_counter.io_utils import (
    AnswerRow,
    decode_image_bytes,
    detect_image_format,
    get_default_sample_dir,
    serialize_answers_csv,
)
from src.coin_counter.pipeline import analyze_image_bytes
from src.coin_counter.predict import find_ground_truth
from src.coin_counter.reference import CoinReference, get_reference_bank
from src.coin_counter.specs import COIN_SPECS, SUPPORTED_DENOMINATIONS

st.set_page_config(
    page_title="한국 동전 인식 · 합계 계산기",
    page_icon="🪙",
    layout="wide",
)


@st.cache_resource(show_spinner="한국 동전 레퍼런스 특징을 메모리에 준비하는 중...")
def _load_cached_reference_bank() -> tuple[CoinReference, ...]:
    """앱 수명 동안 31개 통합 레퍼런스 뱅크를 RAM에 1회만 구축해 재사용한다."""
    return get_reference_bank()


def _render_sidebar() -> tuple[bool, bool, Path | None]:
    """사이드바(옵션, 로컬 샘플 빠른 불러오기, 한국은행 규격표)를 렌더링한다."""
    with st.sidebar:
        st.header("설정 및 참고 정보")
        show_confidence = st.toggle("오버레이에 신뢰도(%) 표시", value=True)
        compare_answers = st.toggle("로컬 answers.csv 정답과 비교", value=True)

        st.divider()
        st.subheader("로컬 샘플 빠른 테스트")
        sample_test_dir = get_default_sample_dir() / "test"
        selected_sample_path: Path | None = None
        if sample_test_dir.is_dir():
            sample_files = sorted(p for p in sample_test_dir.iterdir() if p.is_file())
            options = ["(직접 업로드 사용)"] + [p.name for p in sample_files]
            choice = st.selectbox(
                "업로드 대신 로컬 샘플 선택",
                options=options,
                index=0,
                help="직접 사진을 올리지 않아도 sample image/test 이미지를 메모리로 읽어 바로 확인할 수 있습니다.",
            )
            if choice != "(직접 업로드 사용)":
                selected_sample_path = sample_test_dir / choice
        else:
            st.caption("로컬 테스트 샘플 폴더가 없어 업로드 전용 모드로 동작합니다.")

        st.divider()
        st.subheader("한국은행 공식 동전 규격")
        spec_rows = [
            {
                "권종": f"{s.denomination}원" + (f" ({'신형' if s.variant == 'new' else '구형'})" if s.denomination == 10 else ""),
                "지름(mm)": f"{s.diameter_mm:.2f}",
                "무게(g)": f"{s.weight_g:.2f}",
                "도안": s.front_motif,
            }
            for s in COIN_SPECS
        ]
        st.dataframe(pd.DataFrame(spec_rows), hide_index=True, width="stretch")
        st.caption("출처: 한국은행(bok.or.kr) 현용 주화 규격 안내 (구형 10원 포함 통용)")

    return show_confidence, compare_answers, selected_sample_path


def _render_ground_truth_comparison(
    pred_counts: dict[int, int],
    pred_total_count: int,
    pred_total_won: int,
    gt: AnswerRow,
) -> None:
    """로드한 파일명이 answers.csv에 존재할 때 정답 대비 비교 표를 출력한다."""
    won_diff = pred_total_won - gt.total_won
    err_pct = abs(won_diff) / gt.total_won * 100.0 if gt.total_won > 0 else 0.0
    acc_pct = max(0.0, 100.0 - err_pct)
    exact = (
        pred_counts[10] == gt.n_10
        and pred_counts[50] == gt.n_50
        and pred_counts[100] == gt.n_100
        and pred_counts[500] == gt.n_500
    )

    st.subheader("정답(answers.csv) 대비 비교")
    c1, c2, c3 = st.columns(3)
    c1.metric("정답 합계 금액", f"{gt.total_won:,}원", delta=f"{won_diff:+,}원 (예측 차이)")
    c2.metric("금액 정확도", f"{acc_pct:.1f}%", delta=f"오차 {err_pct:.1f}%")
    c3.metric("권종 완전 일치", "일치" if exact else "일부 차이", delta=f"개수 {pred_total_count - gt.count:+d}개")

    cmp_df = pd.DataFrame(
        [
            {"권종": "500원", "예측 개수": pred_counts[500], "정답 개수": gt.n_500, "차이": pred_counts[500] - gt.n_500},
            {"권종": "100원", "예측 개수": pred_counts[100], "정답 개수": gt.n_100, "차이": pred_counts[100] - gt.n_100},
            {"권종": "50원", "예측 개수": pred_counts[50], "정답 개수": gt.n_50, "차이": pred_counts[50] - gt.n_50},
            {"권종": "10원", "예측 개수": pred_counts[10], "정답 개수": gt.n_10, "차이": pred_counts[10] - gt.n_10},
        ]
    )
    st.dataframe(cmp_df, hide_index=True, width="stretch")
    if gt.note:
        st.caption(f"정답 비고: {gt.note}")


def main() -> None:
    st.title("🪙 한국 동전 인식 · 합계 계산기")
    st.info(
        "🔒 **프라이버시 보호**: 업로드하신 동전 사진은 디스크에 저장하거나 외부 서버·AI API로 전송하지 않으며, "
        "실행 중인 메모리(RAM) 안에서만 분석한 뒤 즉시 폐기됩니다."
    )

    show_confidence, compare_answers, selected_sample_path = _render_sidebar()

    uploaded_file = st.file_uploader(
        "동전 사진을 업로드하세요 (10·50·100·500원, 겹침·적층 지원)",
        type=["png", "jpg", "jpeg", "webp", "avif"],
        help="파일 확장자와 실제 포맷이 달라도 메모리 헤더 기반으로 PNG/JPEG/WebP/AVIF를 자동 판별합니다.",
    )

    image_bytes: bytes | None = None
    file_name: str = ""

    # 사용자가 직접 업로드한 파일을 최우선으로 사용
    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        file_name = uploaded_file.name
    elif selected_sample_path is not None and selected_sample_path.is_file():
        image_bytes = selected_sample_path.read_bytes()
        file_name = selected_sample_path.name

    if image_bytes is None:
        st.markdown(
            "위 업로드 창에 동전 사진을 끌어다 놓거나, 왼쪽 사이드바의 **로컬 샘플 빠른 테스트**에서 "
            "`test1.png` ~ `test6.png`를 선택해 바로 결과를 확인해 보세요."
        )
        return

    try:
        img_format = detect_image_format(image_bytes)
        bank = _load_cached_reference_bank()
        with st.spinner(f"'{file_name}' 분석 중..."):
            result = analyze_image_bytes(
                image_bytes,
                file_name=file_name,
                reference_bank=bank,
                show_confidence=show_confidence,
            )
    except Exception as exc:
        st.error(f"이미지를 분석하는 중 오류가 발생했습니다: {exc}")
        return

    # 1) 상단 핵심 지표
    review_count = sum(1 for d in result.detections if d.needs_review)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("총 합계 금액", f"{result.total_won:,}원")
    m2.metric("검출 동전 개수", f"{result.total_count}개")
    m3.metric("확인 필요(저신뢰)", f"{review_count}개")
    m4.metric("처리 시간", f"{result.elapsed_sec:.2f}초", delta=f"포맷: {img_format}")

    if review_count > 0:
        st.warning(
            f"신뢰도가 낮은 동전 후보가 {review_count}개 있습니다(노란색 `?` 표시). "
            "겹침·그림자가 심한 영역은 아래 검출 오버레이를 함께 확인해 주세요."
        )

    # 2) 메인 2열: 왼쪽 이미지 오버레이 / 오른쪽 권종별 집계 및 정답 비교
    left_col, right_col = st.columns([1.25, 1.0], gap="large")

    with left_col:
        tab_overlay, tab_orig = st.tabs(["검출 결과 오버레이", "원본 이미지"])
        with tab_overlay:
            overlay_rgb = cv2.cvtColor(result.overlay_bgr, cv2.COLOR_BGR2RGB)
            st.image(
                overlay_rgb,
                caption=f"{file_name} — 검출 {result.total_count}개 / 합계 {result.total_won:,}원",
                width="stretch",
            )
        with tab_orig:
            orig_rgb = cv2.cvtColor(decode_image_bytes(image_bytes), cv2.COLOR_BGR2RGB)
            st.image(orig_rgb, caption=f"원본 ({img_format})", width="stretch")

    with right_col:
        st.subheader("권종별 집계 내역")
        summary_rows = [
            {
                "권종": f"{denom}원",
                "개수": result.counts_by_denom[denom],
                "단가(원)": denom,
                "소계(원)": denom * result.counts_by_denom[denom],
            }
            for denom in reversed(SUPPORTED_DENOMINATIONS)
        ]
        summary_df = pd.DataFrame(summary_rows)
        st.dataframe(summary_df, hide_index=True, width="stretch")

        if compare_answers:
            answers_path = get_default_sample_dir() / "answers.csv"
            gt = find_ground_truth(file_name, answers_path)
            if gt is not None:
                st.divider()
                _render_ground_truth_comparison(
                    result.counts_by_denom,
                    result.total_count,
                    result.total_won,
                    gt,
                )
            else:
                st.caption("answers.csv에 등록되지 않은 새 이미지입니다 — 예측 결과만 표시합니다.")

    # 3) answers.csv 포맷 결과 출력 및 메모리 다운로드
    st.divider()
    st.subheader("answers.csv 포맷 결과")
    answer_row = result.to_answer_row(note="Streamlit 분석")
    csv_text = serialize_answers_csv([answer_row])
    st.code(csv_text.strip(), language="csv")
    st.download_button(
        label="결과 CSV 다운로드 (메모리 생성 · 디스크 미저장)",
        data=csv_text.encode("utf-8-sig"),
        file_name=f"{Path(file_name).stem}_result.csv",
        mime="text/csv",
    )

    # 4) 개별 동전 상세 표 (디버깅·피드백용)
    with st.expander(f"개별 검출 동전 상세 보기 ({len(result.detections)}개)", expanded=False):
        if result.detections:
            detail_rows = [
                {
                    "번호": f"#{d.candidate.candidate_id}",
                    "예측 권종": f"{d.denomination}원",
                    "세부": d.spec_variant,
                    "앞/뒤": d.side,
                    "신뢰도(%)": round(d.confidence * 100.0, 1),
                    "색상계열": d.color_family,
                    "가림(%)": round(d.candidate.occlusion_ratio * 100.0, 1),
                    "중심(x,y)": f"({d.candidate.cx:.0f}, {d.candidate.cy:.0f})",
                    "반지름(px)": round(d.candidate.radius, 1),
                    "확인필요": "예" if d.needs_review else "",
                }
                for d in result.detections
            ]
            st.dataframe(pd.DataFrame(detail_rows), hide_index=True, width="stretch")
        else:
            st.info("검출된 동전이 없습니다.")


if __name__ == "__main__":
    main()
