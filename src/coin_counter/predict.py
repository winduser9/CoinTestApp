r"""단일 사용자 이미지를 로드해 동전 인식 결과와 answers.csv 포맷 행을 출력하는 CLI.

사용 예시 (Windows PowerShell):
    .\.venv\Scripts\python.exe -m src.coin_counter.predict "sample image/test/test1.png"
    .\.venv\Scripts\python.exe -m src.coin_counter.predict "sample image/test/test1.png" --answers "sample image/answers.csv"

규칙 4 준수:
- 입력 이미지는 메모리(RAM)로만 읽어 분석하며, 어떤 이미지 파일도 디스크에 저장하지 않는다.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.coin_counter.io_utils import (
    AnswerRow,
    detect_image_format,
    load_answers_csv,
    serialize_answers_csv,
)
from src.coin_counter.pipeline import AnalysisResult, analyze_image_bytes


def find_ground_truth(file_name: str, answers_path: Path | None) -> AnswerRow | None:
    """`answers.csv`에 동일 파일명의 정답 행이 있으면 반환하고, 없으면 `None`을 반환한다."""
    if answers_path is None or not answers_path.is_file():
        return None
    rows = load_answers_csv(answers_path)
    for row in rows:
        if row.file_name == file_name:
            return row
    return None


def format_prediction_report(
    result: AnalysisResult,
    image_format: str,
    ground_truth: AnswerRow | None = None,
) -> str:
    """예측 결과, `answers.csv` 포맷 행, (있을 경우) 정답 비교 리포트를 문자열로 생성한다."""
    lines: list[str] = []
    lines.append(f"=== 동전 인식 결과: {result.file_name} ===")
    lines.append(
        f"- 실제 포맷: {image_format} | 처리 해상도: {result.image_shape[1]}x{result.image_shape[0]} "
        f"| 처리 시간: {result.elapsed_sec:.3f}초"
    )
    lines.append(
        f"- 권종별 개수: 10원={result.counts_by_denom[10]}, "
        f"50원={result.counts_by_denom[50]}, "
        f"100원={result.counts_by_denom[100]}, "
        f"500원={result.counts_by_denom[500]}"
    )
    lines.append(f"- 총 개수: {result.total_count}개 | 총 합계 금액: {result.total_won:,}원")

    review_count = sum(1 for d in result.detections if d.needs_review)
    if review_count > 0:
        lines.append(f"- 확인 필요(저신뢰) 후보: {review_count}개")

    if result.detections:
        lines.append("- 개별 검출 상세:")
        for det in result.detections:
            c = det.candidate
            flag = " [확인필요]" if det.needs_review else ""
            lines.append(
                f"  #{c.candidate_id:>2}: {det.denomination:>3}원({det.spec_variant}/{det.side}) "
                f"신뢰도={det.confidence * 100:5.1f}% 색상={det.color_family:<6} "
                f"중심=({c.cx:.0f},{c.cy:.0f}) 반지름={c.radius:.1f}px{flag}"
            )

    lines.append("")
    lines.append("[answers.csv 포맷 출력]")
    csv_block = serialize_answers_csv([result.to_answer_row(note="CLI 예측")]).strip()
    lines.append(csv_block)

    if ground_truth is not None:
        won_diff = result.total_won - ground_truth.total_won
        cnt_diff = result.total_count - ground_truth.count
        won_err_pct = (
            abs(won_diff) / ground_truth.total_won * 100.0
            if ground_truth.total_won > 0
            else (0.0 if won_diff == 0 else 100.0)
        )
        exact = (
            result.counts_by_denom[10] == ground_truth.n_10
            and result.counts_by_denom[50] == ground_truth.n_50
            and result.counts_by_denom[100] == ground_truth.n_100
            and result.counts_by_denom[500] == ground_truth.n_500
        )
        lines.append("")
        lines.append("[정답(answers.csv) 대비 비교]")
        lines.append(
            f"- 정답: 10원={ground_truth.n_10}, 50원={ground_truth.n_50}, "
            f"100원={ground_truth.n_100}, 500원={ground_truth.n_500} "
            f"| 총 {ground_truth.count}개, {ground_truth.total_won:,}원"
        )
        lines.append(
            f"- 차이: 개수 {cnt_diff:+d}개, 금액 {won_diff:+,}원 "
            f"(금액 오차율 {won_err_pct:.1f}%) | 권종 완전일치: {'YES' if exact else 'NO'}"
        )
    else:
        lines.append("")
        lines.append("[정답 비교] answers.csv에 등록되지 않은 이미지 — 예측 결과만 출력했습니다.")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="원하는 동전 이미지를 메모리로 로드해 권종별 개수·합계 금액을 출력합니다."
    )
    parser.add_argument("image_path", type=Path, help="분석할 동전 이미지 파일 경로")
    parser.add_argument(
        "--answers",
        type=Path,
        default=None,
        help="정답 비교용 answers.csv 경로 (선택)",
    )
    parser.add_argument(
        "--refer-dir",
        type=Path,
        default=None,
        help="참조 이미지 폴더 경로 (미지정 시 기본 sample image/refer 사용)",
    )
    args = parser.parse_args(argv)

    image_path: Path = args.image_path
    if not image_path.is_file():
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {image_path}")

    raw_bytes = image_path.read_bytes()
    img_fmt = detect_image_format(raw_bytes)
    result = analyze_image_bytes(
        raw_bytes,
        file_name=image_path.name,
        refer_dir=args.refer_dir,
    )
    gt = find_ground_truth(image_path.name, args.answers)
    print(format_prediction_report(result, image_format=img_fmt, ground_truth=gt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
