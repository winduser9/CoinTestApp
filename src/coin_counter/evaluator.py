r"""전체 테스트 이미지셋 배치 정확도 평가 CLI 모듈.

사용 예시 (Windows PowerShell):
    .\.venv\Scripts\python.exe -m src.coin_counter.evaluator --test-dir "sample image/test" --answers "sample image/answers.csv"

규칙 4 준수:
- 모든 테스트 이미지는 메모리로만 읽어 분석하며 별도 복사·저장하지 않는다.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from src.coin_counter.io_utils import AnswerRow, get_default_sample_dir, load_answers_csv
from src.coin_counter.pipeline import analyze_image_bytes
from src.coin_counter.reference import get_reference_bank


@dataclass(frozen=True)
class FileEvalResult:
    """단일 테스트 이미지의 정답 대비 평가 결과."""

    file_name: str
    pred_counts: dict[int, int]
    gt_counts: dict[int, int]
    pred_total_count: int
    gt_total_count: int
    pred_total_won: int
    gt_total_won: int
    won_abs_error: int
    won_error_pct: float
    won_accuracy_pct: float
    exact_match: bool
    elapsed_sec: float


@dataclass(frozen=True)
class DatasetEvalSummary:
    """전체 테스트셋 평가 요약."""

    items: list[FileEvalResult]
    total_pred_won: int
    total_gt_won: int
    overall_won_error_pct: float
    overall_won_accuracy_pct: float
    mean_won_accuracy_pct: float
    total_elapsed_sec: float


def evaluate_dataset(
    test_dir: Path,
    answers_path: Path,
    refer_dir: Path | None = None,
) -> DatasetEvalSummary:
    """`answers.csv`에 등록된 테스트 이미지 전체를 배치 분석하고 정확도 요약을 반환한다."""
    gt_rows: list[AnswerRow] = load_answers_csv(answers_path)
    bank = get_reference_bank(str(refer_dir) if refer_dir is not None else None)

    items: list[FileEvalResult] = []
    for gt in gt_rows:
        img_path = test_dir / gt.file_name
        if not img_path.is_file():
            raise FileNotFoundError(f"정답 CSV에 명시된 테스트 이미지가 없습니다: {img_path}")

        result = analyze_image_bytes(
            img_path.read_bytes(),
            file_name=gt.file_name,
            reference_bank=bank,
        )
        gt_counts = {10: gt.n_10, 50: gt.n_50, 100: gt.n_100, 500: gt.n_500}
        abs_err = abs(result.total_won - gt.total_won)
        err_pct = (abs_err / gt.total_won * 100.0) if gt.total_won > 0 else 0.0
        acc_pct = max(0.0, 100.0 - err_pct)
        exact = all(result.counts_by_denom[d] == gt_counts[d] for d in (10, 50, 100, 500))

        items.append(
            FileEvalResult(
                file_name=gt.file_name,
                pred_counts=result.counts_by_denom,
                gt_counts=gt_counts,
                pred_total_count=result.total_count,
                gt_total_count=gt.count,
                pred_total_won=result.total_won,
                gt_total_won=gt.total_won,
                won_abs_error=abs_err,
                won_error_pct=round(err_pct, 2),
                won_accuracy_pct=round(acc_pct, 2),
                exact_match=exact,
                elapsed_sec=result.elapsed_sec,
            )
        )

    total_pred_won = sum(item.pred_total_won for item in items)
    total_gt_won = sum(item.gt_total_won for item in items)
    total_abs_err = sum(item.won_abs_error for item in items)
    overall_err_pct = (total_abs_err / total_gt_won * 100.0) if total_gt_won > 0 else 0.0
    overall_acc_pct = max(0.0, 100.0 - overall_err_pct)
    mean_acc_pct = (
        sum(item.won_accuracy_pct for item in items) / len(items) if items else 0.0
    )
    total_elapsed = round(sum(item.elapsed_sec for item in items), 3)

    return DatasetEvalSummary(
        items=items,
        total_pred_won=total_pred_won,
        total_gt_won=total_gt_won,
        overall_won_error_pct=round(overall_err_pct, 2),
        overall_won_accuracy_pct=round(overall_acc_pct, 2),
        mean_won_accuracy_pct=round(mean_acc_pct, 2),
        total_elapsed_sec=total_elapsed,
    )


def format_evaluation_table(summary: DatasetEvalSummary) -> str:
    """배치 평가 결과를 콘솔 표 문자열로 포맷한다."""
    lines = [
        "=== 전체 테스트셋 배치 정확도 리포트 ===",
        f"{'파일명':<11} | {'예측(10/50/100/500)':<20} | {'정답(10/50/100/500)':<20} | "
        f"{'예측액':>7} | {'정답액':>7} | {'오차율':>6} | {'정확도':>6} | {'시간':>5}",
        "-" * 106,
    ]
    for it in summary.items:
        p = it.pred_counts
        g = it.gt_counts
        p_str = f"{p[10]}/{p[50]}/{p[100]}/{p[500]} ({it.pred_total_count})"
        g_str = f"{g[10]}/{g[50]}/{g[100]}/{g[500]} ({it.gt_total_count})"
        lines.append(
            f"{it.file_name:<11} | {p_str:<20} | {g_str:<20} | "
            f"{it.pred_total_won:>6,} | {it.gt_total_won:>6,} | "
            f"{it.won_error_pct:>5.1f}% | {it.won_accuracy_pct:>5.1f}% | {it.elapsed_sec:>4.2f}s"
        )
    lines.append("-" * 106)
    lines.append(
        f"전체 합계 기준 금액 정확도: {summary.overall_won_accuracy_pct:.2f}% "
        f"(누적 절대 오차율 {summary.overall_won_error_pct:.2f}%) | "
        f"파일 평균 정확도: {summary.mean_won_accuracy_pct:.2f}% | "
        f"총 소요시간: {summary.total_elapsed_sec:.2f}s"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    sample_dir = get_default_sample_dir()
    parser = argparse.ArgumentParser(description="테스트 이미지 전체 정확도 평가")
    parser.add_argument("--test-dir", type=Path, default=sample_dir / "test")
    parser.add_argument("--answers", type=Path, default=sample_dir / "answers.csv")
    parser.add_argument("--refer-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    summary = evaluate_dataset(args.test_dir, args.answers, args.refer_dir)
    print(format_evaluation_table(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
