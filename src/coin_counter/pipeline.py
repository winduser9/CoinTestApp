"""종단간 동전 인식 파이프라인 및 메모리 오버레이 렌더링 모듈.

규칙 4(사진 미저장·외부 미전송) 준수:
- `bytes` 입력을 RAM에서 디코딩·리사이즈·검출·분류·시각화하고, 디스크에는 일절 쓰지 않는다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.coin_counter.classifier import ClassifiedCoin, classify_coins
from src.coin_counter.detector import detect_coins
from src.coin_counter.io_utils import AnswerRow, decode_image_bytes
from src.coin_counter.reference import CoinReference, get_reference_bank
from src.coin_counter.specs import (
    SUPPORTED_DENOMINATIONS,
    compute_total_count,
    compute_total_won,
)

# 성능(목표 5초 이내)을 위해 장변이 이 값을 초과하면 메모리에서 리사이즈 후 처리
MAX_PROCESSING_SIDE: int = 1400

# 오버레이 권종별 BGR 색상
_DENOM_COLORS_BGR: dict[int, tuple[int, int, int]] = {
    10: (40, 120, 230),   # 주황/구리색
    50: (40, 180, 75),    # 녹색
    100: (220, 130, 30),  # 파란색
    500: (190, 45, 200),  # 자주색
}


@dataclass
class AnalysisResult:
    """단일 동전 사진 분석 결과 (메모리 전용 객체)."""

    file_name: str
    detections: list[ClassifiedCoin]
    counts_by_denom: dict[int, int]
    total_count: int
    total_won: int
    overlay_bgr: np.ndarray
    elapsed_sec: float
    image_shape: tuple[int, int, int]

    def to_answer_row(self, note: str = "") -> AnswerRow:
        """분석 결과를 `answers.csv` 포맷의 `AnswerRow`로 변환한다."""
        return AnswerRow.from_counts(
            file_name=self.file_name,
            counts_by_denom=self.counts_by_denom,
            note=note,
        )


def _resize_for_processing(img_bgr: np.ndarray, max_side: int = MAX_PROCESSING_SIDE) -> np.ndarray:
    """이미지가 너무 크면 종횡비를 유지해 메모리에서 리사이즈한다."""
    h, w = img_bgr.shape[:2]
    longest = max(h, w)
    if longest <= max_side:
        return img_bgr
    scale = max_side / float(longest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)


def render_overlay(
    img_bgr: np.ndarray,
    detections: Sequence[ClassifiedCoin],
    show_confidence: bool = True,
) -> np.ndarray:
    """검출된 동전 윤곽, 번호, 권종, 신뢰도를 메모리 이미지에 그려 반환한다."""
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 280.0)))
    font_scale = max(0.45, min(0.95, min(h, w) / 950.0))

    for det in detections:
        cand = det.candidate
        color = _DENOM_COLORS_BGR.get(det.denomination, (0, 200, 200))
        if det.needs_review:
            color = (0, 215, 255)  # 확인 필요: 노란색 강조

        center = (int(round(cand.cx)), int(round(cand.cy)))
        radius = max(4, int(round(cand.radius)))
        cv2.circle(canvas, center, radius, color, thickness)
        cv2.circle(canvas, center, max(2, thickness), color, -1)

        label = f"#{cand.candidate_id} {det.denomination}W"
        if show_confidence:
            label += f" {int(round(det.confidence * 100))}%"
        if det.needs_review:
            label += "?"

        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        tx = max(2, min(w - tw - 4, center[0] - tw // 2))
        ty = max(th + 4, min(h - baseline - 2, center[1] - radius - 4))
        if ty <= th + 6:
            ty = min(h - baseline - 2, center[1] + th // 2)

        cv2.rectangle(
            canvas,
            (tx - 2, ty - th - 2),
            (tx + tw + 2, ty + baseline + 2),
            (20, 20, 20),
            thickness=cv2.FILLED,
        )
        cv2.putText(
            canvas,
            label,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def analyze_image_bytes(
    data: bytes,
    file_name: str = "uploaded_image",
    refer_dir: Path | None = None,
    reference_bank: Sequence[CoinReference] | None = None,
    show_confidence: bool = True,
) -> AnalysisResult:
    """이미지 바이트를 RAM에서 분석해 권종별 개수, 합계 금액, 오버레이 이미지를 반환한다."""
    start = time.perf_counter()

    raw_bgr = decode_image_bytes(data)
    work_bgr = _resize_for_processing(raw_bgr)

    bank = (
        reference_bank
        if reference_bank is not None
        else get_reference_bank(str(refer_dir) if refer_dir is not None else None)
    )

    candidates = detect_coins(work_bgr)
    detections = classify_coins(work_bgr, candidates, bank)

    counts: dict[int, int] = {denom: 0 for denom in SUPPORTED_DENOMINATIONS}
    for det in detections:
        counts[det.denomination] += 1

    total_count = compute_total_count(counts)
    total_won = compute_total_won(counts)
    overlay_bgr = render_overlay(work_bgr, detections, show_confidence=show_confidence)
    elapsed_sec = round(time.perf_counter() - start, 3)

    return AnalysisResult(
        file_name=file_name,
        detections=detections,
        counts_by_denom=counts,
        total_count=total_count,
        total_won=total_won,
        overlay_bgr=overlay_bgr,
        elapsed_sec=elapsed_sec,
        image_shape=work_bgr.shape,
    )
