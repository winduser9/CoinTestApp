"""`refer` 5장 기반 한국 동전 통합 레퍼런스/특징 추출 모듈.

- `front.avif`, `back.avif`, `500won_back.png`, `new_refer.png`, `new_refer_blight.png`
  5장을 모두 통합해 10(신·구)·50·100·500원 앞·뒷면 멀티 조명 레퍼런스 뱅크를 구축한다.
- 합계 대상 외인 1원·5원 주화는 자동 제외한다.
- 모든 패치·특징점·색상 통계는 RAM(메모리)에서만 생성·캐싱하며 디스크에 저장하지 않는다.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from src.coin_counter.io_utils import get_default_sample_dir, load_image_from_path
from src.coin_counter.specs import SUPPORTED_DENOMINATIONS

# 레퍼런스 패치 표준 해상도 (SIFT/색상 비교용 정사각형)
PATCH_SIZE: int = 256


@dataclass(frozen=True)
class _GridCoinSlot:
    """참조 격자 이미지 내 개별 칸의 권종 메타데이터 (`denomination=None`이면 제외)."""

    denomination: int | None
    side: str
    variant: str
    spec_variant: str  # specs.py 키와 일치: 'new' | 'old' | 'standard'


@dataclass(frozen=True)
class _ReferSheetConfig:
    """참조 이미지 1장의 분할 및 메타데이터 설정."""

    file_name: str
    row_counts: tuple[int, ...]
    lighting: str
    slots: tuple[_GridCoinSlot, ...]


# refer 폴더 5장의 공식 레이아웃 매핑 (위→아래 행, 왼쪽→오른쪽 열 순서)
_REFER_SHEETS: tuple[_ReferSheetConfig, ...] = (
    _ReferSheetConfig(
        file_name="front.avif",
        row_counts=(4, 3, 3),
        lighting="normal",
        slots=(
            # Row 0 (4): 구 1원, 현 1원, 신 10원, 구 5원
            _GridCoinSlot(None, "front", "excluded_1_old", "standard"),
            _GridCoinSlot(None, "front", "excluded_1_new", "standard"),
            _GridCoinSlot(10, "front", "new", "new"),
            _GridCoinSlot(None, "front", "excluded_5", "standard"),
            # Row 1 (3): 구 10원(1983~2006), 현 500원, 구구 10원(1966~1982)
            _GridCoinSlot(10, "front", "old", "old"),
            _GridCoinSlot(500, "front", "standard", "standard"),
            _GridCoinSlot(10, "front", "old_1966", "old"),
            # Row 2 (3): 현 50원, 현 100원, 구 50원(1972~1982)
            _GridCoinSlot(50, "front", "standard", "standard"),
            _GridCoinSlot(100, "front", "standard", "standard"),
            _GridCoinSlot(50, "front", "old_1972", "standard"),
        ),
    ),
    _ReferSheetConfig(
        file_name="back.avif",
        row_counts=(4, 3, 3),
        lighting="normal",
        slots=(
            # Row 0 (4): 구 1원, 현 1원, 신 10원(2015), 구 5원
            _GridCoinSlot(None, "back", "excluded_1_old", "standard"),
            _GridCoinSlot(None, "back", "excluded_1_new", "standard"),
            _GridCoinSlot(10, "back", "new", "new"),
            _GridCoinSlot(None, "back", "excluded_5", "standard"),
            # Row 1 (3): 구 10원(1987), 구 100원(1980), 구구 10원(1970)
            _GridCoinSlot(10, "back", "old", "old"),
            _GridCoinSlot(100, "back", "old_1980", "standard"),
            _GridCoinSlot(10, "back", "old_1966", "old"),
            # Row 2 (3): 현 50원(1987), 현 100원(1996), 구 50원(1982)
            _GridCoinSlot(50, "back", "standard", "standard"),
            _GridCoinSlot(100, "back", "standard", "standard"),
            _GridCoinSlot(50, "back", "old_1972", "standard"),
        ),
    ),
    _ReferSheetConfig(
        file_name="500won_back.png",
        row_counts=(1,),
        lighting="normal",
        slots=(
            _GridCoinSlot(500, "back", "standard", "standard"),
        ),
    ),
    _ReferSheetConfig(
        file_name="new_refer.png",
        row_counts=(6, 6),
        lighting="dark",
        slots=(
            # Row 0 (front): 1, 5, 구 10원(황동), 50, 100, 500
            _GridCoinSlot(None, "front", "excluded_1", "standard"),
            _GridCoinSlot(None, "front", "excluded_5", "standard"),
            _GridCoinSlot(10, "front", "old", "old"),
            _GridCoinSlot(50, "front", "standard", "standard"),
            _GridCoinSlot(100, "front", "standard", "standard"),
            _GridCoinSlot(500, "front", "standard", "standard"),
            # Row 1 (back): 1, 5, 구 10원(2005), 50(1997), 100(1996), 500(1997)
            _GridCoinSlot(None, "back", "excluded_1", "standard"),
            _GridCoinSlot(None, "back", "excluded_5", "standard"),
            _GridCoinSlot(10, "back", "old", "old"),
            _GridCoinSlot(50, "back", "standard", "standard"),
            _GridCoinSlot(100, "back", "standard", "standard"),
            _GridCoinSlot(500, "back", "standard", "standard"),
        ),
    ),
    _ReferSheetConfig(
        file_name="new_refer_blight.png",
        row_counts=(6, 6),
        lighting="bright",
        slots=(
            # Row 0 (front): 1, 5, 신 10원(적갈색), 50, 100, 500
            _GridCoinSlot(None, "front", "excluded_1", "standard"),
            _GridCoinSlot(None, "front", "excluded_5", "standard"),
            _GridCoinSlot(10, "front", "new", "new"),
            _GridCoinSlot(50, "front", "standard", "standard"),
            _GridCoinSlot(100, "front", "standard", "standard"),
            _GridCoinSlot(500, "front", "standard", "standard"),
            # Row 1 (back): 1, 5, 신 10원(2013), 50(2007), 100(2007), 500(2008)
            _GridCoinSlot(None, "back", "excluded_1", "standard"),
            _GridCoinSlot(None, "back", "excluded_5", "standard"),
            _GridCoinSlot(10, "back", "new", "new"),
            _GridCoinSlot(50, "back", "standard", "standard"),
            _GridCoinSlot(100, "back", "standard", "standard"),
            _GridCoinSlot(500, "back", "standard", "standard"),
        ),
    ),
)


@dataclass(frozen=True)
class CoinReference:
    """단일 레퍼런스 동전 패치와 추출된 색상·국소 특징점(SIFT) 데이터."""

    denomination: int                  # 10, 50, 100, 500
    side: str                          # 'front' | 'back'
    variant: str                       # 세부 변형 ('new', 'old', 'standard', ...)
    spec_variant: str                  # specs.py 규격 키 ('new', 'old', 'standard')
    source: str                        # 원본 파일명
    lighting: str                      # 'normal' | 'dark' | 'bright'
    patch_bgr: np.ndarray              # PATCH_SIZE x PATCH_SIZE x 3 (uint8)
    mask: np.ndarray                   # PATCH_SIZE x PATCH_SIZE 원형 마스크 (uint8)
    hsv_mean: tuple[float, float, float]
    lab_mean: tuple[float, float, float]
    lab_std: tuple[float, float, float]
    hs_hist: np.ndarray                # 정규화된 H-S 2D 히스토그램 (float32)
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray            # (N, 128) float32 SIFT 기술자

    @property
    def label(self) -> str:
        """표시용 권종 문자열(예: '500원')."""
        return f"{self.denomination}원"


def create_sift_extractor() -> cv2.SIFT:
    """금속 양각(숫자·도안)에 민감하도록 조정된 SIFT 추출기를 생성한다."""
    return cv2.SIFT_create(
        nfeatures=400,
        contrastThreshold=0.02,
        edgeThreshold=12,
    )


def preprocess_gray_for_features(patch_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """조명 편차를 줄이고 동전 양각 대비를 강화한 그레이스케일 영상을 반환한다."""
    gray = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)
    # 배경 영역은 중간 회색으로 채워 경계 가짜 에지를 줄인다
    bg_val = int(np.median(enhanced[mask > 0])) if np.any(mask > 0) else 128
    out = np.full_like(enhanced, bg_val)
    out[mask > 0] = enhanced[mask > 0]
    return out


def extract_color_features(
    patch_bgr: np.ndarray,
    mask: np.ndarray,
) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
    np.ndarray,
]:
    """원형 내부 영역(테두리 제외)에서 HSV/Lab 색상 통계 및 H-S 히스토그램을 계산한다."""
    # 테두리 그림자/배경 섞임을 피하기 위해 마스크를 살짝 안쪽으로 축소
    k_size = max(5, (min(mask.shape[:2]) // 20) | 1)
    inner_mask = cv2.erode(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
    )
    use_mask = inner_mask if np.count_nonzero(inner_mask) > 50 else mask

    hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)

    hsv_pixels = hsv[use_mask > 0]
    lab_pixels = lab[use_mask > 0]

    hsv_mean = tuple(float(v) for v in hsv_pixels.mean(axis=0))
    lab_mean = tuple(float(v) for v in lab_pixels.mean(axis=0))
    lab_std = tuple(float(v) for v in lab_pixels.std(axis=0))

    hs_hist = cv2.calcHist([hsv], [0, 1], use_mask, [30, 32], [0, 180, 0, 256])
    cv2.normalize(hs_hist, hs_hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)

    return hsv_mean, lab_mean, lab_std, hs_hist.astype(np.float32)


def _segment_grid_coins(
    img_bgr: np.ndarray,
    row_counts: tuple[int, ...],
) -> list[tuple[float, float, float]]:
    """흰 배경의 참조 이미지에서 개별 동전의 (cx, cy, radius)를 행→열 순으로 추출한다."""
    h, w = img_bgr.shape[:2]
    expected_total = sum(row_counts)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    # 밝은 은화(`new_refer_blight.png`)도 놓치지 않도록 채도·명도 결합
    fg = ((gray < 242) | (hsv[:, :, 1] > 20)).astype(np.uint8) * 255

    # 1) 동전 내부의 밝은 하이라이트 구멍을 채워 완전한 원판 마스크로 만든다
    close_k = max(3, (min(h, w) // 90) | 1)
    fg = cv2.morphologyEx(
        fg,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k)),
    )
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(fg)
    min_contour_area = h * w * 0.002
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_contour_area:
            cv2.drawContours(solid, [cnt], -1, 255, thickness=cv2.FILLED)

    # 단일 동전 이미지(예: 500won_back.png)는 외접원 직접 사용
    if expected_total == 1:
        cnts, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            raise ValueError("단일 참조 이미지에서 동전 영역을 찾지 못했습니다.")
        largest = max(cnts, key=cv2.contourArea)
        (cx, cy), radius = cv2.minEnclosingCircle(largest)
        return [(float(cx), float(cy), float(radius))]

    # 2) 인접 동전이 살짝 붙어 있어도 거리 변환(Distance Transform) 극댓값으로 분리
    dist = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    approx_min_r = max(10, int(min(h / (len(row_counts) * 3.8), w / (max(row_counts) * 3.8))))
    dil_k = approx_min_r * 2 + 1
    local_max = (
        (dist == cv2.dilate(dist, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_k, dil_k))))
        & (dist >= approx_min_r)
    )
    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(local_max.astype(np.uint8))

    candidates: list[tuple[float, float, float]] = []
    for label_idx in range(1, num_labels):
        cx, cy = float(centroids[label_idx][0]), float(centroids[label_idx][1])
        r = float(dist[int(round(cy)), int(round(cx))])
        candidates.append((cx, cy, r))

    # 반지름 큰 순으로 expected_total개 선택 (미세 잡음 피크 제거)
    if len(candidates) < expected_total:
        raise ValueError(
            f"참조 이미지에서 기대 동전 수({expected_total})보다 적게 검출됨: {len(candidates)}개"
        )
    candidates = sorted(candidates, key=lambda item: item[2], reverse=True)[:expected_total]

    # 3) 위→아래 행 그룹핑 후 각 행을 왼쪽→오른쪽(cx) 순으로 정렬
    candidates.sort(key=lambda item: item[1])
    ordered: list[tuple[float, float, float]] = []
    offset = 0
    for count_in_row in row_counts:
        row_slice = candidates[offset : offset + count_in_row]
        row_slice.sort(key=lambda item: item[0])
        ordered.extend(row_slice)
        offset += count_in_row

    return ordered


def _extract_circular_patch(
    img_bgr: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """동전 중심과 반지름을 기준으로 정규화된 정사각형 패치와 원형 마스크를 메모리에서 생성한다."""
    h, w = img_bgr.shape[:2]
    r_int = max(8, int(round(radius)))
    x1 = max(0, int(round(cx)) - r_int)
    y1 = max(0, int(round(cy)) - r_int)
    x2 = min(w, int(round(cx)) + r_int)
    y2 = min(h, int(round(cy)) + r_int)

    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        raise ValueError("동전 크롭 영역이 비어 있습니다.")

    resized = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)

    # 배경 노이즈 차단을 위해 반지름 94% 원형 마스크 적용
    mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
    center = patch_size // 2
    cv2.circle(mask, (center, center), int(patch_size * 0.47), 255, thickness=cv2.FILLED)

    masked_bgr = np.full_like(resized, 255)
    masked_bgr[mask > 0] = resized[mask > 0]
    return masked_bgr, mask


def build_reference_bank(refer_dir: Path | None = None) -> list[CoinReference]:
    """`refer` 폴더의 5개 참조 이미지를 통합 분석해 레퍼런스 동전 목록을 반환한다."""
    base_dir = Path(refer_dir) if refer_dir is not None else (get_default_sample_dir() / "refer")
    if not base_dir.is_dir():
        raise FileNotFoundError(f"참조 이미지 폴더를 찾을 수 없습니다: {base_dir}")

    sift = create_sift_extractor()
    bank: list[CoinReference] = []

    for sheet in _REFER_SHEETS:
        sheet_path = base_dir / sheet.file_name
        if not sheet_path.is_file():
            raise FileNotFoundError(f"필수 참조 이미지를 찾을 수 없습니다: {sheet_path}")

        img_bgr = load_image_from_path(sheet_path)
        circles = _segment_grid_coins(img_bgr, sheet.row_counts)

        if len(circles) != len(sheet.slots):
            raise ValueError(
                f"{sheet.file_name}: 검출 개수({len(circles)})와 슬롯 수({len(sheet.slots)}) 불일치"
            )

        for (cx, cy, radius), slot in zip(circles, sheet.slots):
            # 1원·5원 등 합계 대상 외 주화 자동 제외
            if slot.denomination is None or slot.denomination not in SUPPORTED_DENOMINATIONS:
                continue

            patch_bgr, mask = _extract_circular_patch(img_bgr, cx, cy, radius)
            hsv_mean, lab_mean, lab_std, hs_hist = extract_color_features(patch_bgr, mask)

            # SIFT 특징점은 원형 테두리 바깥 가짜 에지를 제외한 내부(88% 반지름)에서 추출
            feat_mask = np.zeros_like(mask)
            cv2.circle(
                feat_mask,
                (PATCH_SIZE // 2, PATCH_SIZE // 2),
                int(PATCH_SIZE * 0.44),
                255,
                thickness=cv2.FILLED,
            )
            gray_enh = preprocess_gray_for_features(patch_bgr, mask)
            keypoints, descriptors = sift.detectAndCompute(gray_enh, feat_mask)
            if descriptors is None:
                descriptors = np.empty((0, 128), dtype=np.float32)

            bank.append(
                CoinReference(
                    denomination=slot.denomination,
                    side=slot.side,
                    variant=slot.variant,
                    spec_variant=slot.spec_variant,
                    source=sheet.file_name,
                    lighting=sheet.lighting,
                    patch_bgr=patch_bgr,
                    mask=mask,
                    hsv_mean=hsv_mean,
                    lab_mean=lab_mean,
                    lab_std=lab_std,
                    hs_hist=hs_hist,
                    keypoints=tuple(keypoints),
                    descriptors=descriptors.astype(np.float32),
                )
            )

    return bank


@lru_cache(maxsize=2)
def get_reference_bank(refer_dir: str | None = None) -> tuple[CoinReference, ...]:
    """메모리 캐시된 통합 레퍼런스 뱅크를 반환한다(디스크 캐시 없음)."""
    path = Path(refer_dir) if refer_dir is not None else None
    return tuple(build_reference_bank(path))
