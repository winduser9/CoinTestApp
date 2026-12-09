"""동전 권종 분류 모듈 (6단계 2차: 부분 가시·단일 권종·구/신 10원 고도화).

핵심 신호 결합:
1. 순수 가시 영역(`visible_mask`) Lab 색상 분류 (적갈색 구리 vs 황동색 금빛 Hue 비율 분리):
   - 적갈색(`copper`: da>=9.5, da/db>=0.52) → 신형 10원(18.00mm) 전용
   - 황동색(`brass`: db>=14.0, da/db<0.52) → 구형 10원(22.86mm) 전용
   - 은백색(`silver`) → 50·100·500원 전용
2. 조명·회전 불변 **마스크드 극좌표 에지 FFT 상관(Masked Polar Edge NCC)**:
   - 동전 중심 기준 `(r, θ)` 극좌표로 펼친 Sobel 기울기 크기 맵(조명 방향 반전에 불변)을
     FFT 원형 교차상관으로 0°~360° 전 각도 동시 매칭.
   - 외곽 공용 테두리(`한국은행`, 구슬 점)를 제외하고 내부 코어(`0.08R~0.80R`)만 비교하며,
     부분 가림 동전도 `visible_mask` 내부 에너지로 정규화해 일부 문양·숫자만으로 판별 가능.
3. 중심 제약 CLAHE-SIFT + 유사변환 RANSAC 보조 신호:
   - 동전 중심 이동이 과도한 거짓 정합을 차단하고 중심부 특징점에 높은 가중치 부여.
4. 한국은행 공식 규격 지름 비율(전역 `px/mm` 앵커 추정) 및 단일 크기 군집/원근 기울기 적응.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.coin_counter.detector import CoinCandidate
from src.coin_counter.reference import (
    PATCH_SIZE,
    CoinReference,
    create_sift_extractor,
    preprocess_gray_for_features,
)
from src.coin_counter.specs import DIAMETER_MM_BY_KEY, SUPPORTED_DENOMINATIONS

SPEC_CLASSES: tuple[tuple[int, str], ...] = (
    (10, "new"),
    (10, "old"),
    (50, "standard"),
    (100, "standard"),
    (500, "standard"),
)

LOW_CONFIDENCE_THRESHOLD: float = 0.45

# 극좌표 에지 디스크립터 해상도 (각도 90분할=4도 간격, 반지름 36분할)
_POLAR_N_R: int = 36
_POLAR_N_T: int = 90


@dataclass(frozen=True)
class ClassifiedCoin:
    """최종 분류가 완료된 개별 동전 결과."""

    candidate: CoinCandidate
    denomination: int                  # 10, 50, 100, 500
    spec_variant: str                  # 'new' | 'old' | 'standard'
    side: str                          # 'front' | 'back' | 'unknown'
    confidence: float                  # 0.0 ~ 1.0
    color_family: str                  # 'copper' | 'brass' | 'silver'
    needs_review: bool
    class_scores: dict[str, float]


@dataclass(frozen=True)
class _PolarRefCacheEntry:
    """레퍼런스 1개의 사전 계산된 극좌표 FFT 스펙트럼."""

    denomination: int
    spec_variant: str
    side: str
    fft_conj: np.ndarray       # conj(rfft(ref_p))
    fft_sq_conj: np.ndarray    # conj(rfft(ref_p^2))


_POLAR_CACHE: dict[int, list[_PolarRefCacheEntry]] = {}


def _extract_candidate_patch(
    img_bgr: np.ndarray,
    cand: CoinCandidate,
    patch_size: int = PATCH_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """후보의 추정 원 중심·반지름을 기준으로 256×256 패치와 순수 가시 마스크를 생성한다."""
    h, w = img_bgr.shape[:2]
    r_int = max(8, int(round(cand.radius)))
    x1, y1, x2, y2 = cand.bbox

    side = 2 * r_int
    canvas_bgr = np.full((side, side, 3), 255, dtype=np.uint8)
    canvas_mask = np.zeros((side, side), dtype=np.uint8)

    ox = int(round(cand.cx)) - r_int
    oy = int(round(cand.cy)) - r_int

    src_x1 = max(0, x1)
    src_y1 = max(0, y1)
    src_x2 = min(w, x2)
    src_y2 = min(h, y2)

    if src_x2 > src_x1 and src_y2 > src_y1:
        dst_x1 = src_x1 - ox
        dst_y1 = src_y1 - oy
        dst_x2 = dst_x1 + (src_x2 - src_x1)
        dst_y2 = dst_y1 + (src_y2 - src_y1)

        c_x1 = max(0, dst_x1)
        c_y1 = max(0, dst_y1)
        c_x2 = min(side, dst_x2)
        c_y2 = min(side, dst_y2)
        if c_x2 > c_x1 and c_y2 > c_y1:
            crop_x1 = src_x1 + (c_x1 - dst_x1)
            crop_y1 = src_y1 + (c_y1 - dst_y1)
            crop_x2 = crop_x1 + (c_x2 - c_x1)
            crop_y2 = crop_y1 + (c_y2 - c_y1)
            canvas_bgr[c_y1:c_y2, c_x1:c_x2] = img_bgr[crop_y1:crop_y2, crop_x1:crop_x2]

            m_x1 = crop_x1 - x1
            m_y1 = crop_y1 - y1
            m_x2 = m_x1 + (c_x2 - c_x1)
            m_y2 = m_y1 + (c_y2 - c_y1)
            if (
                0 <= m_x1 < m_x2 <= cand.visible_mask.shape[1]
                and 0 <= m_y1 < m_y2 <= cand.visible_mask.shape[0]
            ):
                canvas_mask[c_y1:c_y2, c_x1:c_x2] = cand.visible_mask[m_y1:m_y2, m_x1:m_x2]

    patch_bgr = cv2.resize(canvas_bgr, (patch_size, patch_size), interpolation=cv2.INTER_CUBIC)
    vis_mask = cv2.resize(canvas_mask, (patch_size, patch_size), interpolation=cv2.INTER_NEAREST)

    circle_mask = np.zeros((patch_size, patch_size), dtype=np.uint8)
    cv2.circle(
        circle_mask,
        (patch_size // 2, patch_size // 2),
        int(patch_size * 0.47),
        255,
        thickness=cv2.FILLED,
    )
    mask = cv2.bitwise_and(vis_mask, circle_mask)

    # 겹침 경계의 인접 동전 색 번짐을 막기 위해 가림이 있는 동전은 가시 마스크를 살짝 침식
    if cand.occlusion_ratio >= 0.12:
        eroded = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        if np.count_nonzero(eroded) >= 200:
            mask = eroded

    if np.count_nonzero(mask) < 50:
        mask = circle_mask
    return patch_bgr, mask


def _compute_polar_edge_descriptor(
    patch_bgr: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """조명 방향에 불변인 극좌표 에지 크기 맵(코어 0.08R~0.80R)과 가시 마스크를 반환한다."""
    gray = preprocess_gray_for_features(patch_bgr, mask).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    # 약간의 가우시안 블러로 2~4px 중심 오차나 미세 타원 변형에도 정합을 유지
    mag = cv2.GaussianBlur(mag, (7, 7), 2.0)

    center = (PATCH_SIZE / 2.0, PATCH_SIZE / 2.0)
    pol = cv2.warpPolar(mag, (_POLAR_N_R, _POLAR_N_T), center, PATCH_SIZE * 0.46, cv2.WARP_POLAR_LINEAR)
    pol_m = cv2.warpPolar(
        (mask > 0).astype(np.float32),
        (_POLAR_N_R, _POLAR_N_T),
        center,
        PATCH_SIZE * 0.46,
        cv2.WARP_POLAR_LINEAR,
    )

    # 공용 외곽 테두리(0.80R~1.0R) 제외, 고유 숫자·도안 코어(0.08R~0.80R)만 사용
    r0 = int(_POLAR_N_R * 0.08)
    r1 = int(_POLAR_N_R * 0.80)
    pol = pol[:, r0:r1]
    pol_m = (pol_m[:, r0:r1] > 0.5).astype(np.float32)

    vis = pol_m > 0.5
    if int(np.count_nonzero(vis)) > 20:
        mean = float(pol[vis].mean())
        std = float(pol[vis].std()) + 1e-5
        pol = np.where(vis, (pol - mean) / std, 0.0).astype(np.float32)
    else:
        pol = np.zeros_like(pol, dtype=np.float32)

    return pol, pol_m


def _get_polar_ref_cache(reference_bank: Sequence[CoinReference]) -> list[_PolarRefCacheEntry]:
    """레퍼런스 뱅크의 극좌표 FFT 스펙트럼을 메모리 캐시해 재사용한다."""
    cache_key = id(reference_bank)
    cached = _POLAR_CACHE.get(cache_key)
    if cached is not None and len(cached) == len(reference_bank):
        return cached

    entries: list[_PolarRefCacheEntry] = []
    for ref in reference_bank:
        ref_p, _ = _compute_polar_edge_descriptor(ref.patch_bgr, ref.mask)
        fft_conj = np.conj(np.fft.rfft(ref_p, axis=0))
        fft_sq_conj = np.conj(np.fft.rfft(ref_p * ref_p, axis=0))
        entries.append(
            _PolarRefCacheEntry(
                denomination=ref.denomination,
                spec_variant=ref.spec_variant,
                side=ref.side,
                fft_conj=fft_conj,
                fft_sq_conj=fft_sq_conj,
            )
        )
    if len(_POLAR_CACHE) > 4:
        _POLAR_CACHE.clear()
    _POLAR_CACHE[cache_key] = entries
    return entries


def _compute_polar_ncc_probs(
    patch_bgr: np.ndarray,
    mask: np.ndarray,
    polar_refs: Sequence[_PolarRefCacheEntry],
    allowed_keys: set[tuple[int, str]] | None = None,
) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], str], float]:
    """마스크드 극좌표 에지 FFT 교차상관으로 5개 클래스별 확률과 앞/뒷면을 산출한다."""
    cand_p, cand_m = _compute_polar_edge_descriptor(patch_bgr, mask)
    cand_e = float(np.sum(cand_p * cand_p))
    if cand_e < 1e-4:
        uniform = {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}
        return uniform, {key: "unknown" for key in SPEC_CLASSES}, 0.0

    fc = np.fft.rfft(cand_p, axis=0)
    fm = np.fft.rfft(cand_m, axis=0)
    n_t = cand_p.shape[0]

    scores_per_class: dict[tuple[int, str], list[tuple[float, str]]] = {
        key: [] for key in SPEC_CLASSES
    }
    for entry in polar_refs:
        key = (entry.denomination, entry.spec_variant)
        if key not in scores_per_class:
            continue
        if allowed_keys is not None and key not in allowed_keys:
            continue
        cc = np.fft.irfft(fc * entry.fft_conj, n=n_t, axis=0).sum(axis=1)
        ref_e = np.maximum(1e-5, np.fft.irfft(fm * entry.fft_sq_conj, n=n_t, axis=0).sum(axis=1))
        ncc = cc / np.sqrt(cand_e * ref_e)
        best_ncc = float(np.clip(ncc.max(), 0.0, 1.0))
        scores_per_class[key].append((best_ncc, entry.side))

    raw_best: dict[tuple[int, str], float] = {}
    best_side: dict[tuple[int, str], str] = {}
    for key, entries in scores_per_class.items():
        if not entries:
            raw_best[key] = 0.0
            best_side[key] = "unknown"
            continue
        entries.sort(key=lambda item: item[0], reverse=True)
        top1, side1 = entries[0]
        top2 = entries[1][0] if len(entries) > 1 else top1 * 0.85
        raw_best[key] = 0.70 * top1 + 0.30 * top2
        best_side[key] = side1

    active_vals = [raw_best[k] for k in SPEC_CLASSES if (allowed_keys is None or k in allowed_keys)]
    max_raw = max(active_vals) if active_vals else 0.0
    if max_raw <= 0.05:
        uniform = {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}
        return uniform, best_side, 0.0

    # 온도 조절 softmax (NCC 0.05 차이가 유의미한 확률 차이로 반영되도록 온도 0.055 사용)
    vals = np.array(
        [raw_best[key] if (allowed_keys is None or key in allowed_keys) else -1.0 for key in SPEC_CLASSES],
        dtype=np.float64,
    )
    shifted = (vals - vals.max()) / 0.055
    exps = np.where(vals >= 0.0, np.exp(shifted), 1e-6)
    probs_arr = exps / exps.sum()
    probs = {key: float(p) for key, p in zip(SPEC_CLASSES, probs_arr)}
    return probs, best_side, float(max_raw)


def _classify_color_family(
    patch_bgr: np.ndarray,
    mask: np.ndarray,
) -> tuple[str, dict[tuple[int, str], float]]:
    """가시 마스크 내부 중앙값 Lab 색상과 a/b Hue 비율로 구리(신형10원)·황동(구형10원)·은색을 분리한다."""
    lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0]
    if pixels.size == 0:
        return "silver", {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}

    l_vals = pixels[:, 0]
    lo, hi = np.percentile(l_vals, [12, 88])
    mid_pixels = pixels[(l_vals >= lo) & (l_vals <= hi)]
    use_pixels = mid_pixels if mid_pixels.shape[0] >= 40 else pixels

    a_med = float(np.median(use_pixels[:, 1]))
    b_med = float(np.median(use_pixels[:, 2]))
    da = a_med - 128.0
    db = b_med - 128.0
    chroma = float(np.hypot(da, db))
    red_to_yellow = da / max(1.0, db) if db > 0.0 else (2.0 if da > 0 else 0.0)

    # 1) 적갈색 구리 (신형 10원 18.00mm): 붉은기(da)가 뚜렷하고 노란기 대비 비율(da/db >= 0.52)이 높음
    if da >= 9.5 and db >= 7.5 and red_to_yellow >= 0.52:
        return "copper", {
            (10, "new"): 0.992,
            (10, "old"): 0.002,
            (50, "standard"): 0.002,
            (100, "standard"): 0.002,
            (500, "standard"): 0.002,
        }

    # 2) 황동색 금빛 (구형 10원 22.86mm): 노란기(db)가 강하고 붉은기 비율은 낮음(da/db < 0.52)
    if db >= 14.0 and chroma >= 14.5 and red_to_yellow < 0.52:
        return "brass", {
            (10, "new"): 0.002,
            (10, "old"): 0.974,
            (50, "standard"): 0.012,
            (100, "standard"): 0.006,
            (500, "standard"): 0.006,
        }

    # 3) 약간 따뜻한 은백색 (50원 양백 또는 조명 탄 은화)
    if db >= 9.5 and da < 5.5:
        return "silver", {
            (10, "new"): 0.001,
            (10, "old"): 0.080,
            (50, "standard"): 0.340,
            (100, "standard"): 0.290,
            (500, "standard"): 0.289,
        }

    # 4) 순은백색 (50·100·500원 전용)
    return "silver", {
        (10, "new"): 0.001,
        (10, "old"): 0.003,
        (50, "standard"): 0.332,
        (100, "standard"): 0.332,
        (500, "standard"): 0.332,
    }


def _score_sift_match_centered(
    cand_kp: Sequence[cv2.KeyPoint],
    cand_desc: np.ndarray,
    ref: CoinReference,
    matcher: cv2.BFMatcher,
) -> float:
    """동전 중심 정렬 제약(중심 이동 ≤ 38px, 스케일 0.78~1.28)을 건 SIFT RANSAC 정합 점수."""
    if cand_desc.shape[0] < 4 or ref.descriptors.shape[0] < 4:
        return 0.0

    knn = matcher.knnMatch(cand_desc, ref.descriptors, k=2)
    good: list[cv2.DMatch] = []
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < 0.75 * n.distance:
            good.append(m)

    if len(good) < 4:
        return float(len(good)) * 0.15

    src_pts = np.float32([cand_kp[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([ref.keypoints[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, mask = cv2.estimateAffinePartial2D(
        src_pts,
        dst_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=10.0,
        maxIters=500,
    )
    if matrix is None or mask is None:
        return float(len(good)) * 0.10

    scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
    if not (0.78 <= scale <= 1.28):
        return 0.0

    # 동전 중심(128, 128)이 변환 후에도 중심 부근에 머물러야 유효한 동전 정합으로 인정
    half = PATCH_SIZE * 0.5
    tx = matrix[0, 0] * half + matrix[0, 1] * half + matrix[0, 2]
    ty = matrix[1, 0] * half + matrix[1, 1] * half + matrix[1, 2]
    if float(np.hypot(tx - half, ty - half)) > PATCH_SIZE * 0.16:
        return 0.0

    inliers = int(mask.ravel().sum())
    return float(inliers) * 1.8 + float(len(good)) * 0.20


def _compute_sift_class_probs(
    cand_kp: Sequence[cv2.KeyPoint],
    cand_desc: np.ndarray,
    reference_bank: Sequence[CoinReference],
    matcher: cv2.BFMatcher,
    allowed_keys: set[tuple[int, str]] | None = None,
) -> tuple[dict[tuple[int, str], float], dict[tuple[int, str], str], float]:
    """중심 제약 SIFT 정합 점수를 5개 클래스별 확률로 변환한다."""
    scores_per_class: dict[tuple[int, str], list[tuple[float, str]]] = {
        key: [] for key in SPEC_CLASSES
    }
    for ref in reference_bank:
        key = (ref.denomination, ref.spec_variant)
        if key not in scores_per_class:
            continue
        if allowed_keys is not None and key not in allowed_keys:
            continue
        sc = _score_sift_match_centered(cand_kp, cand_desc, ref, matcher)
        scores_per_class[key].append((sc, ref.side))

    raw_best: dict[tuple[int, str], float] = {}
    best_side: dict[tuple[int, str], str] = {}
    for key, entries in scores_per_class.items():
        if not entries:
            raw_best[key] = 0.0
            best_side[key] = "unknown"
            continue
        entries.sort(key=lambda item: item[0], reverse=True)
        top1, side1 = entries[0]
        top2 = entries[1][0] if len(entries) > 1 else top1 * 0.5
        raw_best[key] = top1 + 0.30 * top2
        best_side[key] = side1 if top1 > 0.0 else "unknown"

    max_raw = max(raw_best.values()) if raw_best else 0.0
    if max_raw < 3.0:
        uniform = {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}
        return uniform, best_side, 0.0

    vals = np.array([raw_best[key] for key in SPEC_CLASSES], dtype=np.float64)
    temp = max(3.0, max_raw * 0.25)
    shifted = (vals - vals.max()) / temp
    exps = np.exp(shifted)
    probs_arr = exps / exps.sum()
    return {key: float(p) for key, p in zip(SPEC_CLASSES, probs_arr)}, best_side, float(max_raw)


def _detect_perspective_slope(candidates: Sequence[CoinCandidate]) -> float:
    """세로 위치(`cy`)와 동전 반지름의 양의 상관계수로 비스듬한 원근 촬영 여부를 판단한다."""
    if len(candidates) < 6:
        return 0.0
    ys = np.array([c.cy for c in candidates], dtype=np.float64)
    rs = np.array([c.radius for c in candidates], dtype=np.float64)
    if ys.std() < 1e-3 or rs.std() < 1e-3:
        return 0.0
    return max(0.0, float(np.corrcoef(ys, rs)[0, 1]))


def _estimate_scale_model(
    candidates: Sequence[CoinCandidate],
    prelim_probs: Sequence[dict[tuple[int, str], float]],
    visual_strengths: Sequence[float],
    color_families: Sequence[str],
    perspective_corr: float,
) -> tuple[float, float] | None:
    """고신뢰 앵커 동전들로부터 물리 스케일 모델 `px_per_mm(y) = slope * y + intercept`를 추정한다.

    - 정면 촬영(`perspective_corr < 0.35`): `slope = 0.0`, `intercept = 가중 중앙값` (평면 일정 스케일)
    - 비스듬한 원근 촬영(`perspective_corr >= 0.35`): 핀홀 카메라 기하에 따라 세로 위치 `y`에
      선형 비례하는 스케일(`slope >= 0`)을 가중 최소제곱으로 추정해 원근 왜곡을 보정한다.
    """
    if len(candidates) < 2:
        return None

    votes: list[tuple[float, float, float]] = []  # (cy, px_per_mm, weight)
    for cand, probs, v_strength, color_fam in zip(
        candidates, prelim_probs, visual_strengths, color_families
    ):
        vis_factor = max(0.35, 1.0 - cand.occlusion_ratio)
        best_key = max(probs, key=probs.get)
        best_p = probs[best_key]

        weight = 0.0
        if color_fam == "copper":
            best_key = (10, "new")
            weight = 3.2 * vis_factor
        elif color_fam == "brass":
            best_key = (10, "old")
            weight = 3.2 * vis_factor
        elif best_p >= 0.45 and v_strength >= 0.22:
            weight = min(3.5, v_strength * 5.0) * best_p * vis_factor

        if weight > 0.0:
            diameter_mm = DIAMETER_MM_BY_KEY[best_key]
            px_per_mm = (2.0 * cand.radius) / diameter_mm
            votes.append((cand.cy, px_per_mm, weight))

    if not votes:
        return None

    # 기본 평면 가중 중앙값
    sorted_s = sorted(votes, key=lambda item: item[1])
    total_w = sum(w for _, _, w in sorted_s)
    acc = 0.0
    median_scale = sorted_s[-1][1]
    for _, s_val, w in sorted_s:
        acc += w
        if acc >= total_w * 0.50:
            median_scale = s_val
            break

    # 비스듬한 원근 촬영이고 앵커가 충분하면 선형 원근 스케일 적합
    if perspective_corr >= 0.35 and len(votes) >= 5:
        ys = np.array([v[0] for v in votes], dtype=np.float64)
        ss = np.array([v[1] for v in votes], dtype=np.float64)
        ws = np.array([v[2] for v in votes], dtype=np.float64)
        # 아웃라이어(중앙값 대비 ±28% 초과) 제외 후 가중 선형 회귀
        inlier = np.abs(ss - median_scale) <= median_scale * 0.28
        if int(np.count_nonzero(inlier)) >= 4 and ys[inlier].std() > 20.0:
            yi, si, wi = ys[inlier], ss[inlier], ws[inlier]
            w_sum = wi.sum()
            y_bar = (wi * yi).sum() / w_sum
            s_bar = (wi * si).sum() / w_sum
            denom = (wi * (yi - y_bar) ** 2).sum()
            if denom > 1e-6:
                slope = float((wi * (yi - y_bar) * (si - s_bar)).sum() / denom)
                # 물리적으로 아래쪽(y가 클수록) 동전이 카메라에 가까우므로 slope >= 0
                slope = max(0.0, min(slope, median_scale * 0.0012))
                intercept = float(s_bar - slope * y_bar)
                return slope, intercept

    return 0.0, float(median_scale)


def _eval_scale_at_y(scale_model: tuple[float, float] | None, cy: float) -> float | None:
    if scale_model is None:
        return None
    slope, intercept = scale_model
    val = slope * cy + intercept
    return val if val > 0.1 else None


def _size_class_probs(
    radius_px: float,
    px_per_mm: float | None,
    sigma_mm: float = 1.05,
) -> dict[tuple[int, str], float]:
    """전역 스케일(px/mm) 기준으로 한국은행 공식 지름 규격과의 가우시안 우도를 계산한다."""
    if px_per_mm is None or px_per_mm <= 0.0:
        return {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}

    est_mm = (2.0 * radius_px) / px_per_mm
    raw = {
        key: float(np.exp(-0.5 * ((est_mm - DIAMETER_MM_BY_KEY[key]) / sigma_mm) ** 2))
        for key in SPEC_CLASSES
    }
    total = sum(raw.values())
    if total <= 1e-12:
        return {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}
    return {key: val / total for key, val in raw.items()}


def classify_coins(
    img_bgr: np.ndarray,
    candidates: Sequence[CoinCandidate],
    reference_bank: Sequence[CoinReference],
) -> list[ClassifiedCoin]:
    """검출된 동전 후보를 색상 + 마스크드 극좌표 에지 NCC + 중심 제약 SIFT + 규격 지름으로 분류한다."""
    if not candidates:
        return []

    polar_refs = _get_polar_ref_cache(reference_bank)
    sift = create_sift_extractor()
    matcher = cv2.BFMatcher(cv2.NORM_L2)

    color_families: list[str] = []
    color_probs_list: list[dict[tuple[int, str], float]] = []
    visual_probs_list: list[dict[tuple[int, str], float]] = []
    visual_sides_list: list[dict[tuple[int, str], str]] = []
    visual_strengths: list[float] = []
    prelim_probs_list: list[dict[tuple[int, str], float]] = []

    for cand in candidates:
        patch_bgr, mask = _extract_candidate_patch(img_bgr, cand)
        color_fam, c_probs = _classify_color_family(patch_bgr, mask)

        if color_fam == "copper":
            allowed = {(10, "new")}
        elif color_fam == "brass":
            allowed = {(10, "old")}
        else:
            allowed = {(50, "standard"), (100, "standard"), (500, "standard")}

        # 1) 마스크드 극좌표 에지 FFT 상관 (빠르고 회전·조명·부분가림에 강함)
        p_probs, p_sides, p_strength = _compute_polar_ncc_probs(
            patch_bgr, mask, polar_refs, allowed_keys=allowed
        )

        # 2) 중심 제약 SIFT 보조 매칭 (구리/황동은 이미 색상 확정이라 은백색·불확실 후보 위주로 가동)
        if color_fam == "silver":
            feat_mask = np.zeros_like(mask)
            cv2.circle(
                feat_mask,
                (PATCH_SIZE // 2, PATCH_SIZE // 2),
                int(PATCH_SIZE * 0.44),
                255,
                thickness=cv2.FILLED,
            )
            feat_mask = cv2.bitwise_and(feat_mask, mask)
            gray_enh = preprocess_gray_for_features(patch_bgr, mask)
            cand_kp, cand_desc = sift.detectAndCompute(gray_enh, feat_mask)
            if cand_desc is None:
                cand_desc = np.empty((0, 128), dtype=np.float32)
            s_probs, s_sides, s_strength = _compute_sift_class_probs(
                cand_kp, cand_desc.astype(np.float32), reference_bank, matcher, allowed_keys=allowed
            )
        else:
            s_probs = {key: 1.0 / len(SPEC_CLASSES) for key in SPEC_CLASSES}
            s_sides = p_sides
            s_strength = 0.0

        # 극좌표 NCC(주) + 중심 제약 SIFT(보조) 결합
        v_probs: dict[tuple[int, str], float] = {}
        sift_weight = 0.85 if s_strength >= 8.0 else (0.45 if s_strength >= 3.5 else 0.0)
        for key in SPEC_CLASSES:
            v_probs[key] = (max(p_probs[key], 1e-4) ** 1.15) * (max(s_probs[key], 1e-4) ** sift_weight)
        v_sum = sum(v_probs.values()) or 1.0
        v_probs = {k: v / v_sum for k, v in v_probs.items()}

        best_sides = s_sides if s_strength >= 10.0 else p_sides
        v_strength = max(p_strength, min(0.85, s_strength / 25.0))

        prelim: dict[tuple[int, str], float] = {}
        for key in SPEC_CLASSES:
            prelim[key] = (max(c_probs[key], 1e-4) ** 1.2) * (max(v_probs[key], 1e-4) ** 1.1)
        p_sum = sum(prelim.values()) or 1.0
        prelim = {k: v / p_sum for k, v in prelim.items()}

        color_families.append(color_fam)
        color_probs_list.append(c_probs)
        visual_probs_list.append(v_probs)
        visual_sides_list.append(best_sides)
        visual_strengths.append(v_strength)
        prelim_probs_list.append(prelim)

    # 2차 패스: 물리 스케일 모델 `px_per_mm(y)` 추정 및 장면 특성 반영
    radii_arr = np.array([c.radius for c in candidates], dtype=np.float64)
    radius_cv = float(radii_arr.std() / max(1.0, radii_arr.mean())) if len(candidates) >= 4 else 1.0
    is_uniform_size_grid = len(candidates) >= 8 and radius_cv < 0.045
    perspective_corr = _detect_perspective_slope(candidates)

    scale_model = _estimate_scale_model(
        candidates, prelim_probs_list, visual_strengths, color_families, perspective_corr
    )

    if is_uniform_size_grid:
        sigma_mm = 0.65
        base_size_w = 1.90
    elif perspective_corr >= 0.35:
        # 선형 원근 스케일 보정을 적용하므로 표준 지름 오차와 균형 가중치 사용
        sigma_mm = 1.20
        base_size_w = 1.15
    else:
        sigma_mm = 1.05
        base_size_w = 1.20

    results: list[ClassifiedCoin] = []
    for cand, color_fam, c_probs, v_probs, v_sides, v_strength in zip(
        candidates,
        color_families,
        color_probs_list,
        visual_probs_list,
        visual_sides_list,
        visual_strengths,
    ):
        local_px_per_mm = _eval_scale_at_y(scale_model, cand.cy)
        size_probs = _size_class_probs(cand.radius, local_px_per_mm, sigma_mm=sigma_mm)
        vis_w = 1.30 if v_strength >= 0.30 else 0.90
        size_w = base_size_w if local_px_per_mm is not None else 0.0
        color_w = 1.40

        combined: dict[tuple[int, str], float] = {}
        for key in SPEC_CLASSES:
            p = (
                (max(c_probs[key], 1e-4) ** color_w)
                * (max(v_probs[key], 1e-4) ** vis_w)
                * (max(size_probs[key], 1e-4) ** size_w)
            )
            combined[key] = float(p)

        total_p = sum(combined.values()) or 1.0
        combined = {k: v / total_p for k, v in combined.items()}

        best_key = max(combined, key=combined.get)
        best_denom, best_variant = best_key
        best_conf = combined[best_key]

        denom_scores: dict[str, float] = {}
        for denom in SUPPORTED_DENOMINATIONS:
            denom_scores[f"{denom}원"] = round(
                sum(val for (d, _), val in combined.items() if d == denom), 4
            )

        results.append(
            ClassifiedCoin(
                candidate=cand,
                denomination=best_denom,
                spec_variant=best_variant,
                side=v_sides.get(best_key, "unknown"),
                confidence=round(float(best_conf), 4),
                color_family=color_fam,
                needs_review=best_conf < LOW_CONFIDENCE_THRESHOLD,
                class_scores=denom_scores,
            )
        )

    return results
