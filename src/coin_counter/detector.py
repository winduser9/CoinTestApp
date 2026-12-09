"""동전 전처리 및 후보 검출 모듈 (5단계 2차: 비겹침 + 밀집 접촉 + 겹침·적층 고도화).

파이프라인 구성:
1. 하단 스톡 배너(단색 컬러 바 / 구분선 아래 흰색 띠) 자동 제외
2. Lab 색공간 기반 전경 마스크 생성 (배경색 내부 빈 공간 보존)
3. 2단계 하이브리드 원호/접촉 동전 검출:
   - 1차(앵커): 고신뢰 `HOUGH_GRADIENT_ALT` + 단일/접촉 거리변환(Distance Transform) 피크 결합
   - 2차(부분 가림 복원): 한국은행 규격 비율(18.0~26.5mm)로 도출된 반지름 대역 내에서
     부분 원호 후보를 탐색하고, 전경 점유율 + 방사형 기울기 테두리 지지도로 엄격 검증
4. Z-순서(앞/뒤 겹침 깊이) 판정:
   - 두 겹친 동전의 교차 영역에서 어느 동전의 테두리 원호가 상대방 내부를 가로지르는지 비교
   - 위쪽 동전 영역을 아래쪽 동전의 `visible_mask`에서 제외해 가려진 동전의 순수 가시 영역만 보존
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class CoinCandidate:
    """검출된 개별 동전 후보 영역의 기하 정보 및 가시 마스크."""

    candidate_id: int
    cx: float
    cy: float
    radius: float
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    visible_mask: np.ndarray         # bbox 크기의 uint8 마스크 (0 또는 255)
    occlusion_ratio: float = 0.0     # 가림 비율 추정치 (0.0=완전 가시)
    axes: tuple[float, float] = (0.0, 0.0)  # (major_r, minor_r)
    angle_deg: float = 0.0
    rim_support: float = 0.0         # 방사형 기울기 테두리 지지도 (0.0~1.0)


@dataclass
class _RawCircle:
    """내부 후처리(NMS·Z-정렬) 전 단계의 원 후보."""

    cx: float
    cy: float
    radius: float
    rim_support: float
    fg_ratio: float
    score: float
    is_anchor: bool
    region_mask: np.ndarray | None = None


def detect_footer_crop_y(img_bgr: np.ndarray) -> int:
    """하단 스톡 배너(단색 컬러 바 또는 구분선 아래 저작권 텍스트 띠)의 시작 y좌표를 찾는다."""
    h, w = img_bgr.shape[:2]
    if h < 120 or w < 120:
        return h

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    # 1) 하단 컬러 배너(예: dreamstime 파란 바 + 내부 흰 글씨) 탐지
    # 맨 아래 3행의 대표 색상을 배너 기준색으로 삼아 위로 올라가며 연속 구간을 찾는다.
    max_banner_h = int(h * 0.16)
    bottom_sample_bgr = img_bgr[h - 3 : h, :].reshape(-1, 3)
    bottom_sample_sat = hsv[h - 3 : h, :, 1].reshape(-1)
    if float(np.mean(bottom_sample_sat > 55)) > 0.70:
        banner_bgr = np.median(bottom_sample_bgr, axis=0).astype(np.float32)
        solid_y = h
        for y in range(h - 1, h - max_banner_h - 1, -1):
            row_bgr = img_bgr[y].astype(np.float32)
            # 텍스트가 있는 행이라도 폭의 55% 이상이 배너 기준색과 일치하면 배너로 간주
            match_ratio = float(np.mean(np.linalg.norm(row_bgr - banner_bgr, axis=1) < 35.0))
            if match_ratio >= 0.55:
                solid_y = y
            else:
                break
        if h - solid_y >= max(10, int(h * 0.025)):
            return solid_y

    # 2) 하단 흰색 배너 + 구분선 텍스트 띠 (예: shutterstock)
    search_top = int(h * 0.84)
    row_means = gray[search_top:h].mean(axis=1)
    row_stds = gray[search_top:h].std(axis=1)
    row_diff = np.abs(np.diff(gray[search_top:h].astype(np.float32), axis=0))
    uniform_step_ratio = np.mean(row_diff > 10.0, axis=1)

    for offset in range(len(uniform_step_ratio)):
        y = search_top + offset + 1
        if h - y < max(12, int(h * 0.04)):
            break
        if uniform_step_ratio[offset] > 0.85:
            below_strip = gray[y:h]
            white_ratio = float(np.mean(below_strip > 245))
            if white_ratio > 0.80 and row_means[offset] < 245 and row_stds[offset] < 25:
                return y

    return h


def estimate_background_lab(img_bgr: np.ndarray) -> np.ndarray:
    """이미지 외곽 4개 테두리 픽셀에서 배경의 대표 Lab 색상을 추정한다."""
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    margin = max(3, min(h, w) // 50)
    border_pixels = np.concatenate(
        [
            lab[:margin, :, :].reshape(-1, 3),
            lab[h - margin :, :, :].reshape(-1, 3),
            lab[:, :margin, :].reshape(-1, 3),
            lab[:, w - margin :, :].reshape(-1, 3),
        ],
        axis=0,
    )
    return np.median(border_pixels, axis=0).astype(np.float32)


def extract_foreground_mask(img_bgr: np.ndarray) -> np.ndarray:
    """Lab 색차 + 에지 밀도를 결합해 동전 전경 마스크(uint8 0/255)를 생성한다.

    배경색과 동일한 내부 구멍(예: 9x9 격자 사이 흰 마름모, 집 모양 내부 흰 공간)은
    채우지 않고 유지해 접촉 동전 분리를 돕는다.
    """
    h, w = img_bgr.shape[:2]
    bg_lab = estimate_background_lab(img_bgr)
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    delta_e = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)

    fg = (delta_e >= 15.0).astype(np.uint8) * 255
    k_edge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    edge_band = cv2.dilate(edges, k_edge, iterations=1)
    fg = cv2.bitwise_or(fg, cv2.bitwise_and(edge_band, (delta_e >= 6.0).astype(np.uint8) * 255))

    k_small = max(3, (min(h, w) // 180) | 1)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_small, k_small))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel_open)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel_open)

    # 내부 구멍 검사: 배경색이 아니거나 아주 미세한 반사광 구멍만 채운다.
    contours, hierarchy = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    filled = fg.copy()
    tiny_hole_area = h * w * 0.00035
    max_glint_area = h * w * 0.004
    keep_open_holes: list[np.ndarray] = []

    if hierarchy is not None:
        for idx, cnt in enumerate(contours):
            parent_idx = hierarchy[0][idx][3]
            if parent_idx < 0:
                continue
            area = cv2.contourArea(cnt)
            if area <= tiny_hole_area:
                cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
                continue
            if area <= max_glint_area:
                # 구멍 내부 평균 색차가 배경과 다르면 금속 반사광 → 채움, 배경색이면 빈 틈 → 유지
                bx, by, bw, bh = cv2.boundingRect(cnt)
                sub_mask = np.zeros((bh, bw), dtype=np.uint8)
                shifted = cnt - np.array([[[bx, by]]])
                cv2.drawContours(sub_mask, [shifted], -1, 255, thickness=cv2.FILLED)
                sub_de = delta_e[by : by + bh, bx : bx + bw]
                mean_de = float(sub_de[sub_mask > 0].mean()) if np.any(sub_mask > 0) else 0.0
                if mean_de >= 10.0:
                    cv2.drawContours(filled, [cnt], -1, 255, thickness=cv2.FILLED)
                else:
                    keep_open_holes.append(cnt)
            else:
                keep_open_holes.append(cnt)

    # 작은 잡음 덩어리 제거
    ext_contours, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cleaned = np.zeros_like(filled)
    min_area = max(120.0, h * w * 0.0005)
    for cnt in ext_contours:
        if cv2.contourArea(cnt) >= min_area:
            cv2.drawContours(cleaned, [cnt], -1, 255, thickness=cv2.FILLED)

    # 보존해야 할 배경색 내부 구멍 복원
    for cnt in keep_open_holes:
        cv2.drawContours(cleaned, [cnt], -1, 0, thickness=cv2.FILLED)

    fg = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel_open)
    return fg


def _compute_gradient_maps(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """방사형 기울기 테두리 지지도 계산용 Scharr 기울기 맵(gx, gy, mag, 적응 임계값)을 생성한다."""
    blur = cv2.GaussianBlur(gray, (5, 5), 1.0)
    gx = cv2.Scharr(blur, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(blur, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    nonzero = mag[mag > 1.0]
    mag_thresh = float(np.percentile(nonzero, 55)) if nonzero.size > 100 else 35.0
    mag_thresh = max(25.0, min(140.0, mag_thresh))
    return gx, gy, mag, mag_thresh


def _sample_rim_support(
    cx: float,
    cy: float,
    radius: float,
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    mag_thresh: float,
    *,
    num_samples: int = 72,
    mask_filter: np.ndarray | None = None,
) -> tuple[float, float]:
    """원둘레를 따라 방사형 기울기가 정렬된 비율(rim_support)과 최대 연속 원호 비율을 계산한다."""
    h, w = mag.shape
    angles = np.linspace(0.0, 2.0 * np.pi, num_samples, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    # 반지름에 비례한 좁은 대역(±2~4px)에서 가장 강한 방사형 정렬도를 샘플링(타원·미세 오차 허용)
    step = max(1.0, min(2.2, radius * 0.018))
    dr_offsets = (-2.0 * step, -step, 0.0, step, 2.0 * step)
    best_align = np.zeros(num_samples, dtype=np.float32)
    valid = np.ones(num_samples, dtype=bool)

    for dr in dr_offsets:
        r_probe = radius + dr
        if r_probe <= 2.0:
            continue
        xs = np.round(cx + r_probe * cos_a).astype(np.int32)
        ys = np.round(cy + r_probe * sin_a).astype(np.int32)
        in_bounds = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        if dr == 0.0:
            valid &= in_bounds
            if mask_filter is not None:
                in_idx = np.where(in_bounds)[0]
                if in_idx.size > 0:
                    valid[in_idx] &= mask_filter[ys[in_idx], xs[in_idx]] > 0

        idx = np.where(in_bounds)[0]
        if idx.size == 0:
            continue
        m_val = mag[ys[idx], xs[idx]]
        gx_val = gx[ys[idx], xs[idx]]
        gy_val = gy[ys[idx], xs[idx]]
        # |cos(theta_grad - theta_radial)| : 방사형 방향과 ±37도 이내(|cos| >= 0.78, 약한 타원 포함)
        radial_cos = np.abs(gx_val * cos_a[idx] + gy_val * sin_a[idx]) / (m_val + 1e-6)
        strong = (m_val >= mag_thresh) & (radial_cos >= 0.78)
        score = np.where(strong, radial_cos, 0.0)
        best_align[idx] = np.maximum(best_align[idx], score)

    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return 0.0, 0.0

    hit = (best_align > 0.0) & valid
    support_ratio = float(np.count_nonzero(hit)) / float(valid_count)

    # 원형 wrap-around를 고려한 최대 연속 원호 길이 비율
    doubled = np.concatenate([hit, hit])
    max_run = 0
    cur_run = 0
    for flag in doubled:
        if flag:
            cur_run += 1
            if cur_run > max_run:
                max_run = cur_run
        else:
            cur_run = 0
    max_arc_ratio = min(1.0, float(max_run) / float(num_samples))
    return support_ratio, max_arc_ratio


def _circle_fg_occupancy(fg_mask: np.ndarray, cx: float, cy: float, radius: float) -> float:
    """원 내부 면적 중 전경 마스크(`fg_mask`)가 차지하는 비율(0.0~1.0)을 계산한다."""
    h, w = fg_mask.shape
    r_int = max(4, int(round(radius)))
    x1 = max(0, int(round(cx)) - r_int)
    y1 = max(0, int(round(cy)) - r_int)
    x2 = min(w, int(round(cx)) + r_int)
    y2 = min(h, int(round(cy)) + r_int)
    if x2 <= x1 or y2 <= y1:
        return 0.0

    local_fg = fg_mask[y1:y2, x1:x2]
    circle = np.zeros_like(local_fg)
    cv2.circle(circle, (int(round(cx)) - x1, int(round(cy)) - y1), r_int, 255, thickness=cv2.FILLED)
    c_area = int(np.count_nonzero(circle))
    if c_area == 0:
        return 0.0
    inter = int(np.count_nonzero(cv2.bitwise_and(local_fg, circle)))
    return inter / float(c_area)


def _split_touching_component(
    comp_mask: np.ndarray,
    min_radius: float,
) -> list[tuple[float, float, float, np.ndarray]]:
    """맞닿은 비겹침 동전 덩어리를 거리 변환(Distance Transform) 극댓값과 보로노이로 분리한다."""
    dist = cv2.distanceTransform(comp_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist < min_radius:
        return []

    peak_r = max(5, int(round(max(min_radius * 0.9, max_dist * 0.55))))
    dil_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (peak_r * 2 + 1, peak_r * 2 + 1))
    local_max = (dist == cv2.dilate(dist, dil_k)) & (dist >= max(min_radius, max_dist * 0.42))

    num_labels, _, _, centroids = cv2.connectedComponentsWithStats(local_max.astype(np.uint8))
    if num_labels <= 1:
        return []

    peaks: list[tuple[float, float, float]] = []
    for idx in range(1, num_labels):
        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        r = float(dist[int(round(cy)), int(round(cx))])
        peaks.append((cx, cy, r))

    if len(peaks) == 1:
        k_single = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        repaired = cv2.morphologyEx(comp_mask, cv2.MORPH_CLOSE, k_single)
        dist_rep = cv2.distanceTransform(repaired, cv2.DIST_L2, 5)
        _, max_val, _, max_loc = cv2.minMaxLoc(dist_rep)
        cx, cy, r = float(max_loc[0]), float(max_loc[1]), float(max_val)
        return [(cx, cy, r, repaired)]

    peaks.sort(key=lambda item: item[2], reverse=True)
    kept: list[tuple[float, float, float]] = []
    for cx, cy, r in peaks:
        if all(np.hypot(cx - kx, cy - ky) >= max(r, kr) * 0.85 for kx, ky, kr in kept):
            kept.append((cx, cy, r))

    if len(kept) == 1:
        cx, cy, r = kept[0]
        return [(cx, cy, r, comp_mask)]

    ys, xs = np.nonzero(comp_mask)
    if ys.size == 0:
        return []

    xs_f = xs.astype(np.float32)
    ys_f = ys.astype(np.float32)
    best_idx = np.zeros(ys.size, dtype=np.int32)
    best_norm_d2 = np.full(ys.size, np.inf, dtype=np.float32)

    for idx, (cx, cy, r) in enumerate(kept):
        inv_r2 = 1.0 / max(1.0, r * r)
        norm_d2 = ((xs_f - cx) ** 2 + (ys_f - cy) ** 2) * inv_r2
        better = norm_d2 < best_norm_d2
        best_norm_d2[better] = norm_d2[better]
        best_idx[better] = idx

    results: list[tuple[float, float, float, np.ndarray]] = []
    for idx, (cx, cy, r) in enumerate(kept):
        sel = best_idx == idx
        if int(np.count_nonzero(sel)) < np.pi * (min_radius**2) * 0.35:
            continue
        region_mask = np.zeros_like(comp_mask)
        region_mask[ys[sel], xs[sel]] = 255
        results.append((cx, cy, r, region_mask))
    return results


def _detect_hough_circles_in_pile(
    work_bgr: np.ndarray,
    fg_mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    mag_thresh: float,
    min_radius: float,
    max_radius: float,
) -> list[_RawCircle]:
    """겹침·적층·밀집 접촉 덩어리에서 멀티패스 원호 기반 동전 후보를 검출한다."""
    h, w = fg_mask.shape
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
    # CLAHE 보강 버전도 함께 사용해 그림자 아래 어두운 동전 원호를 포착
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    blur_enh = cv2.GaussianBlur(clahe.apply(gray), (5, 5), 1.2)

    r_min_i = max(12, int(round(min_radius)))
    r_max_i = max(r_min_i + 10, int(round(min(max_radius, min(h, w) * 0.42))))
    base_min_dist = max(18, int(round(min(h, w) / 22.0)))

    # Pass 1: 고신뢰 앵커 원 검출 (`HOUGH_GRADIENT_ALT` — 높은 perfectness 원에 가산점 부여)
    anchors: list[_RawCircle] = []
    for src_gray, p2, p2_bonus in ((blur, 0.80, 0.25), (blur, 0.70, 0.10), (blur_enh, 0.74, 0.0)):
        found = cv2.HoughCircles(
            src_gray,
            cv2.HOUGH_GRADIENT_ALT,
            dp=1.2,
            minDist=base_min_dist,
            param1=150,
            param2=p2,
            minRadius=r_min_i,
            maxRadius=r_max_i,
        )
        if found is None:
            continue
        for cx, cy, r in found[0]:
            cx_f, cy_f, r_f = float(cx), float(cy), float(r)
            fg_occ = _circle_fg_occupancy(fg_mask, cx_f, cy_f, r_f)
            if fg_occ < 0.68:
                continue
            rim_sup, max_arc = _sample_rim_support(cx_f, cy_f, r_f, gx, gy, mag, mag_thresh)
            if rim_sup < 0.30 or max_arc < 0.14:
                continue
            score = rim_sup * 1.4 + max_arc * 0.6 + fg_occ * 0.5 + p2_bonus
            anchors.append(
                _RawCircle(
                    cx=cx_f,
                    cy=cy_f,
                    radius=r_f,
                    rim_support=rim_sup,
                    fg_ratio=fg_occ,
                    score=score,
                    is_anchor=True,
                )
            )

    if not anchors:
        return []

    # 앵커 반지름 분포로부터 이 사진의 물리적 동전 반지름 대역 추정:
    # 1) 큰 고신뢰 원(실제 동전 외곽) 내부에 포함되는 작은 원(예: 숫자 '0' 내부 원)을 NMS 전에 먼저 제거
    non_nested_raw: list[_RawCircle] = []
    for cand in anchors:
        contained = any(
            (other is not cand)
            and (other.radius > cand.radius * 1.45)
            and (other.rim_support >= 0.40)
            and (np.hypot(cand.cx - other.cx, cand.cy - other.cy) + cand.radius <= other.radius * 1.08)
            for other in anchors
        )
        if not contained:
            non_nested_raw.append(cand)
    valid_anchors = non_nested_raw or anchors
    dedup_anchors = _nms_raw_circles(valid_anchors, center_ratio=0.58)
    if not dedup_anchors:
        return []

    # 2) 면적 가중(r^2 * score) 중앙값으로 대표 동전 반지름 산출 (내부 소형 잡음에 면역)
    weighted_pairs = sorted(
        [(c.radius, (c.radius ** 2) * c.score) for c in dedup_anchors],
        key=lambda item: item[0],
    )
    total_w = sum(w for _, w in weighted_pairs)
    acc_w = 0.0
    r_med = weighted_pairs[-1][0]
    for rad, w_val in weighted_pairs:
        acc_w += w_val
        if acc_w >= total_w * 0.50:
            r_med = rad
            break
    # 상위 면적가중 75% 지점
    acc_w = 0.0
    r_p75 = r_med
    for rad, w_val in weighted_pairs:
        acc_w += w_val
        if acc_w >= total_w * 0.75:
            r_p75 = rad
            break

    # 한국 동전 최대/최소 지름 비 = 26.50 / 18.00 = 1.472 (원근·적층 여유 포함)
    r_band_low = max(r_min_i, int(round(min(r_med * 0.64, r_p75 * 0.62))))
    r_band_high = min(r_max_i, int(round(max(r_med * 1.28, r_p75 * 1.20))))

    filtered_anchors = [
        c for c in dedup_anchors if r_band_low <= c.radius <= r_band_high
    ]
    if not filtered_anchors:
        filtered_anchors = dedup_anchors

    # Pass 2: 확정된 반지름 대역 `[r_band_low, r_band_high]` 안에서 부분 가림 동전 복원
    partials: list[_RawCircle] = []
    min_dist_p2 = max(14, int(round(r_band_low * 0.72)))

    # (a) 낮은 perfectness의 `HOUGH_GRADIENT_ALT`
    for src_gray, p2 in ((blur, 0.54), (blur_enh, 0.54)):
        found = cv2.HoughCircles(
            src_gray,
            cv2.HOUGH_GRADIENT_ALT,
            dp=1.2,
            minDist=min_dist_p2,
            param1=130,
            param2=p2,
            minRadius=r_band_low,
            maxRadius=r_band_high,
        )
        if found is None:
            continue
        for cx, cy, r in found[0]:
            partials.append(_RawCircle(float(cx), float(cy), float(r), 0.0, 0.0, 0.0, False))

    # (b) 비스듬한 촬영 각도(타원 변형) 대응: 세로 1.15배 보정 후 재검출
    stretch_y = 1.15
    stretched = cv2.resize(
        blur_enh, (w, int(round(h * stretch_y))), interpolation=cv2.INTER_LINEAR
    )
    found_st = cv2.HoughCircles(
        stretched,
        cv2.HOUGH_GRADIENT_ALT,
        dp=1.2,
        minDist=min_dist_p2,
        param1=130,
        param2=0.58,
        minRadius=r_band_low,
        maxRadius=int(round(r_band_high * stretch_y)),
    )
    if found_st is not None:
        for cx, cy, r in found_st[0]:
            partials.append(
                _RawCircle(float(cx), float(cy) / stretch_y, float(r) / np.sqrt(stretch_y), 0.0, 0.0, 0.0, False)
            )

    # (c) 전통 `HOUGH_GRADIENT`로 반지름 대역 내 심하게 가려진 원호 보강
    found_hg = cv2.HoughCircles(
        blur_enh,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_dist_p2,
        param1=120,
        param2=max(28, int(round(r_med * 0.48))),
        minRadius=r_band_low,
        maxRadius=r_band_high,
    )
    if found_hg is not None:
        for cx, cy, r in found_hg[0]:
            partials.append(_RawCircle(float(cx), float(cy), float(r), 0.0, 0.0, 0.0, False))

    # Pass 2 후보 엄격 검증: 앵커들이 아직 덮지 않은 영역에서 실제 방사형 원호 지지도 확인
    anchor_union = np.zeros_like(fg_mask)
    for anc in filtered_anchors:
        cv2.circle(
            anchor_union,
            (int(round(anc.cx)), int(round(anc.cy))),
            max(4, int(round(anc.radius * 0.92))),
            255,
            thickness=cv2.FILLED,
        )
    unoccluded_mask = cv2.bitwise_not(anchor_union)

    verified_partials: list[_RawCircle] = []
    for cand in partials:
        if not (r_band_low <= cand.radius <= r_band_high):
            continue
        fg_occ = _circle_fg_occupancy(fg_mask, cand.cx, cand.cy, cand.radius)
        if fg_occ < 0.72:
            continue

        if any(
            np.hypot(cand.cx - a.cx, cand.cy - a.cy) < max(cand.radius, a.radius) * 0.56
            for a in filtered_anchors
        ):
            continue

        full_sup, full_arc = _sample_rim_support(
            cand.cx, cand.cy, cand.radius, gx, gy, mag, mag_thresh
        )
        free_sup, free_arc = _sample_rim_support(
            cand.cx,
            cand.cy,
            cand.radius,
            gx,
            gy,
            mag,
            mag_thresh,
            mask_filter=unoccluded_mask,
        )
        # 앵커에 덮이지 않은 고유 가시 비율이 최소 26% 이상이고, 그 원호의 지지도와 연속성이 높아야 함
        free_area_ratio = _circle_fg_occupancy(
            cv2.bitwise_and(fg_mask, unoccluded_mask), cand.cx, cand.cy, cand.radius
        )
        if free_area_ratio < 0.26:
            continue
        if full_sup < 0.26 or free_sup < 0.38 or max(full_arc, free_arc) < 0.16:
            continue

        score = full_sup * 1.1 + free_sup * 0.8 + free_area_ratio * 0.5
        verified_partials.append(
            _RawCircle(
                cx=cand.cx,
                cy=cand.cy,
                radius=cand.radius,
                rim_support=full_sup,
                fg_ratio=fg_occ,
                score=score,
                is_anchor=False,
            )
        )

    combined = filtered_anchors + verified_partials
    return _nms_raw_circles(combined, center_ratio=0.56)


def _nms_raw_circles(circles: list[_RawCircle], center_ratio: float = 0.58) -> list[_RawCircle]:
    """중심 거리가 가까운 중복/동심원 후보를 억제한다.

    한국 동전은 외곽 테두리 바로 안쪽(~92% 반지름)에 구슬 링(beaded ring)이 있어
    동일 중심에 두 동심원이 함께 검출될 수 있다. 두 원 모두 강한 앵커(`rim_support >= 0.55`)이고
    중심이 거의 일치(`dist < 0.15 * r_big`)하면 실제 물리 지름에 해당하는 바깥 테두리를 우선 선택한다.
    """
    ordered = sorted(circles, key=lambda c: (1 if c.is_anchor else 0, c.score), reverse=True)
    kept: list[_RawCircle] = []
    for cand in ordered:
        duplicate = False
        for idx, prev in enumerate(kept):
            dist = float(np.hypot(cand.cx - prev.cx, cand.cy - prev.cy))
            # 동일 중심의 구슬 링(내부) vs 실제 외곽 테두리(외부): 바깥 테두리로 교체
            if (
                cand.is_anchor
                and prev.is_anchor
                and cand.radius > prev.radius
                and cand.radius <= prev.radius * 1.15
                and dist < cand.radius * 0.15
                and cand.rim_support >= 0.55
                and cand.fg_ratio >= 0.85
            ):
                kept[idx] = cand
                duplicate = True
                break
            if dist < max(cand.radius, prev.radius) * center_ratio:
                duplicate = True
                break
        if not duplicate:
            kept.append(cand)
    return kept


def _build_z_ordered_candidates(
    raw_circles: list[_RawCircle],
    fg_mask: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    mag: np.ndarray,
    mag_thresh: float,
) -> list[CoinCandidate]:
    """겹치는 동전 쌍의 위/아래(Z-순서)를 판정하고, 위쪽 동전을 뺀 순수 가시 마스크를 생성한다."""
    h, w = fg_mask.shape
    n = len(raw_circles)
    if n == 0:
        return []

    # 각 원이 상대방 원 내부를 가로지르는 테두리 강도로 위/아래 관계(above_sets) 판정
    # above_of[i] = i보다 위에 있는(i를 가리는) 동전 인덱스 집합
    above_of: list[set[int]] = [set() for _ in range(n)]

    for i in range(n):
        ci = raw_circles[i]
        for j in range(i + 1, n):
            cj = raw_circles[j]
            dist = float(np.hypot(ci.cx - cj.cx, ci.cy - cj.cy))
            # 겹치지 않거나 아주 미세한 테두리 접촉만 있으면 Z-차감 불필요
            if dist >= (ci.radius + cj.radius) * 0.94:
                continue

            # i의 테두리가 j의 원 내부를 가로지르는 지지 강도 vs j의 테두리가 i의 원 내부를 가로지르는 강도
            # 계산 효율을 위해 교차 영역 bbox 크기의 로컬 마스크 대신 해석적 거리 조건으로 36점 샘플링
            def _arc_cut_strength(cutter: _RawCircle, victim: _RawCircle) -> float:
                angles = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
                cos_a = np.cos(angles)
                sin_a = np.sin(angles)
                xs = cutter.cx + cutter.radius * cos_a
                ys = cutter.cy + cutter.radius * sin_a
                # victim 내부(반지름 95% 안쪽)에 들어오는 원호 점만 선택
                inside_v = ((xs - victim.cx) ** 2 + (ys - victim.cy) ** 2) < (victim.radius * 0.95) ** 2
                idx = np.where(inside_v)[0]
                if idx.size == 0:
                    return 0.0
                hits = 0.0
                for k in idx:
                    best = 0.0
                    for dr in (-2.0, -1.0, 0.0, 1.0, 2.0):
                        px = int(round(cutter.cx + (cutter.radius + dr) * cos_a[k]))
                        py = int(round(cutter.cy + (cutter.radius + dr) * sin_a[k]))
                        if 0 <= px < w and 0 <= py < h:
                            m_val = float(mag[py, px])
                            if m_val >= mag_thresh:
                                align = abs(
                                    float(gx[py, px]) * float(cos_a[k])
                                    + float(gy[py, px]) * float(sin_a[k])
                                ) / (m_val + 1e-6)
                                if align >= 0.82:
                                    best = max(best, align)
                    hits += best
                return hits / float(idx.size)

            cut_i_over_j = _arc_cut_strength(ci, cj)
            cut_j_over_i = _arc_cut_strength(cj, ci)

            if cut_i_over_j > cut_j_over_i + 0.05:
                above_of[j].add(i)
            elif cut_j_over_i > cut_i_over_j + 0.05:
                above_of[i].add(j)
            else:
                # 동률이면 전체 테두리 지지도가 높은 쪽을 위로 간주
                if ci.rim_support >= cj.rim_support:
                    above_of[j].add(i)
                else:
                    above_of[i].add(j)

    candidates: list[CoinCandidate] = []
    for idx, rc in enumerate(raw_circles):
        r_int = max(8, int(round(rc.radius)))
        x1 = max(0, int(round(rc.cx)) - r_int)
        y1 = max(0, int(round(rc.cy)) - r_int)
        x2 = min(w, int(round(rc.cx)) + r_int)
        y2 = min(h, int(round(rc.cy)) + r_int)
        if x2 <= x1 or y2 <= y1:
            continue

        base_fg = rc.region_mask[y1:y2, x1:x2] if rc.region_mask is not None else fg_mask[y1:y2, x1:x2]
        circle_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        cv2.circle(
            circle_mask,
            (int(round(rc.cx)) - x1, int(round(rc.cy)) - y1),
            r_int,
            255,
            thickness=cv2.FILLED,
        )
        visible_mask = cv2.bitwise_and(base_fg, circle_mask)

        # 이 동전을 가리는 위쪽 동전들의 원판을 가시 마스크에서 차감
        for top_idx in above_of[idx]:
            top_c = raw_circles[top_idx]
            cv2.circle(
                visible_mask,
                (int(round(top_c.cx)) - x1, int(round(top_c.cy)) - y1),
                max(4, int(round(top_c.radius * 0.98))),
                0,
                thickness=cv2.FILLED,
            )

        circle_area = max(1, int(np.count_nonzero(circle_mask)))
        visible_area = int(np.count_nonzero(visible_mask))
        visible_ratio = visible_area / float(circle_area)

        # 다른 동전 아래에 거의 완전히 파묻힌 유령 후보는 제외 (Pass 2 보강 후보는 기준 강화)
        min_vis = 0.20 if rc.is_anchor else 0.28
        if visible_ratio < min_vis:
            continue

        candidates.append(
            CoinCandidate(
                candidate_id=0,
                cx=rc.cx,
                cy=rc.cy,
                radius=rc.radius,
                bbox=(x1, y1, x2, y2),
                visible_mask=visible_mask,
                occlusion_ratio=max(0.0, min(1.0, 1.0 - visible_ratio)),
                axes=(rc.radius, rc.radius),
                angle_deg=0.0,
                rim_support=rc.rim_support,
            )
        )

    return candidates


def _has_coin_texture(img_bgr: np.ndarray, cand: CoinCandidate) -> bool:
    """단순 그림자·단색 잡음·배너 잔여물을 거르기 위해 내부 에지/질감 존재 여부를 확인한다."""
    x1, y1, x2, y2 = cand.bbox
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0 or cand.visible_mask.size == 0:
        return False
    if crop.shape[:2] != cand.visible_mask.shape[:2]:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    pixels = gray[cand.visible_mask > 0]
    if pixels.size < 40:
        return False
    return float(pixels.std()) >= 6.0


def _is_overlapping_pile(
    comp_mask: np.ndarray,
    dist_peaks: list[tuple[float, float, float, np.ndarray]],
    min_radius: float,
) -> bool:
    """덩어리가 단순 접촉이 아니라 '겹침/적층 더미'인지 판정한다.

    단순 접촉(예: test5, test4)에서는 거리 변환 피크 반지름 합이 컴포넌트 면적과 잘 맞지만,
    겹침/적층(예: test2, test3, test6)에서는 거리 변환이 큰 단일 피크로 뭉개져
    피크 면적 합과 컴포넌트 면적이 크게 어긋나거나, 피크 원 내부의 원형성이 무너진다.
    """
    comp_area = float(np.count_nonzero(comp_mask))
    if not dist_peaks:
        return True

    # 1) 거리 변환으로 잡힌 원이 너무 적거나, 반지름이 컴포넌트 내 실제 동전보다 비정상적으로 뭉개진 경우
    if len(dist_peaks) == 1:
        _, _, r, _ = dist_peaks[0]
        circle_area = np.pi * (r**2)
        # 단일 원이라면 comp_area / circle_area ≈ 1.0~1.25. 1.38 초과면 2개 이상 겹친 덩어리!
        return (comp_area / max(1.0, circle_area)) > 1.38

    # 2) 여러 피크가 나왔더라도, 피크들의 면적 합이 실제 컴포넌트 면적을 커버하지 못하거나 과도하게 크면 겹침 더미
    peak_area_sum = sum(np.pi * (r**2) for _, _, r, _ in dist_peaks)
    ratio = comp_area / max(1.0, peak_area_sum)
    if ratio > 1.40 or ratio < 0.65:
        return True

    # 3) 거리 변환 피크 중 최대 반지름이 최소 반지름의 1.55배를 넘으면
    #    (한국은행 규격 최대/최소 비 1.472 초과) 가려진 동전의 반달 피크 또는 합쳐진 대원 피크 존재
    radii = [r for _, _, r, _ in dist_peaks]
    if max(radii) / max(min_radius, min(radii)) > 1.55:
        return True

    return False


def detect_coins(img_bgr: np.ndarray) -> list[CoinCandidate]:
    """입력 BGR 이미지에서 동전 후보 목록을 검출한다 (5단계 2차: 겹침·적층·접촉 통합)."""
    crop_y = detect_footer_crop_y(img_bgr)
    work_bgr = img_bgr[:crop_y, :]
    wh, ww = work_bgr.shape[:2]

    fg_mask = extract_foreground_mask(work_bgr)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    gx, gy, mag, mag_thresh = _compute_gradient_maps(gray)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(fg_mask)
    min_radius = max(10.0, min(wh, ww) * 0.032)
    max_radius = min(wh, ww) * 0.52

    raw_circles: list[_RawCircle] = []
    pile_mask = np.zeros_like(fg_mask)
    has_pile = False

    for label_idx in range(1, num_labels):
        area = float(stats[label_idx, cv2.CC_STAT_AREA])
        if area < np.pi * (min_radius**2) * 0.55:
            continue

        comp_mask = (labels == label_idx).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        peri = cv2.arcLength(cnt, True)
        ext_area = cv2.contourArea(cnt)
        circularity = (4.0 * np.pi * area / (peri * peri)) if peri > 0 else 0.0
        fill_ratio = area / max(1.0, ext_area)
        bw = float(stats[label_idx, cv2.CC_STAT_WIDTH])
        bh = float(stats[label_idx, cv2.CC_STAT_HEIGHT])
        aspect = max(bw, bh) / max(1.0, min(bw, bh))

        # (A) 깔끔한 단일 원형 동전 (예: test1, 단일 클로즈업 500won_back)
        if circularity >= 0.72 and aspect <= 1.35 and fill_ratio >= 0.90:
            (cx, cy), r = cv2.minEnclosingCircle(cnt)
            if min_radius <= r <= max_radius:
                eq_r = float(np.sqrt(area / np.pi))
                est_r = min(float(r), eq_r * 1.06)
                rim_sup, _ = _sample_rim_support(cx, cy, est_r, gx, gy, mag, mag_thresh)
                raw_circles.append(
                    _RawCircle(
                        cx=float(cx),
                        cy=float(cy),
                        radius=est_r,
                        rim_support=rim_sup,
                        fg_ratio=1.0,
                        score=2.0 + rim_sup,
                        is_anchor=True,
                        region_mask=comp_mask,
                    )
                )
            continue

        # (B) 우선 거리 변환 + 보로노이 분할로 단순 접촉(예: test4, test5) 여부 확인
        split_items = _split_touching_component(comp_mask, min_radius=min_radius)
        if not _is_overlapping_pile(comp_mask, split_items, min_radius=min_radius):
            for cx, cy, r, region_mask in split_items:
                if min_radius <= r <= max_radius:
                    rim_sup, _ = _sample_rim_support(cx, cy, r, gx, gy, mag, mag_thresh)
                    raw_circles.append(
                        _RawCircle(
                            cx=cx,
                            cy=cy,
                            radius=r,
                            rim_support=rim_sup,
                            fg_ratio=1.0,
                            score=1.8 + rim_sup,
                            is_anchor=True,
                            region_mask=region_mask,
                        )
                    )
        else:
            # (C) 겹침·적층 더미(예: test2, test3, test6)는 멀티패스 원호 검출기로 처리
            pile_mask = cv2.bitwise_or(pile_mask, comp_mask)
            has_pile = True

    if has_pile:
        pile_circles = _detect_hough_circles_in_pile(
            work_bgr=work_bgr,
            fg_mask=pile_mask,
            gx=gx,
            gy=gy,
            mag=mag,
            mag_thresh=mag_thresh,
            min_radius=min_radius,
            max_radius=max_radius,
        )
        raw_circles.extend(pile_circles)
        raw_circles = _nms_raw_circles(raw_circles, center_ratio=0.58)

    # Z-순서(앞/뒤 가림) 판정 및 가시 마스크 구축
    candidates = _build_z_ordered_candidates(
        raw_circles=raw_circles,
        fg_mask=fg_mask,
        gx=gx,
        gy=gy,
        mag=mag,
        mag_thresh=mag_thresh,
    )

    # 질감 필터링 (단색 그림자/잡음 제거)
    candidates = [c for c in candidates if _has_coin_texture(work_bgr, c)]

    # 위→아래, 좌→우 순으로 정렬하고 1번부터 ID 부여
    candidates.sort(key=lambda c: (round(c.cy / max(15.0, c.radius)), c.cx))
    for idx, cand in enumerate(candidates, start=1):
        cand.candidate_id = idx

    return candidates
