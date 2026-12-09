"""대한민국 현용 주화 공식 규격(한국은행 기준) 및 합계 계산 유틸리티.

출처: 한국은행(Bank of Korea, https://www.bok.or.kr) 현용 주화 규격 및 주화의 변천.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

# 합계 계산 대상 현용 권종 (원 단위, 오름차순)
SUPPORTED_DENOMINATIONS: tuple[int, ...] = (10, 50, 100, 500)


@dataclass(frozen=True)
class CoinSpec:
    """단일 주화(또는 동일 권종의 세부 변형)의 공식 규격.

    C++의 `const struct`와 유사하게 불변(frozen=True) 데이터 구조로 정의합니다.
    """

    denomination: int          # 액면가 (원): 10, 50, 100, 500
    variant: str               # 변형 구분: 'new', 'old', 'standard'
    diameter_mm: float         # 공식 지름 (mm)
    weight_g: float            # 공식 무게 (g)
    color_family: str          # 색상 계열: 'copper', 'brass', 'silver'
    material: str              # 소재 설명
    front_motif: str           # 앞면 도안
    first_issued: str          # 최초 발행일


# 한국은행 공식 규격 테이블 (구형 10원 포함 — D-6 결정에 따라 n_10에 합산)
COIN_SPECS: tuple[CoinSpec, ...] = (
    CoinSpec(
        denomination=10,
        variant="new",
        diameter_mm=18.00,
        weight_g=1.22,
        color_family="copper",
        material="구리씌움 알루미늄 (구리 48%, 알루미늄 52%)",
        front_motif="다보탑",
        first_issued="2006-12-18",
    ),
    CoinSpec(
        denomination=10,
        variant="old",
        diameter_mm=22.86,
        weight_g=4.06,
        color_family="brass",
        material="황동 (구리 65%, 아연 35%)",
        front_motif="다보탑",
        first_issued="1966-08-16",
    ),
    CoinSpec(
        denomination=50,
        variant="standard",
        diameter_mm=21.60,
        weight_g=4.16,
        color_family="silver",
        material="양백 (구리 70%, 아연 18%, 니켈 12%)",
        front_motif="벼이삭",
        first_issued="1972-12-01",
    ),
    CoinSpec(
        denomination=100,
        variant="standard",
        diameter_mm=24.00,
        weight_g=5.42,
        color_family="silver",
        material="백동 (구리 75%, 니켈 25%)",
        front_motif="충무공 이순신",
        first_issued="1970-11-30",
    ),
    CoinSpec(
        denomination=500,
        variant="standard",
        diameter_mm=26.50,
        weight_g=7.70,
        color_family="silver",
        material="백동 (구리 75%, 니켈 25%)",
        front_motif="학",
        first_issued="1982-06-12",
    ),
)

# 500원(26.50mm)을 1.0으로 둔 상대 지름 비율 테이블
MAX_DIAMETER_MM: float = 26.50
DIAMETER_MM_BY_KEY: dict[tuple[int, str], float] = {
    (spec.denomination, spec.variant): spec.diameter_mm for spec in COIN_SPECS
}
RELATIVE_DIAMETER_TO_500: dict[tuple[int, str], float] = {
    (spec.denomination, spec.variant): round(spec.diameter_mm / MAX_DIAMETER_MM, 4)
    for spec in COIN_SPECS
}


def normalize_counts(counts_by_denom: Mapping[int, int]) -> dict[int, int]:
    """권종별 개수 딕셔너리를 검증하고 10·50·100·500원 전체 키를 채워 반환한다."""
    normalized: dict[int, int] = {denom: 0 for denom in SUPPORTED_DENOMINATIONS}
    for denom, count in counts_by_denom.items():
        if denom not in normalized:
            raise ValueError(f"지원하지 않는 권종입니다: {denom}")
        if not isinstance(count, int) or isinstance(count, bool) or count < 0:
            raise ValueError(f"{denom}원 개수는 0 이상의 정수여야 합니다: {count!r}")
        normalized[denom] = count
    return normalized


def compute_total_count(counts_by_denom: Mapping[int, int]) -> int:
    """전체 동전 개수를 계산한다."""
    normalized = normalize_counts(counts_by_denom)
    return sum(normalized.values())


def compute_total_won(counts_by_denom: Mapping[int, int]) -> int:
    """권종별 개수로부터 총 합계 금액(원)을 계산한다."""
    normalized = normalize_counts(counts_by_denom)
    return sum(denom * count for denom, count in normalized.items())


def diameter_ratio(
    denom_a: int,
    denom_b: int,
    *,
    variant_a: str | None = None,
    variant_b: str | None = None,
) -> float:
    """두 동전 규격 지름의 비율(diameter_a / diameter_b)을 반환한다."""
    va = variant_a or ("new" if denom_a == 10 else "standard")
    vb = variant_b or ("new" if denom_b == 10 else "standard")
    try:
        da = DIAMETER_MM_BY_KEY[(denom_a, va)]
        db = DIAMETER_MM_BY_KEY[(denom_b, vb)]
    except KeyError as exc:
        raise ValueError(f"알 수 없는 동전 규격 조합입니다: {exc}") from exc
    return da / db
