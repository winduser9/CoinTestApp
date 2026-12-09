"""메모리 전용 이미지 디코더 및 answers.csv 입출력 유틸리티.

규칙 4(사진 미저장·외부 미전송) 준수:
- 모든 이미지 디코딩은 `bytes` -> `io.BytesIO` -> `np.ndarray`로 RAM 안에서만 수행한다.
- 파일 확장자를 신뢰하지 않고 바이너리 헤더 기반으로 PNG/JPEG/WebP/AVIF를 자동 판별한다.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pillow_avif  # noqa: F401  # Pillow에 AVIF 디코더 자동 등록
from PIL import Image, ImageOps, UnidentifiedImageError

from src.coin_counter.specs import compute_total_count, compute_total_won

# sample image/answers.csv의 실제 헤더 포맷 (첫 컬럼 공백 포함 유지)
ANSWERS_CSV_COLUMNS: tuple[str, ...] = (
    "file name",
    "n_10",
    "n_50",
    "n_100",
    "n_500",
    "count",
    "total_won",
    "note",
)


def get_project_root() -> Path:
    """하드코딩 없이 현재 모듈 위치 기준으로 프로젝트 루트 경로를 반환한다."""
    return Path(__file__).resolve().parents[2]


def get_default_sample_dir() -> Path:
    """D-1 결정에 따라 유지된 기본 샘플 데이터 폴더(`sample image/`)를 반환한다."""
    return get_project_root() / "sample image"


def detect_image_format(data: bytes) -> str:
    """메모리 바이트 헤더에서 실제 이미지 포맷명(PNG/JPEG/WEBP/AVIF 등)을 판별한다."""
    if not data:
        raise ValueError("빈 이미지 데이터입니다.")
    try:
        with Image.open(io.BytesIO(data)) as img:
            return (img.format or "UNKNOWN").upper()
    except UnidentifiedImageError as exc:
        raise ValueError("지원하지 않거나 손상된 이미지 바이트입니다.") from exc


def decode_image_bytes(data: bytes) -> np.ndarray:
    """이미지 바이트를 디스크에 쓰지 않고 RAM에서 3채널 BGR(uint8) 배열로 디코딩한다.

    - 스마트폰 EXIF 회전 태그를 자동 보정한다.
    - 투명 채널(RGBA/LA 등)이 있으면 흰 배경에 합성해 3채널로 통일한다.
    - 확장자 없이도 PNG, JPEG, WebP, AVIF를 모두 디코딩한다.
    """
    if not data:
        raise ValueError("빈 이미지 데이터는 디코딩할 수 없습니다.")

    try:
        with Image.open(io.BytesIO(data)) as raw_img:
            img = ImageOps.exif_transpose(raw_img)
            if img.mode in ("RGBA", "LA") or (
                img.mode == "P" and "transparency" in img.info
            ):
                rgba = img.convert("RGBA")
                white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                rgb_img = Image.alpha_composite(white_bg, rgba).convert("RGB")
            else:
                rgb_img = img.convert("RGB")
            rgb_array = np.asarray(rgb_img, dtype=np.uint8)
    except UnidentifiedImageError as exc:
        raise ValueError("이미지를 디코딩할 수 없습니다(미지원 포맷 또는 손상).") from exc

    return cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)


def load_image_from_path(path: Path) -> np.ndarray:
    """로컬 이미지 파일을 바이트로 읽어 메모리 디코더로 BGR 배열을 반환한다.

    Windows 한글/공백 경로에서 `cv2.imread`가 실패하는 문제를 피하기 위해
    `Path.read_bytes()` + `decode_image_bytes()` 조합을 사용한다.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"이미지 파일을 찾을 수 없습니다: {file_path}")
    return decode_image_bytes(file_path.read_bytes())


@dataclass(frozen=True)
class AnswerRow:
    """`answers.csv`의 단일 행 데이터 및 산술 정합성 모델."""

    file_name: str
    n_10: int
    n_50: int
    n_100: int
    n_500: int
    count: int
    total_won: int
    note: str = ""

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """권종별 음수 여부와 `count`·`total_won` 산술 일치를 검증한다."""
        if not self.file_name or not self.file_name.strip():
            raise ValueError("`file name`은 비어 있을 수 없습니다.")

        counts = {
            10: self.n_10,
            50: self.n_50,
            100: self.n_100,
            500: self.n_500,
        }
        expected_count = compute_total_count(counts)
        expected_total = compute_total_won(counts)

        if self.count != expected_count:
            raise ValueError(
                f"{self.file_name}: count 불일치 (기록값={self.count}, 합계={expected_count})"
            )
        if self.total_won != expected_total:
            raise ValueError(
                f"{self.file_name}: total_won 불일치 (기록값={self.total_won}, 계산값={expected_total})"
            )

    @classmethod
    def from_counts(
        cls,
        file_name: str,
        counts_by_denom: dict[int, int],
        note: str = "",
    ) -> "AnswerRow":
        """권종별 개수 딕셔너리에서 `count`와 `total_won`을 자동 계산해 행을 생성한다."""
        n_10 = int(counts_by_denom.get(10, 0))
        n_50 = int(counts_by_denom.get(50, 0))
        n_100 = int(counts_by_denom.get(100, 0))
        n_500 = int(counts_by_denom.get(500, 0))
        counts = {10: n_10, 50: n_50, 100: n_100, 500: n_500}
        return cls(
            file_name=file_name,
            n_10=n_10,
            n_50=n_50,
            n_100=n_100,
            n_500=n_500,
            count=compute_total_count(counts),
            total_won=compute_total_won(counts),
            note=note,
        )

    def to_csv_dict(self) -> dict[str, str | int]:
        """`ANSWERS_CSV_COLUMNS` 키에 맞는 딕셔너리로 변환한다."""
        return {
            "file name": self.file_name,
            "n_10": self.n_10,
            "n_50": self.n_50,
            "n_100": self.n_100,
            "n_500": self.n_500,
            "count": self.count,
            "total_won": self.total_won,
            "note": self.note,
        }


def parse_answers_csv_text(csv_text: str) -> list[AnswerRow]:
    """CSV 문자열을 파싱하고 헤더 및 각 행의 산술 정합성을 검증한다."""
    reader = csv.DictReader(io.StringIO(csv_text))
    if reader.fieldnames is None:
        raise ValueError("CSV 헤더가 비어 있습니다.")

    actual_columns = tuple(col.strip() for col in reader.fieldnames)
    if actual_columns != ANSWERS_CSV_COLUMNS:
        raise ValueError(
            f"answers.csv 헤더가 일치하지 않습니다. "
            f"기대={ANSWERS_CSV_COLUMNS}, 실제={actual_columns}"
        )

    rows: list[AnswerRow] = []
    for line_no, raw in enumerate(reader, start=2):
        # 완전히 비어 있는 줄은 건너뛴다
        if all((v is None or not str(v).strip()) for v in raw.values()):
            continue
        try:
            row = AnswerRow(
                file_name=str(raw["file name"]).strip(),
                n_10=int(str(raw["n_10"]).strip()),
                n_50=int(str(raw["n_50"]).strip()),
                n_100=int(str(raw["n_100"]).strip()),
                n_500=int(str(raw["n_500"]).strip()),
                count=int(str(raw["count"]).strip()),
                total_won=int(str(raw["total_won"]).strip()),
                note=str(raw.get("note") or "").strip(),
            )
        except Exception as exc:
            raise ValueError(f"answers.csv {line_no}행 파싱 오류: {exc}") from exc
        rows.append(row)
    return rows


def load_answers_csv(path: Path) -> list[AnswerRow]:
    """로컬 `answers.csv` 파일을 UTF-8(BOM 허용)로 읽어 검증된 행 목록을 반환한다."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"answers.csv 파일을 찾을 수 없습니다: {file_path}")
    text = file_path.read_text(encoding="utf-8-sig")
    return parse_answers_csv_text(text)


def serialize_answers_csv(rows: Sequence[AnswerRow]) -> str:
    """`AnswerRow` 목록을 `answers.csv` 포맷의 메모리 CSV 문자열로 직렬화한다.

    Streamlit `st.download_button`에서 서버 디스크 쓰기 없이 결과 다운로드에 사용한다.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=list(ANSWERS_CSV_COLUMNS),
        lineterminator="\n",
    )
    writer.writeheader()
    for row in rows:
        row.validate()
        writer.writerow(row.to_csv_dict())
    return buffer.getvalue()


def save_answers_csv(path: Path, rows: Sequence[AnswerRow]) -> None:
    """로컬 평가용 `answers.csv` 텍스트 메타데이터 파일을 저장한다."""
    csv_text = serialize_answers_csv(rows)
    Path(path).write_text(csv_text, encoding="utf-8")
