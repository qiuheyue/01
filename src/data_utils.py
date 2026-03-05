from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Optional

import numpy as np
import pandas as pd

DISTRICT_CENTERS = {
    "玄武": (32.0481, 118.7922),
    "秦淮": (32.0288, 118.7948),
    "建邺": (32.0043, 118.7328),
    "鼓楼": (32.0685, 118.7698),
    "浦口": (32.0584, 118.6279),
    "栖霞": (32.1136, 118.9160),
    "雨花台": (31.9955, 118.7791),
    "江宁": (31.9526, 118.8395),
    "六合": (32.3407, 118.8416),
    "溧水": (31.6531, 119.0287),
    "高淳": (31.3277, 118.8796),
}


@dataclass
class MarketSummary:
    total_listings: int
    avg_unit_price: float
    avg_total_price: float
    median_area: float


def _extract_number(text: str) -> Optional[float]:
    if pd.isna(text):
        return None
    match = re.search(r"-?\d+(?:\.\d+)?", str(text))
    return float(match.group()) if match else None


def _extract_rooms(room_text: str) -> int:
    if pd.isna(room_text):
        return 0
    match = re.search(r"(\d+)\s*室", str(room_text))
    return int(match.group(1)) if match else 0


def _extract_halls(room_text: str) -> int:
    if pd.isna(room_text):
        return 0
    match = re.search(r"(\d+)\s*厅", str(room_text))
    return int(match.group(1)) if match else 0


def _extract_bathrooms(room_text: str) -> int:
    if pd.isna(room_text):
        return 0
    match = re.search(r"(\d+)\s*卫", str(room_text))
    return int(match.group(1)) if match else 0


def _extract_floor_level(floor_text: str) -> str:
    if pd.isna(floor_text):
        return "未知"
    floor_text = str(floor_text)
    if "高层" in floor_text:
        return "高层"
    if "中层" in floor_text:
        return "中层"
    if "低层" in floor_text:
        return "低层"
    return "未知"


def _extract_total_floors(floor_text: str) -> int:
    if pd.isna(floor_text):
        return 0
    match = re.search(r"共\s*(\d+)\s*层", str(floor_text))
    return int(match.group(1)) if match else 0


def _extract_district(address: str) -> str:
    if pd.isna(address):
        return "未知"
    address = str(address)
    for district in DISTRICT_CENTERS:
        if district in address:
            return district
    return address[:2] if len(address) >= 2 else "未知"


def load_and_prepare_data(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"未找到数据文件: {path}")

    df = pd.read_csv(path)
    required = {
        "Title",
        "Type",
        "Area",
        "Orientation",
        "Floor",
        "Build Year",
        "Price per sqm",
        "Total Price",
        "Community",
        "Address",
    }
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"CSV缺少必要字段: {', '.join(sorted(missing))}")

    df = df.copy()
    df["area_sqm"] = df["Area"].map(_extract_number)
    df["build_year"] = df["Build Year"].map(_extract_number)
    df["unit_price"] = df["Price per sqm"].map(_extract_number)
    df["total_price"] = df["Total Price"].map(_extract_number)
    df["rooms"] = df["Type"].map(_extract_rooms)
    df["halls"] = df["Type"].map(_extract_halls)
    df["bathrooms"] = df["Type"].map(_extract_bathrooms)
    df["floor_level"] = df["Floor"].map(_extract_floor_level)
    df["total_floors"] = df["Floor"].map(_extract_total_floors)
    df["district"] = df["Address"].map(_extract_district)

    current_year = pd.Timestamp.now().year
    df["house_age"] = np.where(df["build_year"].notna(), current_year - df["build_year"], np.nan)

    coords = df["district"].map(DISTRICT_CENTERS)
    df["lat"] = coords.map(lambda x: x[0] if isinstance(x, tuple) else np.nan)
    df["lon"] = coords.map(lambda x: x[1] if isinstance(x, tuple) else np.nan)

    return df


def summary_stats(df: pd.DataFrame) -> MarketSummary:
    return MarketSummary(
        total_listings=int(len(df)),
        avg_unit_price=float(df["unit_price"].mean()),
        avg_total_price=float(df["total_price"].mean()),
        median_area=float(df["area_sqm"].median()),
    )
