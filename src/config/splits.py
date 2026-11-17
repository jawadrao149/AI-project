"""
Dataset split definitions and leakage prevention guards.
"""
from __future__ import annotations

import os
from typing import Iterable, Sequence

# Development seasons (2013/14 to 2017/18, 5 seasons)
DEV_SEASONS: list[str] = [
    "2013/14",
    "2014/15",
    "2015/16",
    "2016/17",
    "2017/18",
]

# Final test seasons (2018/19 to 2025/26, 8 seasons)
FINAL_TEST_SEASONS: list[str] = [
    "2018/19",
    "2019/20",
    "2020/21",
    "2021/22",
    "2022/23",
    "2023/24",
    "2024/25",
    "2025/26",
]


def assert_selection_allowed(seasons: str | Iterable[str]) -> None:
    """
    Assert that none of the provided seasons belong to FINAL_TEST_SEASONS.
    
    Raises ValueError if any season in FINAL_TEST_SEASONS is passed,
    unless the environment variable ALLOW_FINAL_TEST=1 is set.
    """
    if os.environ.get("ALLOW_FINAL_TEST") == "1":
        return

    if isinstance(seasons, str):
        season_list = [seasons]
    else:
        season_list = list(seasons)

    forbidden = set(season_list).intersection(set(FINAL_TEST_SEASONS))
    if forbidden:
        raise ValueError(
            f"Selection/tuning not allowed on FINAL_TEST_SEASONS: {sorted(list(forbidden))}. "
            "To evaluate on final test seasons strictly at the end, set environment variable ALLOW_FINAL_TEST=1."
        )
