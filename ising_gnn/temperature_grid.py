from __future__ import annotations

import math

import numpy as np


def _segment(start: float, stop: float, step: float) -> np.ndarray:
    count = int(math.floor((stop - start) / step + 0.5)) + 1
    return np.array([start + idx * step for idx in range(count)], dtype=np.float32)


def _merge_segments(segments: list[tuple[float, float, float]]) -> np.ndarray:
    values: set[float] = set()
    for start, stop, step in segments:
        for temperature in _segment(start, stop, step):
            values.add(round(float(temperature), 6))
    return np.array(sorted(values), dtype=np.float32)


ARTICLE_GRID_PROFILES: dict[str, dict] = {
    "square_article": {
        "family": "square",
        "tc_guess": 2.269185314213022,
        "segments": [
            (1.00, 5.02, 0.06),
            (2.00, 2.53, 0.01),
            (2.25, 2.29, 0.0025),
        ],
    },
    "triangular_article": {
        "family": "triangular",
        "tc_guess": 3.6409569065073493,
        "segments": [
            (1.00, 5.02, 0.06),
            (3.32, 3.96, 0.01),
            (3.62, 3.66, 0.0025),
        ],
    },
    "honeycomb_article": {
        "family": "honeycomb",
        "tc_guess": 1.518651435000414,
        "segments": [
            (1.00, 2.20, 0.06),
            (1.13, 1.91, 0.005),
            (1.50, 1.54, 0.0025),
        ],
    },
    "apamea_article": {
        "family": "apamea",
        "tc_guess": 0.968,
        "segments": [
            (0.25, 3.49, 0.06),
            (0.765, 1.165, 0.005),
            (0.9475, 0.9875, 0.0025),
        ],
    },
    "bcc_article": {
        "family": "bcc",
        "tc_guess": 6.3558,
        "segments": [
            (5.20, 7.40, 0.055),
            (5.99, 6.72, 0.01),
            (6.335, 6.375, 0.0025),
        ],
    },
    "fcc_article": {
        "family": "fcc",
        "tc_guess": 9.7950,
        "segments": [
            (8.20, 10.80, 0.065),
            (8.45, 9.63, 0.01),
            (9.0225, 9.0625, 0.0025),
        ],
    },
    "simple_cubic_article": {
        "family": "simple_cubic",
        "tc_guess": 4.5115,
        "segments": [
            (3.50, 5.40, 0.05),
            (4.315, 4.705, 0.005),
            (4.49, 4.53, 0.0025),
        ],
    },
}


GRID_PROFILES = ARTICLE_GRID_PROFILES


def available_profiles() -> list[str]:
    return sorted(GRID_PROFILES.keys())


def build_temperature_grid_from_profile(name: str) -> tuple[np.ndarray, dict]:
    try:
        profile = GRID_PROFILES[name]
    except KeyError as exc:
        raise KeyError(f"Unknown temperature profile: {name}") from exc
    temps = _merge_segments(profile["segments"])
    meta = {key: value for key, value in profile.items() if key != "segments"}
    meta["profile"] = name
    meta["segments"] = [list(seg) for seg in profile["segments"]]
    return temps, meta

