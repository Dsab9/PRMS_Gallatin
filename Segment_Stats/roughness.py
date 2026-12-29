"""Manning's n from channel slope and size, with interchangeable methods.

    jarrett   n = 0.39 S^0.38 R^-0.16                         (R in feet)
              Jarrett (1984), 21 steep cobble and boulder streams in
              Colorado. Tested for S 0.002-0.052 and R 0.15-2.13 m.
    riggs     log Q = 0.191 + 1.33 log A + 0.05 log S - 0.056 (log S)^2
              Riggs (1976), metric. It gives discharge from area and slope
              with no roughness; n here is the value that makes Manning's
              equation return the same discharge.
    constant  one value for every segment (``constant_n``).

S is slope (m/m), R hydraulic radius, A cross-sectional area (m2), and Q
discharge (m3/s).

To add a method, write a function with the same arguments and add it to
``METHODS``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

FT_TO_M = 0.3048


def manning_velocity(
    n: np.ndarray, radius_m: np.ndarray, slope: np.ndarray
) -> np.ndarray:
    """Returns mean velocity in m/s."""
    return radius_m ** (2.0 / 3.0) * np.sqrt(slope) / n


def jarrett(
    slope: np.ndarray, radius_m: np.ndarray, area_m2: np.ndarray
) -> np.ndarray:
    """Manning's n from Jarrett (1984)."""
    return 0.39 * slope**0.38 * (radius_m / FT_TO_M) ** -0.16


def riggs(
    slope: np.ndarray, radius_m: np.ndarray, area_m2: np.ndarray
) -> np.ndarray:
    """Manning's n implied by the Riggs (1976) discharge equation."""
    log_s = np.log10(slope)
    discharge = 10.0 ** (
        0.191 + 1.33 * np.log10(area_m2) + 0.05 * log_s - 0.056 * log_s**2
    )
    return area_m2 * radius_m ** (2.0 / 3.0) * np.sqrt(slope) / discharge


METHODS: dict[str, Callable[..., np.ndarray]] = {
    "jarrett": jarrett,
    "riggs": riggs,
}

# Tested slope and hydraulic-radius (m) ranges, for QA flags.
TESTED_RANGES = {
    "jarrett": {"slope": (0.002, 0.052), "radius_m": (0.15, 2.13)},
}


def manning_n(
    method: str,
    slope: np.ndarray,
    radius_m: np.ndarray,
    area_m2: np.ndarray,
    constant_n: float = 0.04,
) -> np.ndarray:
    """Returns Manning's n for every segment with the chosen method."""
    if method == "constant":
        return np.full(len(slope), float(constant_n))

    if method not in METHODS:
        raise ValueError(
            f"Unknown roughness method {method!r}. Choose from "
            f"{sorted([*METHODS, 'constant'])}."
        )

    return METHODS[method](slope, radius_m, area_m2)
