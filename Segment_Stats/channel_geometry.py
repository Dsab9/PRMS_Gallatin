"""Bankfull channel size from drainage area and mean annual precipitation.

``LawlorWesternMontana`` holds the regional curves in figure 7 of:

    Lawlor, S.M., 2004, Determination of channel-morphology characteristics,
    bankfull discharge, and various design-peak discharges in western
    Montana: U.S. Geological Survey SIR 2004-5263.

        width (ft) = Kw * DA^0.441        depth (ft) = Kd * DA^0.221

with DA in square miles and K set by basin mean annual precipitation (less
than 30, 30-45, or more than 45 inches). I refitted the report's 41 sites
(tables 1 and 2) and got the same width and depth coefficients. The printed
cross-sectional area curve (exponent 0.523) did not match the data (0.659),
so area is calculated here as width times depth.

Limits: the sites are west of the Continental Divide and drain 1.16 to 407
square miles. The report calls the curves reconnaissance level and says new
data would help east of the Divide.

To add another curve, write a class with the same ``size`` method and add it
to ``CURVES``.
"""

from __future__ import annotations

import numpy as np

FT_TO_M = 0.3048
KM2_PER_MI2 = 2.589988


class LawlorWesternMontana:
    """USGS bankfull regional curves for western Montana (Lawlor, 2004)."""

    name = "lawlor_2004_western_montana"
    area_range_mi2 = (1.16, 407.0)

    # Upper precipitation limit (inches), width and depth coefficients (ft).
    classes = (
        (30.0, 3.99, 0.573),
        (45.0, 6.04, 0.745),
        (np.inf, 7.70, 0.869),
    )
    width_exponent = 0.441
    depth_exponent = 0.221

    def size(
        self,
        area_km2: np.ndarray,
        precip_in: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Returns bankfull width and mean depth in meters."""
        area = np.asarray(area_km2, dtype=float) / KM2_PER_MI2
        precip = np.asarray(precip_in, dtype=float)

        # Below 30 is class 0, 30 to 45 inclusive is 1, above 45 is 2.
        index = (precip >= self.classes[0][0]).astype(int)
        index[precip > self.classes[1][0]] = 2

        width_k = np.array([c[1] for c in self.classes])[index]
        depth_k = np.array([c[2] for c in self.classes])[index]

        return (
            width_k * area**self.width_exponent * FT_TO_M,
            depth_k * area**self.depth_exponent * FT_TO_M,
        )


CURVES = {LawlorWesternMontana.name: LawlorWesternMontana}


def hydraulic_radius(width_m: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    """Returns the hydraulic radius of a rectangular channel in meters."""
    return width_m * depth_m / (width_m + 2.0 * depth_m)
