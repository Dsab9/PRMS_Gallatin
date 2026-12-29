"""Run the Segment_Stats workflow: PRMS channel parameters.

Run ``HRU_Stats/build_domain_tables.py`` first; it writes the segments and
HRUs read here. Edit the settings below, then:

    python main.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Use the conda environment's PROJ database, before GIS imports. Skipped
# where that folder does not exist.
_PROJ_DIR = Path(sys.prefix) / "Library" / "share" / "proj"
if (_PROJ_DIR / "proj.db").exists():
    os.environ["PROJ_LIB"] = str(_PROJ_DIR)
    os.environ["PROJ_DATA"] = str(_PROJ_DIR)

from precipitation import PRISM_NAME, download_prism_normal  # noqa: E402
from segment_params import (  # noqa: E402
    SegmentParamsBuilder,
    SegmentParamsConfig,
)

# =============================================================================
# Settings
# =============================================================================

# Same folder as DOMAIN_DIR in HRU_Stats/build_domain_tables.py.
DOMAIN_DIR = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal")
TABLES_DIR = DOMAIN_DIR / "PRMS_Tables"
DOMAIN_NAME = "prms_domain.gpkg"
OUTPUT_DIR = DOMAIN_DIR / "Segment_Stats"

# PRISM annual precipitation normal; downloaded here once if missing.
RASTER_DIR = Path(r"C:\Users\CND367\Documents\PRMS\rasters")
PRECIP_NAME = PRISM_NAME

# "jarrett", "riggs", or "constant" (see roughness.py).
ROUGHNESS_METHOD = "jarrett"
CONSTANT_N = 0.04
N_RANGE = (0.03, 0.15)

# Multiplier on the regional-curve bankfull depth (1.0 = as published).
DEPTH_FACTOR = 1.0

# Segments flatter than SMOOTH_BELOW_SLOPE take the mean slope of the
# SMOOTH_LENGTH_M of channel around them; MIN_SLOPE is the final floor.
SMOOTH_BELOW_SLOPE = 0.001
SMOOTH_LENGTH_M = 2000.0
MIN_SLOPE = 0.0001

X_COEF = 0.2


def main() -> None:
    """Builds the segment parameters with the settings above."""
    precip = download_prism_normal(RASTER_DIR, PRECIP_NAME)
    builder = SegmentParamsBuilder(
        SegmentParamsConfig(
            domain_dir=TABLES_DIR,
            domain_name=DOMAIN_NAME,
            output_dir=OUTPUT_DIR,
            precip_raster=precip,
            roughness_method=ROUGHNESS_METHOD,
            constant_n=CONSTANT_N,
            n_range=N_RANGE,
            depth_factor=DEPTH_FACTOR,
            smooth_below_slope=SMOOTH_BELOW_SLOPE,
            smooth_length_m=SMOOTH_LENGTH_M,
            min_slope=MIN_SLOPE,
            x_coef=X_COEF,
        )
    )
    builder.run()

    for key, value in builder.qa.items():
        print(f"  {key}: {value}")
    print(f"\nSegment parameters written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
