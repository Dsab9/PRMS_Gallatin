"""Build the PRMS forcing files for the Upper Gallatin.

Run Param_Builder first. Edit the settings below, then:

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

from forcing_builder import ForcingBuilder, ForcingConfig  # noqa: E402

# =============================================================================
# Settings
# =============================================================================

# "nldas3" (2001-2023) or "gridmet" (1979 to about yesterday).
SOURCE = "gridmet"

# Water years 2016-2023. Downloads are cached, so extending the period later
# only fetches the new part.
START = "2015-10-01"
END = "2023-09-30"

# Adjust temperature to each HRU's elevation.
ELEVATION_ADJUST = True

# NLDAS-3 days downloaded at the same time.
WORKERS = 8

# Compare with SNOTEL stations inside the window.
SNOTEL_CHECK = True

DOMAIN_DIR = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal")
RASTER_DIR = Path(r"C:\Users\CND367\Documents\PRMS\rasters")
DEM_NAME = "Gallatin_10mDEM.tif"  # meters

OUTPUT_DIR = DOMAIN_DIR / "Forcing"
CACHE_DIR = DOMAIN_DIR / "Forcing" / "cache"


def main() -> None:
    """Builds the forcing files with the settings above."""
    qa = ForcingBuilder(
        ForcingConfig(
            domain_dir=DOMAIN_DIR / "PRMS_Tables",
            domain_name="prms_domain.gpkg",
            parameter_dir=DOMAIN_DIR / "Parameters",
            parameter_name="parameters_no_cascade.nc",
            dem_dir=RASTER_DIR,
            dem_name=DEM_NAME,
            output_dir=OUTPUT_DIR,
            cache_dir=CACHE_DIR,
            source=SOURCE,
            start=START,
            end=END,
            elevation_adjust=ELEVATION_ADJUST,
            workers=WORKERS,
            snotel_check=SNOTEL_CHECK,
        )
    ).run()

    for key, value in qa.items():
        if key == "snotel" and isinstance(value, list):
            print("  snotel:")
            for station in value:
                print(f"      {station}")
        else:
            print(f"  {key}: {value}")
    print(f"\nForcing files written to {OUTPUT_DIR / SOURCE}")


# Required on Windows, where each download worker imports this file.
if __name__ == "__main__":
    main()
