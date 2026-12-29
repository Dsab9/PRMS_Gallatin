"""Mean annual precipitation for every HRU from the PRISM 30-year normals.

The regional channel curves need basin mean annual precipitation. This uses
the PRISM Climate Group (Oregon State University) 800 m annual normal, in
millimeters, and downloads it once if the raster is not in the folder.
"""

from __future__ import annotations

import shutil
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT

# "14" is the annual total in the PRISM normals service.
PRISM_URL = (
    "https://services.nacse.org/prism/data/get/normals/us/800m/ppt/14"
)
PRISM_NAME = "prism_ppt_800m_annual_normal.tif"
MM_PER_INCH = 25.4


def download_prism_normal(raster_dir: Path, name: str = PRISM_NAME) -> Path:
    """Downloads the PRISM annual precipitation normal if it is missing."""
    path = Path(raster_dir) / name

    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    archive = path.with_suffix(".zip")
    print(f"Downloading the PRISM precipitation normal to {path}")

    try:
        with urllib.request.urlopen(PRISM_URL, timeout=600) as response:
            with open(archive, "wb") as target:
                shutil.copyfileobj(response, target)

        with zipfile.ZipFile(archive) as z:
            members = [n for n in z.namelist() if n.lower().endswith(".tif")]
            if len(members) != 1:
                raise RuntimeError(f"Expected one .tif, found {members}.")
            partial = path.with_suffix(".part")
            with z.open(members[0]) as source, open(partial, "wb") as target:
                shutil.copyfileobj(source, target)
            partial.replace(path)
    except (OSError, zipfile.BadZipFile) as error:
        raise RuntimeError(
            f"PRISM download failed ({error}). Download the 800 m annual "
            f"precipitation normal yourself and save it as {path}."
        ) from error
    finally:
        archive.unlink(missing_ok=True)

    return path


def hru_precipitation(
    hrus: gpd.GeoDataFrame,
    raster_path: Path,
    cell_m: float = 100.0,
) -> np.ndarray:
    """Returns mean annual precipitation in inches for each HRU, in order.

    PRISM is interpolated to a ``cell_m`` grid and averaged by HRU. HRUs
    that hold no cell center use the cell at a point inside them.
    """
    min_x, min_y, max_x, max_y = hrus.total_bounds
    left = np.floor(min_x / cell_m) * cell_m
    top = np.ceil(max_y / cell_m) * cell_m
    width = int(np.ceil((max_x - left) / cell_m)) + 1
    height = int(np.ceil((top - min_y) / cell_m)) + 1
    transform = from_origin(left, top, cell_m, cell_m)

    with rasterio.open(raster_path) as source, WarpedVRT(
        source, crs=hrus.crs, transform=transform, width=width,
        height=height, resampling=Resampling.bilinear,
    ) as vrt:
        values = vrt.read(1, masked=True).astype(float).filled(np.nan)

    ids = rasterize(
        ((g, i) for i, g in enumerate(hrus.geometry, start=1)),
        out_shape=(height, width), transform=transform, dtype="int32")

    valid = (ids > 0) & np.isfinite(values)
    count = np.bincount(ids[valid], minlength=len(hrus) + 1)[1:]
    total = np.bincount(
        ids[valid], weights=values[valid], minlength=len(hrus) + 1)[1:]
    mean = np.full(len(hrus), np.nan)
    mean[count > 0] = total[count > 0] / count[count > 0]

    for i in np.flatnonzero(count == 0):
        point = hrus.geometry.iloc[i].representative_point()
        row, col = rasterio.transform.rowcol(transform, point.x, point.y)
        mean[i] = values[row, col]

    if not np.isfinite(mean).all():
        raise ValueError(
            f"{int((~np.isfinite(mean)).sum())} HRU(s) have no "
            f"precipitation. Check that {raster_path} covers the domain."
        )

    return mean / MM_PER_INCH
