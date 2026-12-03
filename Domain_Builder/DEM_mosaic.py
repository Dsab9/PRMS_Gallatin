r"""Download and mosaic a 3DEP DEM for any project area.

Downloads the current (latest) USGS 3DEP 1/3 arc-second tiles covering a
project-area polygon, fills wherever they have no data with 1 arc-second
tiles resampled onto the 1/3 arc-second grid, and writes one mosaic.

1/3 arc-second (about 10 m) stops at the US border: tiles north of 49 N
are missing or empty. The 1 arc-second product (about 30 m) continues into
Canada and Mexico, so it fills cross-border basins (for example the parts of
HU4 0904, 1005, 1006, and 1701 that lie in Alberta, Saskatchewan, and BC).

Steps:

    1. Read the project-area vector (any format GeoPandas reads), dissolve
       it, and buffer it (``buffer_m``).
    2. List the 1-degree tiles it touches and download each tile's current
       1/3 arc-second version (cached; reruns skip finished tiles).
    3. Check each tile for gaps inside the area; where 1/3 arc-second is
       missing or has no data there, download the 1 arc-second tile.
    4. Write the mosaic block by block (bounded memory, any size): 1/3
       arc-second where it has data, else 1 arc-second resampled bilinearly
       onto the 1/3 arc-second grid. Cells outside the buffered area are
       nodata.

Outputs in ``output_dir``:

    <output_name>.tif          float32 DEM, 1/3 arc-second, NAD83 (EPSG:4269)
    <output_name>_source.tif   uint8: 1 = 1/3 arc-second, 2 = 1 arc-second
                               (resampled), 0 = no data
    <output_name>_qa.json      tiles used, coverage by source
    <output_name>_config.toml  settings snapshot
    <output_name>_5070.tif     optional projected copy (``project_to``)

The mosaic keeps the native geographic grid. For hydrologic conditioning,
reproject the raw DEM first, then breach and fill, then compute flow
direction (filling before reprojecting leaves new pits).
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, TOML writer).
from utils import write_toml

import geopandas as gpd
import numpy as np
import rasterio
import requests
import shapely
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.merge import merge
from rasterio.windows import Window, from_bounds
from tqdm import tqdm

TILE_URL = ("https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/"
            "{res}/TIFF/current/{tile}/USGS_{res}_{tile}.tif")
PRODUCTS = {"13": 1.0 / 10800.0, "1": 1.0 / 3600.0}   # cell size, degrees
NODATA = -999999.0
GEO_CRS = "EPSG:4269"


# =============================================================================
# Configuration
# =============================================================================


class DEMConfig:
    """Stores DEM download and mosaic settings.

    Args:
        area: Project-area vector as (folder, file name, layer or None),
            for example a shapefile of the HU4s.
        cache_dir: Folder for downloaded tiles (reused across runs and
            projects).
        output_dir: Folder for the mosaic and QA files.
        output_name: Mosaic base name (no extension).
        buffer_m: Buffer around the project area, in meters.
        fill_with_1as: Fill gaps in 1/3 arc-second with 1 arc-second.
        clip_to_area: Set cells outside the buffered area to nodata.
        block_size: Mosaic block size in cells (memory per block is about
            4 x block_size^2 bytes per product).
        project_to: Optional (CRS, cell size in m) for a projected copy,
            for example ("EPSG:5070", 10.0).
        overwrite: Download tiles again even if cached.
    """

    def __init__(
        self,
        area: tuple[str | Path, str, str | None],
        cache_dir: str | Path,
        output_dir: str | Path,
        output_name: str = "dem_13as",
        buffer_m: float = 1000.0,
        fill_with_1as: bool = True,
        clip_to_area: bool = True,
        block_size: int = 4096,
        project_to: tuple[str, float] | None = None,
        overwrite: bool = False,
    ) -> None:
        """Initializes and validates settings."""
        folder, file_name, layer = area
        self.area = (Path(folder), str(file_name),
                     str(layer) if layer else None)
        if not (self.area[0] / self.area[1]).exists():
            raise FileNotFoundError(
                f"Project area not found: {self.area[0] / self.area[1]}")
        self.cache_dir = Path(cache_dir)
        self.output_dir = Path(output_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_name = str(output_name)
        self.buffer_m = float(buffer_m)
        self.fill_with_1as = bool(fill_with_1as)
        self.clip_to_area = bool(clip_to_area)
        self.block_size = int(block_size)
        self.project_to = ((str(project_to[0]), float(project_to[1]))
                           if project_to else None)
        self.overwrite = bool(overwrite)

    def path(self, suffix: str) -> Path:
        """Returns an output path: <output_name><suffix>."""
        return self.output_dir / f"{self.output_name}{suffix}"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "area": [str(self.area[0]), self.area[1], self.area[2] or ""],
            "cache_dir": str(self.cache_dir),
            "output_dir": str(self.output_dir),
            "output_name": self.output_name,
            "buffer_m": self.buffer_m,
            "fill_with_1as": self.fill_with_1as,
            "clip_to_area": self.clip_to_area,
            "block_size": self.block_size,
            "project_to": list(self.project_to) if self.project_to else [],
            "overwrite": self.overwrite,
        }


# =============================================================================
# Builder
# =============================================================================


class DEMMosaicBuilder:
    """Downloads 3DEP tiles for a project area and writes the mosaic.

    Args:
        config: DEM settings.
    """

    def __init__(self, config: DEMConfig) -> None:
        """Initializes the builder."""
        self.config = config
        self.session = requests.Session()

    def run(self) -> dict[str, Any]:
        """Downloads, mosaics, and writes the QA report.

        Returns:
            JSON-compatible QA report.
        """
        cfg = self.config
        area = self._read_area()
        tiles = tiles_for(area)
        print(f"Project area touches {len(tiles)} one-degree tiles.")

        fine = {t: self._download("13", t) for t in
                tqdm(tiles, desc="1/3 arc-second tiles", unit="tile")}
        fine = {t: p for t, p in fine.items() if p is not None}

        coarse: dict[str, Path] = {}
        if cfg.fill_with_1as:
            gaps = [t for t in tiles
                    if t not in fine or has_gap(fine[t], area, t)]
            print(f"{len(gaps)} tiles need 1 arc-second fill "
                  f"({len(tiles) - len(fine)} missing at 1/3 arc-second).")
            for tile in tqdm(gaps, desc="1 arc-second tiles", unit="tile"):
                path = self._download("1", tile)
                if path is not None:
                    coarse[tile] = path

        stats = self._mosaic(area, list(fine.values()),
                             list(coarse.values()))
        report = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "tiles_in_area": tiles,
            "tiles_13as": sorted(fine),
            "tiles_1as_fill": sorted(coarse),
            "tiles_without_data": sorted(set(tiles) - set(fine)
                                         - set(coarse)),
            **stats,
            "dem": str(cfg.path(".tif")),
        }
        if cfg.project_to:
            report["projected"] = str(self._project())
        cfg.path("_qa.json").write_text(json.dumps(report, indent=2),
                                        encoding="utf-8")
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.path("_config.toml"))
        print(f"Wrote {cfg.path('.tif')} | {stats['pct_13as']}% 1/3 "
              f"arc-second, {stats['pct_1as']}% 1 arc-second, "
              f"{stats['pct_nodata']}% no data inside the area")
        return report

    # ------------------------------------------------------------------
    # Area and downloads
    # ------------------------------------------------------------------

    def _read_area(self) -> Any:
        """Dissolved, buffered project area in NAD83 geographic."""
        folder, file_name, layer = self.config.area
        gdf = (gpd.read_file(folder / file_name, layer=layer) if layer
               else gpd.read_file(folder / file_name))
        if gdf.crs is None:
            raise ValueError("Project area has no CRS.")
        geom = shapely.union_all(
            shapely.make_valid(gdf.to_crs("EPSG:5070").geometry.values))
        geom = geom.buffer(self.config.buffer_m)
        return gpd.GeoSeries([geom], crs="EPSG:5070").to_crs(
            GEO_CRS).iloc[0]

    def _download(self, res: str, tile: str) -> Path | None:
        """Downloads one tile's current version; None if it does not exist.

        Files are written to a temporary name and renamed when complete, so
        an interrupted download is never mistaken for a finished one.
        """
        target = self.config.cache_dir / res / f"USGS_{res}_{tile}.tif"
        if target.exists() and not self.config.overwrite:
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        url = TILE_URL.format(res=res, tile=tile)
        head = self.session.head(url, timeout=60)
        if head.status_code == 404:
            return None
        head.raise_for_status()
        part = target.with_suffix(".part")
        with self.session.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = int(response.headers.get("Content-Length", 0))
            with open(part, "wb") as handle, tqdm(
                total=total, unit="B", unit_scale=True, leave=False,
                desc=f"{res} {tile}",
            ) as bar:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    handle.write(chunk)
                    bar.update(len(chunk))
        if total and part.stat().st_size != total:
            part.unlink(missing_ok=True)
            raise IOError(f"Incomplete download: {url}")
        part.replace(target)
        return target

    # ------------------------------------------------------------------
    # Mosaic
    # ------------------------------------------------------------------

    def _mosaic(
        self,
        area: Any,
        fine: list[Path],
        coarse: list[Path],
    ) -> dict[str, Any]:
        """Writes the DEM and source rasters block by block."""
        cfg = self.config
        res = PRODUCTS["13"]
        # Output grid aligned to the 1/3 arc-second tile grid.
        minx, miny, maxx, maxy = area.bounds
        minx = math.floor(minx / res) * res
        maxy = math.ceil(maxy / res) * res
        width = int(math.ceil((maxx - minx) / res))
        height = int(math.ceil((maxy - miny) / res))
        transform = rasterio.transform.from_origin(minx, maxy, res, res)

        profile = dict(driver="GTiff", width=width, height=height, count=1,
                       crs=GEO_CRS, transform=transform, tiled=True,
                       blockxsize=512, blockysize=512, compress="deflate",
                       BIGTIFF="IF_SAFER")
        fine_src = [rasterio.open(p) for p in fine]
        coarse_src = [rasterio.open(p) for p in coarse]
        counts = np.zeros(3, np.int64)   # nodata, 1/3, 1 (inside the area)
        shapely.prepare(area)

        bs = cfg.block_size
        blocks = [(r, c) for r in range(0, height, bs)
                  for c in range(0, width, bs)]
        with rasterio.open(cfg.path(".tif"), "w", dtype="float32",
                           nodata=NODATA, predictor=3, **profile) as dem, \
             rasterio.open(cfg.path("_source.tif"), "w", dtype="uint8",
                           nodata=0, **profile) as src_out:
            for r0, c0 in tqdm(blocks, desc="Mosaic blocks", unit="block"):
                window = Window(c0, r0, min(bs, width - c0),
                                min(bs, height - r0))
                wt = rasterio.windows.transform(window, transform)
                bounds = rasterio.windows.bounds(window, transform)
                h, w = int(window.height), int(window.width)
                box = shapely.box(*bounds)
                if not area.intersects(box):
                    continue
                inside = (geometry_mask([area], out_shape=(h, w),
                                        transform=wt, invert=True)
                          if cfg.clip_to_area else np.ones((h, w), bool))

                out = np.full((h, w), NODATA, np.float32)
                source = np.zeros((h, w), np.uint8)
                block_fine = read_block(fine_src, bounds, res, (h, w),
                                        Resampling.nearest)
                if block_fine is not None:
                    ok = block_fine != NODATA
                    out[ok] = block_fine[ok]
                    source[ok] = 1
                gap = (source == 0) & inside
                if coarse_src and gap.any():
                    block_coarse = read_block(coarse_src, bounds, res,
                                              (h, w), Resampling.bilinear)
                    if block_coarse is not None:
                        ok = gap & (block_coarse != NODATA)
                        out[ok] = block_coarse[ok]
                        source[ok] = 2
                out[~inside] = NODATA
                source[~inside] = 0
                dem.write(out, 1, window=window)
                src_out.write(source, 1, window=window)
                counts += np.bincount(source[inside], minlength=3)[:3]

        for handle in fine_src + coarse_src:
            handle.close()
        total = max(int(counts.sum()), 1)
        return {
            "grid": {"crs": GEO_CRS, "cell_deg": res, "width": width,
                     "height": height},
            "pct_13as": round(100.0 * counts[1] / total, 2),
            "pct_1as": round(100.0 * counts[2] / total, 2),
            "pct_nodata": round(100.0 * counts[0] / total, 2),
        }

    def _project(self) -> Path:
        """Writes a projected copy of the mosaic (bilinear)."""
        from rasterio.warp import calculate_default_transform, reproject
        crs, cell = self.config.project_to
        source = self.config.path(".tif")
        target = self.config.path(f"_{crs.split(':')[-1]}.tif")
        with rasterio.open(source) as src:
            transform, width, height = calculate_default_transform(
                src.crs, crs, src.width, src.height, *src.bounds,
                resolution=cell)
            profile = src.profile.copy()
            profile.update(crs=crs, transform=transform, width=width,
                           height=height, BIGTIFF="IF_SAFER")
            with rasterio.open(target, "w", **profile) as dst:
                reproject(rasterio.band(src, 1), rasterio.band(dst, 1),
                          resampling=Resampling.bilinear,
                          src_nodata=NODATA, dst_nodata=NODATA,
                          num_threads=4, warp_mem_limit=2048)
        return target


# =============================================================================
# Helpers
# =============================================================================


def tiles_for(area: Any) -> list[str]:
    """Names of the 1-degree tiles (northwest-corner naming, for example
    n46w112 covers 45-46 N, 112-111 W) touching a geographic polygon."""
    minx, miny, maxx, maxy = area.bounds
    names = []
    for top in range(math.floor(miny) + 1, math.ceil(maxy) + 1):
        for west in range(math.floor(minx), math.ceil(maxx)):
            cell = shapely.box(west, top - 1, west + 1, top)
            if not area.intersects(cell):
                continue
            ns = f"n{top:02d}" if top > 0 else f"s{-top:02d}"
            ew = f"w{-west:03d}" if west < 0 else f"e{west:03d}"
            names.append(ns + ew)
    return sorted(names)


def has_gap(path: Path, area: Any, tile: str) -> bool:
    """True if a 1/3 arc-second tile has no data anywhere inside the area
    (checked on a decimated read, which is fast)."""
    with rasterio.open(path) as src:
        part = area.intersection(shapely.box(*src.bounds))
        if part.is_empty:
            return False
        window = from_bounds(*part.bounds, src.transform).round_offsets(
        ).round_lengths()
        window = window.intersection(Window(0, 0, src.width, src.height))
        step = 10
        h = max(1, int(window.height) // step)
        w = max(1, int(window.width) // step)
        data = src.read(1, window=window, out_shape=(h, w),
                        resampling=Resampling.nearest)
        wt = rasterio.windows.transform(window, src.transform) * \
            rasterio.Affine.scale(window.width / w, window.height / h)
        inside = geometry_mask([part], out_shape=(h, w), transform=wt,
                               invert=True)
        return bool(((data == NODATA) | ~np.isfinite(data))[inside].any())


def read_block(
    sources: list[Any],
    bounds: tuple[float, float, float, float],
    res: float,
    shape: tuple[int, int],
    resampling: Resampling,
) -> np.ndarray | None:
    """Mosaics the tiles overlapping a block onto the output grid."""
    left, bottom, right, top = bounds
    hits = [s for s in sources
            if not (s.bounds.right <= left or s.bounds.left >= right
                    or s.bounds.top <= bottom or s.bounds.bottom >= top)]
    if not hits:
        return None
    array, _ = merge(hits, bounds=bounds, res=res, nodata=NODATA,
                     resampling=resampling)
    block = array[0]
    if block.shape != shape:  # guard against rounding at block edges
        fixed = np.full(shape, NODATA, np.float32)
        h, w = min(shape[0], block.shape[0]), min(shape[1], block.shape[1])
        fixed[:h, :w] = block[:h, :w]
        block = fixed
    return block.astype(np.float32)


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Builds the DEM for the Montana HU4 project area."""
    config = DEMConfig(
        # Project-area polygon (for example the 13 HU4s, dissolved or not).
        area=(r"C:\Users\CND367\Documents\PRMS\shapefiles\MIHMS",
              "HydroMT_WBDHUC8.shp", None),
        cache_dir=r"C:\Users\CND367\Documents\PRMS\rasters\MIHMS\3DEP_tiles",
        output_dir=r"C:\Users\CND367\Documents\PRMS\rasters\MIHMS",
        output_name="mihms_dem_13as",
        buffer_m=1000.0,
        project_to=("EPSG:5070", 10.0),   # optional projected copy
    )
    DEMMosaicBuilder(config).run()


if __name__ == "__main__":
    main()