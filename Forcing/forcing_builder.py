"""Build the PRMS forcing files (prcp, tmax, tmin) for every HRU.

Steps
    1. Read the chosen source for a window around the basin (sources.py).
    2. Average the grid cells onto each HRU by overlap area.
    3. Adjust temperature for the difference between the HRU's elevation and
       the mean elevation of the cells it was averaged from. The rate comes
       from the source itself: for each calendar month, the slope of its mean
       temperature against cell elevation. Precipitation is not adjusted.
    4. Convert to inches and degrees F, check, and write.

Outputs (in ``output_dir``/<source>)
    prcp.nc, tmax.nc, tmin.nc    one variable each, on (time, nhm_id)
    forcing_basin_daily.csv      basin averages
    forcing_config.toml          settings snapshot
    forcing_qa.json              checks, annual totals, SNOTEL comparison
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import xarray as xr
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely import box

from snotel import compare_with_snotel
from sources import SOURCES

MM_PER_INCH = 25.4
VARIABLES = ("prcp", "tmax", "tmin")
UNITS = {"prcp": "inches", "tmax": "degF", "tmin": "degF"}


class ForcingConfig:
    """Stores forcing settings.

    Args:
        domain_dir: Folder holding the PRMS domain GeoPackage.
        domain_name: GeoPackage file name (layer ``prms_hrus``).
        parameter_dir: Folder holding a PRMS parameter file.
        parameter_name: Parameter file, for HRU order, IDs, and elevation.
        dem_dir: Folder holding the DEM.
        dem_name: DEM in meters, for grid-cell elevations.
        output_dir: Folder for the outputs; the source name is added.
        cache_dir: Folder for downloaded pieces.
        source: ``nldas3`` or ``gridmet``.
        start: First day (YYYY-MM-DD).
        end: Last day (YYYY-MM-DD).
        elevation_adjust: Adjust temperature for elevation (step 3).
        workers: Downloads at the same time (NLDAS-3).
        snotel_check: Compare the source with SNOTEL stations nearby.
        margin_deg: Margin read around the basin.
        area_crs: Equal-area CRS for the overlap weights.
    """

    def __init__(
        self,
        domain_dir: Path,
        domain_name: str,
        parameter_dir: Path,
        parameter_name: str,
        dem_dir: Path,
        dem_name: str,
        output_dir: Path,
        cache_dir: Path,
        source: str = "nldas3",
        start: str = "2015-10-01",
        end: str = "2023-09-30",
        elevation_adjust: bool = True,
        workers: int = 8,
        snotel_check: bool = True,
        margin_deg: float = 0.05,
        area_crs: str = "EPSG:5070",
    ) -> None:
        if source not in SOURCES:
            raise ValueError(f"source must be one of {sorted(SOURCES)}.")

        self.domain_path = Path(domain_dir) / domain_name
        self.parameter_path = Path(parameter_dir) / parameter_name
        self.dem_path = Path(dem_dir) / dem_name
        self.output_dir = Path(output_dir) / source
        self.cache_dir = Path(cache_dir)
        self.source = source
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end)
        self.elevation_adjust = bool(elevation_adjust)
        self.workers = int(workers)
        self.snotel_check = bool(snotel_check)
        self.margin_deg = float(margin_deg)
        self.area_crs = area_crs

        for path in (self.domain_path, self.parameter_path, self.dem_path):
            if not path.exists():
                raise FileNotFoundError(f"Input not found: {path}")

        limits = SOURCES[source]
        if self.end < self.start:
            raise ValueError("end is before start.")
        if self.start < limits.first_day or (
                limits.last_day is not None and self.end > limits.last_day):
            raise ValueError(
                f"{source} covers {limits.first_day:%Y-%m-%d} to "
                f"{limits.last_day or 'about yesterday'}.")


class ForcingBuilder:
    """Builds, checks, and writes the HRU forcing files."""

    def __init__(self, config: ForcingConfig) -> None:
        self.config = config
        self.qa: dict[str, Any] = {}

    def run(self) -> dict[str, Any]:
        """Builds the forcing files; returns the QA report."""
        self._load_hrus()
        self._load_grid()
        self._load_cell_elevation()
        self._to_hrus()
        self._check()
        self._write()
        return self.qa

    # ------------------------------------------------------------------
    # Inputs
    # ------------------------------------------------------------------

    def _load_hrus(self) -> None:
        cfg = self.config
        hrus = gpd.read_file(cfg.domain_path, layer="prms_hrus").sort_values(
            "hru_id").reset_index(drop=True)
        parameters = xr.load_dataset(cfg.parameter_path)
        if not np.array_equal(hrus["hru_id"], parameters["nhm_id"]):
            raise ValueError(
                "The parameter file and the domain have different HRUs. "
                "Rerun Param_Builder.")
        self.hrus = hrus
        self.nhm_id = parameters["nhm_id"].to_numpy()
        self.hru_elev = parameters["hru_elev"].to_numpy()
        self.weight = (
            parameters["hru_area"] / parameters["hru_area"].sum()).to_numpy()

        west, south, east, north = hrus.to_crs("EPSG:4326").total_bounds
        m = cfg.margin_deg
        self.bounds = tuple(
            round(float(v), 4)
            for v in (west - m, south - m, east + m, north + m))

    def _load_grid(self) -> None:
        cfg = self.config
        source = SOURCES[cfg.source](workers=cfg.workers)
        self.day_definition = source.day_definition
        grid = source.load(cfg.start, cfg.end, self.bounds, cfg.cache_dir)
        # North at the top, west at the left.
        self.grid = grid.sortby("lat", ascending=False).sortby("lon")
        # Even spacing: coordinates stored in single precision would leave
        # gaps of about a meter between cells.
        for axis in ("lat", "lon"):
            old = self.grid[axis].to_numpy().astype("float64")
            even = np.linspace(old[0], old[-1], len(old))
            if np.abs(even - old).max() > 1e-4:
                raise ValueError(f"The grid's {axis} spacing is not even.")
            self.grid[axis] = even

        expected = pd.date_range(cfg.start, cfg.end)
        missing = expected.difference(pd.DatetimeIndex(self.grid["time"]))
        if len(missing):
            raise ValueError(
                f"{cfg.source} has no data for {len(missing)} day(s), from "
                f"{missing[0]:%Y-%m-%d} to {missing[-1]:%Y-%m-%d}. Choose an "
                "earlier end date.")
        self.grid = self.grid.sel(time=expected)
        self.time = expected
        self._fill_cells()

    def _fill_cells(self) -> None:
        """Fills cells that never have data (NLDAS-3 leaves out lake
        temperatures) from the nearest cell that does."""
        self.filled_cells = {}
        rows, cols = np.meshgrid(
            np.arange(self.grid.sizes["lat"]),
            np.arange(self.grid.sizes["lon"]), indexing="ij")
        points = np.c_[rows.ravel(), cols.ravel()]
        for name in VARIABLES:
            values = self.grid[name].to_numpy()
            flat = values.reshape(len(values), -1)
            gaps = np.isnan(flat)
            empty = gaps.all(axis=0)
            if (gaps.any(axis=0) & ~empty).any():
                raise ValueError(f"{name} has gaps on some days.")
            if empty.all():
                raise ValueError(f"{name} has no data in the window.")
            if empty.any():
                _, nearest = cKDTree(points[~empty]).query(points[empty])
                flat[:, empty] = flat[:, np.flatnonzero(~empty)[nearest]]
                self.grid[name] = (
                    ("time", "lat", "lon"), flat.reshape(values.shape))
            self.filled_cells[name] = int(empty.sum())

    def _transform(self) -> Any:
        lat, lon = self.grid["lat"].to_numpy(), self.grid["lon"].to_numpy()
        self.dy = float(np.abs(np.diff(lat)).mean())
        self.dx = float(np.diff(lon).mean())
        return from_origin(
            lon[0] - self.dx / 2, lat[0] + self.dy / 2, self.dx, self.dy)

    def _load_cell_elevation(self) -> None:
        """Averages the DEM over each grid cell; NaN outside the DEM."""
        shape = (self.grid.sizes["lat"], self.grid.sizes["lon"])
        elevation = np.full(shape, np.nan)
        with rasterio.open(self.config.dem_path) as dem:
            reproject(
                rasterio.band(dem, 1), elevation,
                dst_transform=self._transform(), dst_crs="EPSG:4326",
                dst_nodata=np.nan, resampling=Resampling.average)
        elevation[(elevation < -100) | (elevation > 9000)] = np.nan
        self.cell_elevation = elevation

    # ------------------------------------------------------------------
    # Grid to HRUs
    # ------------------------------------------------------------------

    def _overlap_weights(self) -> csr_matrix:
        """Returns the area share of each grid cell in each HRU."""
        lat, lon = self.grid["lat"].to_numpy(), self.grid["lon"].to_numpy()
        rows, cols = np.meshgrid(
            np.arange(len(lat)), np.arange(len(lon)), indexing="ij")
        x, y = lon[cols.ravel()], lat[rows.ravel()]
        cells = gpd.GeoSeries(
            box(x - self.dx / 2, y - self.dy / 2,
                x + self.dx / 2, y + self.dy / 2),
            crs="EPSG:4326").to_crs(self.config.area_crs)
        hrus = self.hrus.geometry.to_crs(self.config.area_crs)

        hru, cell = cells.sindex.query(hrus, predicate="intersects")
        area = hrus.iloc[hru].reset_index(drop=True).intersection(
            cells.iloc[cell].reset_index(drop=True)).area.to_numpy()
        weights = csr_matrix(
            (area, (hru, cell)), shape=(len(hrus), len(cells)))
        total = np.asarray(weights.sum(axis=1)).ravel()

        covered = total / hrus.area.to_numpy()
        if covered.min() < 0.999:
            raise ValueError(
                f"The grid covers only {covered.min():.1%} of some HRUs.")
        return csr_matrix(weights.multiply(1.0 / total[:, None]))

    def _monthly_lapse(self, name: str) -> np.ndarray:
        """Returns degrees C per meter for each calendar month, from the
        source's own mean temperature and the cell elevations."""
        use = np.isfinite(self.cell_elevation)
        z = self.cell_elevation[use]
        monthly = self.grid[name].groupby("time.month").mean("time")
        lapse = np.zeros(12)
        for month in monthly["month"].to_numpy():
            values = monthly.sel(month=month).to_numpy()[use]
            lapse[month - 1] = np.polyfit(z, values, 1)[0]
        # Between the dry adiabatic rate and a mild inversion.
        return np.clip(lapse, -0.0098, 0.002)

    def _to_hrus(self) -> None:
        cfg = self.config
        weights = self._overlap_weights()
        n = len(self.time)
        self.values = {
            name: (weights @ self.grid[name].to_numpy().reshape(n, -1).T).T
            for name in VARIABLES}

        # Mean elevation of the cells behind each HRU value.
        z = self.cell_elevation.ravel()
        known = np.isfinite(z)
        share = np.asarray(weights[:, known].sum(axis=1)).ravel()
        if share.min() < 0.5:
            raise ValueError("The DEM does not cover all HRUs.")
        source_elev = (weights[:, known] @ z[known]) / share
        difference = self.hru_elev - source_elev

        self.lapse = {}
        if cfg.elevation_adjust:
            month = self.time.month.to_numpy() - 1
            for name in ("tmax", "tmin"):
                lapse = self._monthly_lapse(name)
                self.lapse[name] = lapse
                self.values[name] += lapse[month][:, None] * difference[None]
        self.elevation_difference = difference

        self.values["prcp"] = self.values["prcp"] / MM_PER_INCH
        for name in ("tmax", "tmin"):
            self.values[name] = self.values[name] * 1.8 + 32.0

        # The separate adjustments can cross on days with little range.
        crossed = self.values["tmin"] > self.values["tmax"]
        self.crossed = int(crossed.sum())
        if self.crossed:
            low = np.minimum(self.values["tmin"], self.values["tmax"])
            high = np.maximum(self.values["tmin"], self.values["tmax"])
            self.values["tmin"], self.values["tmax"] = low, high

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _check(self) -> None:
        limits = {"prcp": (0.0, 15.0), "tmax": (-60.0, 120.0),
                  "tmin": (-75.0, 100.0)}
        for name, (low, high) in limits.items():
            v = self.values[name]
            if not np.isfinite(v).all():
                raise ValueError(f"{name} has missing values.")
            if v.min() < low - 1e-6 or v.max() > high:
                raise ValueError(
                    f"{name} is outside {low} to {high} {UNITS[name]}: "
                    f"{v.min():.2f} to {v.max():.2f}.")
        self.values["prcp"] = np.maximum(self.values["prcp"], 0.0)

        self.basin = pd.DataFrame(
            {k: v @ self.weight for k, v in self.values.items()},
            index=pd.Index(self.time, name="date"))
        water_year = self.time.year + (self.time.month >= 10)
        annual = self.basin["prcp"].groupby(water_year).agg(["sum", "size"])
        monthly = self.basin.groupby(self.time.month).mean()

        self.qa = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source": self.config.source,
            "day_definition": self.day_definition,
            "first_day": f"{self.time[0]:%Y-%m-%d}",
            "last_day": f"{self.time[-1]:%Y-%m-%d}",
            "grid_cells_in_window": int(self.cell_elevation.size),
            "cells_filled_from_nearest": self.filled_cells,
            "elevation_difference_m_p5_p95": [
                round(float(v), 1) for v in
                np.percentile(self.elevation_difference, [5, 95])],
            "lapse_C_per_km_by_month": {
                k: [round(float(1000 * x), 1) for x in v]
                for k, v in self.lapse.items()},
            "tmin_tmax_swapped": self.crossed,
            "basin_precip_in_by_full_water_year": {
                int(y): round(float(r["sum"]), 2)
                for y, r in annual.iterrows() if r["size"] >= 365},
            "basin_monthly_mean_tmax_F": [
                round(float(v), 1) for v in monthly["tmax"]],
            "basin_monthly_mean_tmin_F": [
                round(float(v), 1) for v in monthly["tmin"]],
        }
        if self.config.snotel_check:
            try:
                self.qa["snotel"] = compare_with_snotel(
                    self.grid, self.cell_elevation)
            except (OSError, ValueError, KeyError) as error:
                self.qa["snotel"] = f"comparison failed: {error}"

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def _write(self) -> None:
        cfg = self.config
        out = cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)

        for name in VARIABLES:
            partial = out / f"{name}.part"
            xr.Dataset(
                {name: (("time", "nhm_id"), self.values[name],
                        {"units": UNITS[name]})},
                coords={"time": self.time, "nhm_id": self.nhm_id},
                attrs={"source": cfg.source,
                       "day_definition": self.day_definition,
                       "created_utc": self.qa["created_utc"]},
            ).to_netcdf(partial, encoding={
                name: {"zlib": True, "complevel": 1},
                "time": {"units": "days since 1970-01-01"}})
            partial.replace(out / f"{name}.nc")

        self.basin.round(4).to_csv(out / "forcing_basin_daily.csv")
        settings = {
            k: v if isinstance(v, (bool, int, float)) else str(v)
            for k, v in vars(cfg).items()}
        (out / "forcing_config.toml").write_text(
            "".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items())
            + f"created_utc = {json.dumps(self.qa['created_utc'])}\n",
            encoding="utf-8")
        (out / "forcing_qa.json").write_text(
            json.dumps(self.qa, indent=2), encoding="utf-8")
