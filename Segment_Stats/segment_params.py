"""Build the PRMS channel parameters for every stream segment.

Reads ``prms_hrus`` and ``prms_segments`` from ``build_domain_tables.py`` and
makes the parameters pywatershed's PRMSChannel needs beyond the network:

    seg_slope   NHDPlus HR slope. Segments flatter than
                ``smooth_below_slope`` take the length-weighted mean slope of
                the channel around them (``smooth_length_m`` long), then
                ``min_slope`` is the floor.
    seg_depth   mean bankfull depth (m), from a regional curve on drainage
                area and basin mean annual precipitation, times
                ``depth_factor``.
    mann_n      Manning's n from ``roughness_method``, limited to ``n_range``.
    x_coef, segment_type, segment_flow_init, obsin_segment, obsout_segment
                constants.

Drainage area and basin precipitation are added up here from the HRUs through
the routed network, so they match the model.

pywatershed turns these into a travel time, K = length / velocity, with
velocity = depth^(2/3) * slope^(1/2) / n, and limits K to 0.01-24 hours. The
same K is reported here as ``travel_time_hr``.

Outputs (in ``output_dir``)
    segment_parameters.nc        PRMS parameters on nsegment
    segment_stats.csv            parameters plus diagnostics and qa_flag
    segment_stats.gpkg           the same, as a map layer
    segment_params_config.toml   settings snapshot
    segment_params_qa.json       checks and counts
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
import xarray as xr

from channel_geometry import CURVES, KM2_PER_MI2, hydraulic_radius
from precipitation import hru_precipitation
from roughness import METHODS, TESTED_RANGES, manning_n, manning_velocity


class SegmentParamsConfig:
    """Stores segment-parameter settings.

    Args:
        domain_dir: Folder holding the PRMS domain GeoPackage.
        domain_name: GeoPackage file name.
        output_dir: Folder for the outputs, created if needed.
        precip_raster: Mean annual precipitation raster (millimeters).
        roughness_method: ``jarrett``, ``riggs``, or ``constant``.
        constant_n: Manning's n for the ``constant`` method.
        n_range: Smallest and largest Manning's n allowed.
        regional_curve: Name of a curve in ``channel_geometry.CURVES``.
        depth_factor: Multiplier on bankfull depth, for local adjustment.
        smooth_below_slope: Segments flatter than this are smoothed.
        smooth_length_m: Channel length averaged when smoothing.
        min_slope: Smallest slope allowed after smoothing.
        x_coef: Muskingum routing weight.
    """

    def __init__(
        self,
        domain_dir: Path,
        domain_name: str,
        output_dir: Path,
        precip_raster: Path,
        roughness_method: str = "jarrett",
        constant_n: float = 0.04,
        n_range: tuple[float, float] = (0.02, 0.15),
        regional_curve: str = "lawlor_2004_western_montana",
        depth_factor: float = 1.0,
        smooth_below_slope: float = 0.001,
        smooth_length_m: float = 2000.0,
        min_slope: float = 0.0001,
        x_coef: float = 0.2,
    ) -> None:
        if roughness_method not in (*METHODS, "constant"):
            raise ValueError(
                f"roughness_method must be one of "
                f"{sorted([*METHODS, 'constant'])}."
            )
        if regional_curve not in CURVES:
            raise ValueError(f"regional_curve must be in {sorted(CURVES)}.")
        if not 0 < n_range[0] < n_range[1]:
            raise ValueError("n_range must be (small, large), both positive.")
        if min_slope <= 0 or depth_factor <= 0 or smooth_length_m <= 0:
            raise ValueError(
                "min_slope, depth_factor, and smooth_length_m must be "
                "positive.")
        if not 0 <= x_coef <= 0.5:
            raise ValueError("x_coef must be between 0 and 0.5.")

        self.domain_dir = Path(domain_dir)
        self.domain_name = str(domain_name)
        self.output_dir = Path(output_dir)
        self.precip_raster = Path(precip_raster)
        self.roughness_method = roughness_method
        self.constant_n = float(constant_n)
        self.n_range = (float(n_range[0]), float(n_range[1]))
        self.regional_curve = regional_curve
        self.depth_factor = float(depth_factor)
        self.smooth_below_slope = float(smooth_below_slope)
        self.smooth_length_m = float(smooth_length_m)
        self.min_slope = float(min_slope)
        self.x_coef = float(x_coef)

        for path in (self.domain_path, self.precip_raster):
            if not path.exists():
                raise FileNotFoundError(f"Input not found: {path}")

    @property
    def domain_path(self) -> Path:
        """Full path of the domain GeoPackage."""
        return self.domain_dir / self.domain_name


class SegmentParamsBuilder:
    """Builds, checks, and writes the PRMS segment parameters."""

    def __init__(self, config: SegmentParamsConfig) -> None:
        self.config = config
        self.table: gpd.GeoDataFrame
        self.order: list[int] = []
        self.qa: dict[str, Any] = {}

    def run(self) -> gpd.GeoDataFrame:
        """Builds and writes the parameters; returns the segment table."""
        self._load()
        self._accumulate()
        self._slope()
        self._geometry_and_roughness()
        self._check()
        self._write()
        return self.table

    def _load(self) -> None:
        path = self.config.domain_path
        self.hrus = gpd.read_file(path, layer="prms_hrus")
        table = gpd.read_file(path, layer="prms_segments").sort_values(
            "segment_id").reset_index(drop=True)
        n = len(table)

        if table["segment_id"].astype(int).tolist() != list(range(1, n + 1)):
            raise ValueError("segment_id must run 1..n with no gaps.")

        self.table = table
        # Zero-based; -1 is the outlet.
        self.down = table["to_segment_id"].to_numpy(dtype=int) - 1

        graph = nx.DiGraph()
        graph.add_nodes_from(range(n))
        graph.add_edges_from(
            (i, int(d)) for i, d in enumerate(self.down) if d >= 0)
        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("The segment network contains a loop.")
        self.order = list(nx.topological_sort(graph))

    def _accumulate(self) -> None:
        """Adds up drainage area and precipitation from the HRUs."""
        n = len(self.table)
        area = self.hrus.geometry.area.to_numpy() / 1e6
        precip = hru_precipitation(self.hrus, self.config.precip_raster)
        segment = self.hrus["hru_segment"].to_numpy(dtype=int) - 1

        total_area = np.bincount(segment, weights=area, minlength=n)
        total_volume = np.bincount(segment, weights=area * precip, minlength=n)

        for i in self.order:
            if self.down[i] >= 0:
                total_area[self.down[i]] += total_area[i]
                total_volume[self.down[i]] += total_volume[i]

        # A few connector segments have no HRU above them; they take the
        # values of the next segment downstream.
        for i in reversed(self.order):
            if total_area[i] <= 0:
                if self.down[i] < 0:
                    raise ValueError("The outlet has no drainage area.")
                total_area[i] = total_area[self.down[i]]
                total_volume[i] = total_volume[self.down[i]]

        self.table["drainage_area_km2"] = total_area
        self.table["basin_precip_in"] = total_volume / total_area

    def _slope(self) -> None:
        """Smooths near-flat segments along the channel, then applies the
        floor."""
        cfg = self.config
        raw = self.table["slope"].to_numpy(dtype=float)
        length = self.table["seg_length_m"].to_numpy(dtype=float)
        area = self.table["drainage_area_km2"].to_numpy()

        if not (np.isfinite(raw).all() and np.isfinite(length).all()):
            raise ValueError("Segments have missing slope or length.")

        # Main channel upstream: the tributary with the largest area.
        upstream = np.full(len(raw), -1)
        for i, d in enumerate(self.down):
            if d >= 0 and (upstream[d] < 0 or area[i] > area[upstream[d]]):
                upstream[d] = i

        smooth = raw < cfg.smooth_below_slope
        slope = raw.copy()

        for i in np.flatnonzero(smooth):
            members, up, dn = [i], upstream[i], self.down[i]
            while length[members].sum() < cfg.smooth_length_m and (
                    up >= 0 or dn >= 0):
                if up >= 0:
                    members.append(up)
                    up = upstream[up]
                if dn >= 0:
                    members.append(dn)
                    dn = self.down[dn]
            slope[i] = np.average(raw[members], weights=length[members])

        floored = slope < cfg.min_slope
        self.table["slope_raw"] = raw
        self.table["slope_smoothed"] = smooth
        self.table["slope_floored"] = floored
        self.table["seg_slope"] = np.maximum(slope, cfg.min_slope)

    def _geometry_and_roughness(self) -> None:
        cfg, t = self.config, self.table
        curve = CURVES[cfg.regional_curve]()
        slope = t["seg_slope"].to_numpy()

        width, depth = curve.size(t["drainage_area_km2"], t["basin_precip_in"])
        depth = depth * cfg.depth_factor
        radius = hydraulic_radius(width, depth)

        n = manning_n(
            cfg.roughness_method, slope, radius, width * depth,
            cfg.constant_n)
        limited = np.clip(n, *cfg.n_range)

        t["bankfull_width_m"] = width
        t["seg_depth"] = depth
        t["mann_n_unlimited"] = n
        t["mann_n"] = limited

        # pywatershed uses depth in place of hydraulic radius.
        velocity = manning_velocity(limited, depth, slope)
        t["velocity_m_s"] = velocity
        t["travel_time_hr"] = np.clip(
            t["seg_length_m"] / (velocity * 3600.0), 0.01, 24.0)

        area_mi2 = t["drainage_area_km2"] / KM2_PER_MI2
        low, high = curve.area_range_mi2
        flags = {
            "slope_smoothed": t["slope_smoothed"],
            "slope_floored": t["slope_floored"],
            "area_below_curve": area_mi2 < low,
            "area_above_curve": area_mi2 > high,
            "n_limited": n != limited,
        }
        tested = TESTED_RANGES.get(cfg.roughness_method)
        if tested:
            flags["outside_roughness_range"] = (
                (slope < tested["slope"][0]) | (slope > tested["slope"][1])
                | (radius < tested["radius_m"][0])
                | (radius > tested["radius_m"][1]))

        self.flags = {k: np.asarray(v, dtype=bool) for k, v in flags.items()}
        t["qa_flag"] = [
            ";".join(k for k, v in self.flags.items() if v[i]) or "ok"
            for i in range(len(t))]

    def _check(self) -> None:
        cfg, t = self.config, self.table
        for column in ("seg_slope", "seg_depth", "mann_n"):
            values = t[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"{column} has missing or invalid values.")

        def spread(column: str) -> list[float]:
            return [float(f"{v:.4g}") for v in
                    t[column].quantile([0, 0.05, 0.5, 0.95, 1])]

        # Travel time down the longest path to the outlet.
        hours = t["travel_time_hr"].to_numpy()
        longest = hours.copy()
        for i in self.order:
            if self.down[i] >= 0:
                d = self.down[i]
                longest[d] = max(longest[d], longest[i] + hours[d])
        outlet = int(np.flatnonzero(self.down < 0)[0])

        self.qa = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "nsegment": int(len(t)),
            "roughness_method": cfg.roughness_method,
            "regional_curve": cfg.regional_curve,
            "outlet_area_km2": round(
                float(t["drainage_area_km2"].iloc[outlet]), 2),
            "outlet_precip_in": round(
                float(t["basin_precip_in"].iloc[outlet]), 2),
            "outlet_depth_m": round(float(t["seg_depth"].iloc[outlet]), 3),
            "outlet_mann_n": round(float(t["mann_n"].iloc[outlet]), 4),
            "outlet_velocity_m_s": round(
                float(t["velocity_m_s"].iloc[outlet]), 3),
            "longest_travel_time_hr": round(float(longest[outlet]), 2),
            "segments_over_1_hr": int((hours >= 1).sum()),
            "min_p5_median_p95_max": {
                c: spread(c) for c in (
                    "seg_slope", "seg_depth", "mann_n", "velocity_m_s",
                    "travel_time_hr", "basin_precip_in")},
            "flag_counts": {k: int(v.sum()) for k, v in self.flags.items()},
        }

    def _write(self) -> None:
        cfg, t = self.config, self.table
        out = cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)
        n = len(t)

        def real(values: Any) -> tuple[str, np.ndarray]:
            return ("nsegment", np.asarray(values, dtype="float64"))

        def integer(values: Any) -> tuple[str, np.ndarray]:
            return ("nsegment", np.asarray(values, dtype="int64"))

        xr.Dataset(
            {
                "nhm_seg": integer(t["source_id"].astype("int64")),
                "seg_slope": real(t["seg_slope"]),
                "seg_depth": real(t["seg_depth"]),
                "mann_n": real(t["mann_n"]),
                "x_coef": real(np.full(n, cfg.x_coef)),
                "segment_type": integer(np.zeros(n)),
                "segment_flow_init": real(np.zeros(n)),
                "obsin_segment": integer(np.zeros(n)),
                "obsout_segment": integer(np.zeros(n)),
            },
            attrs={"source": str(cfg.domain_path),
                   "roughness_method": cfg.roughness_method,
                   "created_utc": self.qa["created_utc"]},
        ).set_coords("nhm_seg").to_netcdf(out / "segment_parameters.nc")

        columns = [
            "segment_id", "to_segment_id", "source_id", "source_name",
            "stream_order", "seg_length_m", "drainage_area_km2",
            "basin_precip_in", "slope_raw", "seg_slope", "bankfull_width_m",
            "seg_depth", "mann_n_unlimited", "mann_n", "velocity_m_s",
            "travel_time_hr", "qa_flag"]
        t[columns].to_csv(out / "segment_stats.csv", index=False)
        gpkg = out / "segment_stats.gpkg"
        gpkg.unlink(missing_ok=True)
        t[[*columns, "geometry"]].to_file(
            gpkg, layer="segment_stats", driver="GPKG")

        settings = {
            k: (str(v) if isinstance(v, Path)
                else list(v) if isinstance(v, tuple) else v)
            for k, v in vars(cfg).items()}
        settings["created_utc"] = self.qa["created_utc"]
        # json.dumps gives valid TOML for these strings, numbers, and lists.
        (out / "segment_params_config.toml").write_text(
            "".join(f"{k} = {json.dumps(v)}\n" for k, v in settings.items()),
            encoding="utf-8")
        (out / "segment_params_qa.json").write_text(
            json.dumps(self.qa, indent=2), encoding="utf-8")
