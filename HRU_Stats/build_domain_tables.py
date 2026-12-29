"""Build the PRMS HRU, segment, and cascade tables from Domain_Builder output.

Reads ``domain_catchments`` and ``model_segments`` and writes the spatial
part of a pywatershed parameter set. Climate, land-surface, soil, and
channel-hydraulic parameters are added by later steps.

Cascading flow
    Every HRU gets one cascade link carrying all of its area:

        HRU with its own flowline     -> its own segment
        HRU without a flowline        -> the next HRU (to_catchment_id)
        HRU draining to a sink        -> the next HRU, ending at the sink
        retained sink                 -> no link (swale: ET and groundwater)

    Groundwater links (gw_*) are the same, except that a sink's groundwater
    goes to the nearest segment in its HUC12. pywatershed's groundwater
    cascades (cascadegw_flag = 1) reject a reservoir that has no link.

Two parameter files are written, because sinks are declared differently:

    domain_cascade.nc     cascade_flag = 1. Sinks are hru_type 1 with no
                          cascade link; the cascade preprocessor changes them
                          to swales (3), as PRMS does. Declaring them 3 here
                          makes the groundwater cascade setup fail.
    domain_no_cascade.nc  pywatershed 3.0. Sinks are hru_type 3 and HRUs
                          drain straight to hru_segment.

A sink's ``hru_segment`` is its groundwater segment. A swale makes no surface
runoff or interflow, so only groundwater follows it. HRUs that drain to a
sink use that sink's segment; without cascades their runoff goes there too.

Lakes are not used: pywatershed's cascade classes reject hru_type 2.

Outputs (in ``output_dir``)
    domain_cascade.nc, domain_no_cascade.nc
    hru_table.csv, segment_table.csv, cascade_table.csv   IDs and crosswalk
    prms_domain.gpkg            prms_hrus, prms_segments, cascade_links
    domain_tables_config.toml   settings snapshot
    domain_tables_qa.json       checks and counts

    python build_domain_tables.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Use the conda environment's PROJ database, before GIS imports (same reason
# as Domain_Builder/NHD_PlusHR.py). Skipped where that folder does not exist.
_PROJ_DIR = Path(sys.prefix) / "Library" / "share" / "proj"
if (_PROJ_DIR / "proj.db").exists():
    os.environ["PROJ_LIB"] = str(_PROJ_DIR)
    os.environ["PROJ_DATA"] = str(_PROJ_DIR)

import geopandas as gpd  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
import xarray as xr  # noqa: E402
from shapely.geometry import LineString  # noqa: E402

SQ_M_PER_ACRE = 4046.8564224
CUBIC_FT_PER_ACRE_INCH = 43560.0 / 12.0

LAND = 1
SWALE = 3

SINK_STATUS = "sink_retained"


# =============================================================================
# Settings
# =============================================================================

# Same folder and GeoPackage as DATA_DIR and GPKG_NAME in
# Domain_Builder/main.py.
DOMAIN_DIR = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal")
DOMAIN_NAME = "upper_gal_domain.gpkg"

OUTPUT_DIR = DOMAIN_DIR / "PRMS_Tables"

# Drainage area at the outlet gage, for the area check (USGS 06043500:
# 819 mi2). None skips the check.
GAGE_AREA_KM2: float | None = 2121.2


# =============================================================================
# Builder
# =============================================================================


class DomainTablesConfig:
    """Stores settings for the PRMS domain tables.

    Args:
        domain_dir: Folder holding the Domain_Builder GeoPackage.
        domain_name: GeoPackage file name.
        output_dir: Folder for the tables, created if needed.
        catchment_layer: Finalized catchment layer; one HRU per row.
        segment_layer: Routed segment layer.
        gage_area_km2: Optional drainage area for the outlet area check.
        area_tolerance_pct: Largest allowed difference from it.
        work_crs: Projected CRS for areas and distances.
    """

    def __init__(
        self,
        domain_dir: Path,
        domain_name: str,
        output_dir: Path,
        catchment_layer: str = "domain_catchments",
        segment_layer: str = "model_segments",
        gage_area_km2: float | None = None,
        area_tolerance_pct: float = 1.0,
        work_crs: str = "EPSG:5070",
    ) -> None:
        self.domain_dir = Path(domain_dir)
        self.domain_name = domain_name
        self.output_dir = Path(output_dir)
        self.catchment_layer = catchment_layer
        self.segment_layer = segment_layer
        self.gage_area_km2 = gage_area_km2
        self.area_tolerance_pct = area_tolerance_pct
        self.work_crs = work_crs

        if not self.domain_path.exists():
            raise FileNotFoundError(f"Domain not found: {self.domain_path}")

    @property
    def domain_path(self) -> Path:
        """Full path of the domain GeoPackage."""
        return self.domain_dir / self.domain_name


class DomainTablesBuilder:
    """Builds and checks the PRMS HRU, segment, and cascade tables."""

    def __init__(self, config: DomainTablesConfig) -> None:
        self.config = config
        self.hrus: gpd.GeoDataFrame
        self.segments: gpd.GeoDataFrame
        self.cascades: pd.DataFrame
        self.n_repaired = 0
        self.qa: dict[str, Any] = {}

    def run(self) -> dict[str, Any]:
        """Builds, checks, and writes the tables; returns the QA report."""
        self._load()
        self._assign_sink_segments()
        self._build_cascades()
        self._check()
        self._write()
        return self.qa

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load(self) -> None:
        cfg = self.config
        hrus = gpd.read_file(cfg.domain_path, layer=cfg.catchment_layer)
        segments = gpd.read_file(cfg.domain_path, layer=cfg.segment_layer)
        hrus = hrus.to_crs(cfg.work_crs).sort_values("hru_id")
        segments = segments.to_crs(cfg.work_crs).sort_values("segment_id")

        for name, ids in (("hru_id", hrus["hru_id"]),
                          ("segment_id", segments["segment_id"])):
            if ids.astype(int).tolist() != list(range(1, len(ids) + 1)):
                raise ValueError(f"{name} must run 1..{len(ids)} with no gaps.")
        if not hrus["catchment_id"].is_unique:
            raise ValueError("catchment_id is not unique.")

        self.hrus = self._repair_polygons(hrus.reset_index(drop=True))
        self.segments = segments.reset_index(drop=True)

        h = self.hrus
        h["is_sink"] = (h["routing_status"] == SINK_STATUS).astype(int)
        h["own_segment"] = h["segment_id"].fillna(0).astype(int)
        index = dict(zip(h["catchment_id"], h["hru_id"].astype(int)))
        down = h["to_catchment_id"]
        unknown = down.notna() & ~down.isin(index)
        # The outlet HRU may name a catchment outside the domain.
        if (unknown & (h["own_segment"] == 0)).any():
            raise ValueError(
                "HRUs without a segment drain to catchments that are not in "
                f"the domain: {h.loc[unknown, 'catchment_id'].tolist()[:10]}"
            )
        h["down_hru"] = down.map(index).fillna(0).astype(int)

    def _repair_polygons(self, hrus: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Repairs invalid HRU polygons, which the HRU_Stats modules reject.

        Raises if a repair changes an HRU's area by more than 1 m2.
        """
        bad = ~hrus.geometry.is_valid
        self.n_repaired = int(bad.sum())
        if not self.n_repaired:
            return hrus

        before = hrus.loc[bad].geometry.area
        fixed = shapely.make_valid(
            hrus.loc[bad].geometry.to_numpy(),
            method="structure", keep_collapsed=False)
        hrus.loc[bad, "geometry"] = gpd.GeoSeries(
            fixed, index=hrus.index[bad], crs=hrus.crs)
        after = hrus.loc[bad].geometry
        changed = (after.area - before).abs() > 1.0
        polygonal = after.geom_type.isin(["Polygon", "MultiPolygon"])
        if changed.any() or not polygonal.all() or not after.is_valid.all():
            raise ValueError(
                "Polygon repair failed for HRUs "
                f"{hrus.loc[bad, 'hru_id'][changed | ~polygonal].tolist()}."
            )
        return hrus

    # ------------------------------------------------------------------
    # Sinks
    # ------------------------------------------------------------------

    def _assign_sink_segments(self) -> None:
        """Gives each sink the nearest segment in its HUC12 for groundwater,
        and passes it up to the HRUs that drain to the sink."""
        h, s = self.hrus, self.segments
        h["gw_segment"] = 0
        h["gw_segment_distance_m"] = np.nan

        # A segment belongs to the HUC12 of the HRU that owns it.
        own = h[h["own_segment"] > 0]
        huc_of = dict(zip(own["own_segment"], own["huc12"]))
        segment_huc = s["segment_id"].map(huc_of)

        for i in h.index[h["is_sink"] == 1]:
            candidates = s[segment_huc == h.at[i, "huc12"]]
            if candidates.empty:
                candidates = s
            distance = candidates.geometry.distance(h.at[i, "geometry"])
            nearest = distance.idxmin()
            h.at[i, "gw_segment"] = int(s.at[nearest, "segment_id"])
            h.at[i, "gw_segment_distance_m"] = round(
                float(distance.loc[nearest]), 1)

        # Follow each unresolved HRU down to its sink.
        h["hru_segment"] = h["hru_segment"].fillna(0).astype(int)
        by_id = h.set_index("hru_id")
        for i in h.index[h["hru_segment"] == 0]:
            node, seen = int(h.at[i, "hru_id"]), set()
            while node and node not in seen and not by_id.at[node, "is_sink"]:
                seen.add(node)
                node = int(by_id.at[node, "down_hru"])
            if not node or node in seen:
                raise ValueError(
                    f"HRU {h.at[i, 'hru_id']} reaches neither a segment nor "
                    "a retained sink."
                )
            h.at[i, "hru_segment"] = int(by_id.at[node, "gw_segment"])

    # ------------------------------------------------------------------
    # Cascades
    # ------------------------------------------------------------------

    def _build_cascades(self) -> None:
        """Builds one link per HRU, for surface and groundwater flow."""
        rows = []
        for r in self.hrus.itertuples():
            base = {"up_hru": int(r.hru_id), "catchment_id": r.catchment_id,
                    "down_hru": 0, "down_segment": 0, "fraction": 1.0}
            if r.is_sink:
                rows.append({**base, "kind": "groundwater",
                             "down_segment": int(r.gw_segment)})
                continue
            if r.own_segment > 0:
                base["down_segment"] = int(r.own_segment)
            else:
                base["down_hru"] = int(r.down_hru)
            rows.append({**base, "kind": "surface"})
            rows.append({**base, "kind": "groundwater"})
        self.cascades = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------

    def _check(self) -> None:
        """Checks the network and that all area arrives where it should."""
        h, s, cfg = self.hrus, self.segments, self.config
        acres = h.geometry.area / SQ_M_PER_ACRE
        h["hru_area"] = acres
        area = dict(zip(h["hru_id"], h.geometry.area / 1e6))

        outlets = s.loc[s["to_segment_id"] == 0, "segment_id"].tolist()
        if len(outlets) != 1:
            raise ValueError(f"Expected one outlet segment, found {outlets}.")

        delivered = {}
        for kind in ("surface", "groundwater"):
            links = self.cascades[self.cascades["kind"] == kind]
            graph = nx.DiGraph()
            graph.add_nodes_from(("h", int(i)) for i in h["hru_id"])
            graph.add_nodes_from(("s", int(i)) for i in s["segment_id"])
            graph.add_edges_from(
                (("s", int(a)), ("s", int(b)))
                for a, b in zip(s["segment_id"], s["to_segment_id"]) if b > 0)
            graph.add_edges_from(
                (("h", int(r.up_hru)),
                 ("s", int(r.down_segment)) if r.down_segment
                 else ("h", int(r.down_hru)))
                for r in links.itertuples())
            if not nx.is_directed_acyclic_graph(graph):
                raise ValueError(f"The {kind} cascades contain a loop.")
            total = {n: area.get(n[1], 0.0) if n[0] == "h" else 0.0
                     for n in graph}
            for node in nx.topological_sort(graph):
                for child in graph.successors(node):
                    total[child] += total[node]
            delivered[kind] = total[("s", int(outlets[0]))]

        all_area = sum(area.values())
        to_sinks = sum(
            area[i] for i in h.loc[
                h["routing_status"].isin([SINK_STATUS, "routed_to_sink"]),
                "hru_id"])
        if abs(delivered["groundwater"] - all_area) > 1e-3:
            raise ValueError("Groundwater links do not deliver all area.")
        if abs(delivered["surface"] + to_sinks - all_area) > 1e-3:
            raise ValueError("Surface links lose area other than sinks.")

        # Receivers much smaller than what drains onto them wet up quickly.
        inner = self.cascades[(self.cascades["kind"] == "surface")
                              & (self.cascades["down_hru"] > 0)]
        ratio = inner["up_hru"].map(area) / inner["down_hru"].map(area)

        self.qa = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "nhru": int(len(h)),
            "nsegment": int(len(s)),
            "outlet_segment": int(outlets[0]),
            "outlet_source_id": str(
                s.loc[s["to_segment_id"] == 0, "source_id"].iloc[0]),
            "total_area_km2": round(all_area, 3),
            "surface_area_to_outlet_km2": round(delivered["surface"], 3),
            "groundwater_area_to_outlet_km2": round(
                delivered["groundwater"], 3),
            "repaired_polygons": self.n_repaired,
            "sinks": int(h["is_sink"].sum()),
            "hrus_draining_to_sinks": int(
                (h["routing_status"] == "routed_to_sink").sum()),
            "sink_drainage_km2": round(to_sinks, 3),
            "max_sink_to_segment_m": float(
                h["gw_segment_distance_m"].max()) if h["is_sink"].any()
            else 0.0,
            "hrus_with_own_segment": int((h["own_segment"] > 0).sum()),
            "hru_to_hru_cascades": int(len(inner)),
            "hru_to_hru_area_km2": round(
                float(inner["up_hru"].map(area).sum()), 3),
            "receivers_10x_smaller": int((ratio > 10).sum()),
            "segments_without_hru": int(
                (~s["segment_id"].isin(h["own_segment"])).sum()),
            "segments_at_slope_floor": int((s["slope"] <= 1.001e-5).sum()),
        }
        if cfg.gage_area_km2 is not None:
            difference = 100 * (all_area / cfg.gage_area_km2 - 1)
            self.qa["gage_area_difference_pct"] = round(difference, 3)
            if abs(difference) > cfg.area_tolerance_pct:
                raise ValueError(
                    f"Domain area {all_area:.1f} km2 differs from the gage "
                    f"area {cfg.gage_area_km2:.1f} km2 by {difference:.2f} %."
                )

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _dataset(self, cascade: bool) -> xr.Dataset:
        """Returns the spatial parameters as a pywatershed dataset."""
        h, s = self.hrus, self.segments
        # Points inside each HRU, so odd shapes keep a latitude of their own.
        points = h.geometry.representative_point().to_crs("EPSG:4326")

        def integer(values: Any) -> np.ndarray:
            return np.asarray(values, dtype="int64")

        def real(values: Any) -> np.ndarray:
            return np.asarray(values, dtype="float64")

        sink = h["is_sink"].to_numpy() == 1
        hru_type = np.where(sink & (not cascade), SWALE, LAND)
        to_source = pd.to_numeric(s["to_source_id"], errors="coerce")
        # The outlet's downstream reach is outside the domain.
        to_source = to_source.where(s["to_segment_id"] > 0, 0).fillna(0)

        data = {
            "nhm_id": ("nhru", integer(h["hru_id"])),
            "hru_type": ("nhru", integer(hru_type)),
            "hru_area": ("nhru", real(h["hru_area"])),
            "hru_in_to_cf": (
                "nhru", real(h["hru_area"] * CUBIC_FT_PER_ACRE_INCH)),
            "hru_lat": ("nhru", real(points.y)),
            "hru_lon": ("nhru", real(points.x)),
            "hru_segment": ("nhru", integer(h["hru_segment"])),
            "nhm_seg": ("nsegment", integer(s["source_id"].astype("int64"))),
            "tosegment": ("nsegment", integer(s["to_segment_id"])),
            "tosegment_nhm": ("nsegment", integer(to_source)),
            "seg_length": ("nsegment", real(s["seg_length_m"])),
            "seg_slope": ("nsegment", real(s["slope"])),
        }
        if cascade:
            for kind, prefix, dim in (("surface", "hru", "ncascade"),
                                      ("groundwater", "gw", "ncascdgw")):
                c = self.cascades[self.cascades["kind"] == kind]
                data[f"{prefix}_up_id"] = (dim, integer(c["up_hru"]))
                data[f"{prefix}_down_id"] = (dim, integer(c["down_hru"]))
                data[f"{prefix}_strmseg_down_id"] = (
                    dim, integer(c["down_segment"]))
                data[f"{prefix}_pct_up"] = (dim, real(c["fraction"]))
            data["cascade_tol"] = ("scalar", real([5.0]))
            data["cascade_flg"] = ("scalar", integer([0]))
            data["circle_switch"] = ("scalar", integer([1]))
        # pywatershed labels its output with these two, read as coordinates.
        return xr.Dataset(
            data, attrs={"source": str(self.config.domain_path),
                         "created_utc": self.qa["created_utc"]}
        ).set_coords(["nhm_id", "nhm_seg"])

    def _cascade_lines(self) -> gpd.GeoDataFrame:
        """Returns the links that need review in GIS: HRU to HRU, and each
        sink's groundwater link."""
        h, s = self.hrus, self.segments
        point = dict(zip(h["hru_id"], h.geometry.representative_point()))
        line = dict(zip(s["segment_id"], s.geometry))
        c = self.cascades
        sinks = set(h.loc[h["is_sink"] == 1, "hru_id"])
        c = c[((c["kind"] == "surface") & (c["down_hru"] > 0))
              | ((c["kind"] == "groundwater") & c["up_hru"].isin(sinks))]
        geometry = [
            LineString([point[r.up_hru],
                        point[r.down_hru] if r.down_hru
                        else line[r.down_segment].interpolate(
                            line[r.down_segment].project(point[r.up_hru]))])
            for r in c.itertuples()]
        return gpd.GeoDataFrame(
            c.reset_index(drop=True), geometry=geometry, crs=h.crs)

    def _write(self) -> None:
        cfg = self.config
        out = cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)

        for name, cascade in (("domain_cascade.nc", True),
                              ("domain_no_cascade.nc", False)):
            self._dataset(cascade).to_netcdf(out / name)

        h = self.hrus[[
            "hru_id", "catchment_id", "source_id", "parent_catchment_id",
            "huc12", "routing_status", "is_sink", "hru_segment",
            "own_segment", "down_hru", "gw_segment",
            "gw_segment_distance_m", "hru_area", "waterbody_frac",
            "geometry"]].rename(columns={"hru_area": "hru_area_acres"})
        s = self.segments[[
            "segment_id", "to_segment_id", "source_id", "to_source_id",
            "source_name", "stream_order", "seg_length_m", "slope",
            "min_elev_m", "max_elev_m", "natural_upstream_area_km2",
            "geometry"]]
        h.drop(columns="geometry").to_csv(out / "hru_table.csv", index=False)
        s.drop(columns="geometry").to_csv(
            out / "segment_table.csv", index=False)
        self.cascades.to_csv(out / "cascade_table.csv", index=False)

        gpkg = out / "prms_domain.gpkg"
        gpkg.unlink(missing_ok=True)
        h.to_file(gpkg, layer="prms_hrus", driver="GPKG")
        s.to_file(gpkg, layer="prms_segments", driver="GPKG")
        self._cascade_lines().to_file(
            gpkg, layer="cascade_links", driver="GPKG")

        settings = {
            "domain_dir": cfg.domain_dir, "domain_name": cfg.domain_name,
            "output_dir": cfg.output_dir,
            "catchment_layer": cfg.catchment_layer,
            "segment_layer": cfg.segment_layer,
            "gage_area_km2": cfg.gage_area_km2,
            "area_tolerance_pct": cfg.area_tolerance_pct,
            "work_crs": cfg.work_crs,
            "created_utc": self.qa["created_utc"],
        }
        # json.dumps gives valid TOML for these strings and numbers.
        (out / "domain_tables_config.toml").write_text(
            "".join(
                f"{k} = {json.dumps(str(v) if isinstance(v, Path) else v)}\n"
                for k, v in settings.items() if v is not None),
            encoding="utf-8")
        (out / "domain_tables_qa.json").write_text(
            json.dumps(self.qa, indent=2), encoding="utf-8")


def main() -> None:
    """Builds the tables with the settings above."""
    qa = DomainTablesBuilder(
        DomainTablesConfig(
            domain_dir=DOMAIN_DIR,
            domain_name=DOMAIN_NAME,
            output_dir=OUTPUT_DIR,
            gage_area_km2=GAGE_AREA_KM2,
        )
    ).run()
    for key, value in qa.items():
        print(f"  {key}: {value}")
    print(f"\nTables written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()