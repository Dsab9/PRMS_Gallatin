r"""Build the MIHMS routing table from finalized Domain_Builder domains.

Routing is a table lookup: each routing unit (an NHDPlus HR catchment or a
ditch piece) names the one unit it drains into. Everything was settled by
Domain_Builder (Finalize_Routing.py), so this script only reads the final
``domain_catchments`` layers, joins domains together, and writes the table
with the fields of the dataset it replaces:

    OBJECTID     object ID (esriFieldTypeOID), assigned on write
    ToCatchment  NHDPlusID of the downstream unit; NULL for a terminal
                 unit (a domain outlet leaving the dataset, a retained
                 sink, or an unresolved unit)
    NHDPlusID    the unit's ID: the NHDPlus HR catchment NHDPlusID, or
                 ``<parent NHDPlusID>_NN`` for a ditch piece
    Huc12ID      HUC12 containing the unit (Finalize_Routing.py's
                 assignment; ditch pieces carry the HUC12 they were cracked
                 into)
    Huc8ID       first 8 digits of Huc12ID

Rows are ordered by Huc8ID, Huc12ID, and NHDPlusID, so OBJECTIDs are
repeatable. Catchment polygons are written with the table by default
(``include_geometry``); without them the output is a plain table.
``extra_fields`` carries more ``domain_catchments`` columns if wanted.

Several domains (statewide build): pass ``domains``, a list of
(folder, GeoPackage name), one per HU4. Each HU4 was built on its own, so
its outlets have no downstream unit (the receiving flowline is in another
HU4 archive). With ``stitch_domains`` each outlet is linked to the unit it
drains into in another domain:

    1. The outlet unit's own segment (model_segments) ends at point P.
    2. A segment of another domain starting within ``stitch_snap_m`` of P
       is the receiving flowline; its catchment is the receiver.
    3. Otherwise the other domain's unit under P (within the snap
       distance, nearest first) is the receiver.

An outlet with no receiver (it leaves the dataset, for example where a
river leaves Montana) stays terminal. Stitched links are listed in
``database_qa/stitched_links.csv``, with a check that the receiver's HUC12
is the outlet HUC12's WBD ToHUC.

Outputs (``db_dir``):

    <db_name>                 File Geodatabase (``output_format = gdb``,
                              GDAL OpenFileGDB driver) or GeoPackage
                              (``gpkg``), one layer ``layer_name``
    database_qa/database_qa.json, database_config.toml
    database_qa/huc8_links.csv     HUC8-to-HUC8 links (the HUC8 model
                                   assemblage), with the units making them
    database_qa/stitched_links.csv cross-domain links added here
    database_qa/terminals.csv      units with NULL ToCatchment, by kind

QA checks (report): unique IDs, every ToCatchment is in the table, the
routing is a forest (no loops), ID lengths fit the 255-character fields,
lateral HUC12 exits (into a HUC12 other than WBD ToHUC; only those
Finalize_Routing could not fix should remain), and HUC8s draining into more
than one HUC8.

The GeoPackages are only read: the database builder never modifies a
domain.
"""

from __future__ import annotations

import json
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, TOML writer, column helpers).
from utils import lower_columns, write_toml

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyogrio
import shapely
from shapely.geometry import Point
from tqdm import tqdm


# =============================================================================
# Constants
# =============================================================================

# Output field names (the dataset being replaced) and their string width.
FIELDS = ("ToCatchment", "NHDPlusID", "Huc12ID", "Huc8ID")
ID_FIELD_WIDTH = 255

# routing_status values of units with no receiver that are not outlets.
SINK_STATUSES = ("sink_retained", "routed_to_sink")

OUTPUT_FORMATS = {"gdb": ("OpenFileGDB", ".gdb"), "gpkg": ("GPKG", ".gpkg")}


# =============================================================================
# Configuration
# =============================================================================


class DatabaseConfig:
    """Stores routing-table build settings.

    Args:
        data_dir: Folder containing the GeoPackage (single domain).
        gpkg_name: GeoPackage file name (single domain).
        domains: Several domains instead, as a list of
            (folder, GeoPackage name), for example one per HU4; they are
            combined into one table. Overrides data_dir and gpkg_name.
        db_dir: Folder for the output and its QA files. Created if missing.
            Defaults to ``data_dir``.
        db_name: Output name; the extension follows ``output_format``
            (``.gdb`` or ``.gpkg``) and is added if missing.
        output_format: ``gdb`` (File Geodatabase) or ``gpkg``.
        layer_name: Name of the routing layer or table.
        catchment_layer: Finalized catchment layer (Finalize_Routing.py).
        segment_layer: Model segment layer (for stitching domains).
        huc12_layer: HUC12 polygons with ``huc12`` and ``tohuc``.
        work_crs: Projected CRS the domains are read in.
        output_crs: CRS of the written geometry (None = ``work_crs``).
        include_geometry: Write catchment polygons with the table.
        simplify_m: Simplification tolerance (meters) for written polygons;
            0 keeps full detail.
        extra_fields: More ``domain_catchments`` columns to write, after
            the required fields (names as in the GeoPackage, lower case).
        stitch_domains: Link each domain's outlets to the unit they drain
            into in another domain (several domains only).
        stitch_snap_m: Distance within which a segment end and the next
            domain's segment start (or unit) count as connected.
        overwrite: Replace an existing output of the same name.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        gpkg_name: str | None = None,
        domains: list[tuple[str | Path, str]] | None = None,
        db_dir: str | Path | None = None,
        db_name: str = "mihms_routing.gdb",
        output_format: str = "gdb",
        layer_name: str = "Catchments",
        catchment_layer: str = "domain_catchments",
        segment_layer: str = "model_segments",
        huc12_layer: str = "prepared_huc12",
        work_crs: str = "EPSG:5070",
        output_crs: str | None = None,
        include_geometry: bool = True,
        simplify_m: float = 0.0,
        extra_fields: tuple[str, ...] = (),
        stitch_domains: bool = True,
        stitch_snap_m: float = 5.0,
        overwrite: bool = True,
    ) -> None:
        """Initializes and validates settings."""
        if domains:
            self.sources = [Path(folder) / str(name)
                            for folder, name in domains]
        elif data_dir is not None and gpkg_name is not None:
            self.sources = [Path(data_dir) / str(gpkg_name)]
        else:
            raise ValueError("Set data_dir and gpkg_name, or domains.")
        missing = [str(p) for p in self.sources if not p.exists()]
        if missing:
            raise FileNotFoundError(f"GeoPackage not found: {missing}")
        names = [p.parent.name for p in self.sources]
        if len(set(names)) != len(names):
            raise ValueError("Each domain must be in its own folder (the "
                             "folder name labels the domain).")
        self.data_dir = self.sources[0].parent
        self.gpkg_name = self.sources[0].name

        self.output_format = str(output_format).lower()
        if self.output_format not in OUTPUT_FORMATS:
            raise ValueError(f"output_format: one of {sorted(OUTPUT_FORMATS)}.")
        driver, extension = OUTPUT_FORMATS[self.output_format]
        if self.output_format == "gdb" and (
                driver not in pyogrio.list_drivers(write=True)):
            raise ValueError("This GDAL build cannot write File "
                             "Geodatabases; use output_format='gpkg'.")
        self.driver = driver
        self.db_dir = Path(db_dir) if db_dir is not None else self.data_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        name = str(db_name)
        if not name.lower().endswith(extension):
            name = Path(name).stem + extension
        self.db_name = name
        self.layer_name = str(layer_name)

        self.catchment_layer = str(catchment_layer)
        self.segment_layer = str(segment_layer)
        self.huc12_layer = str(huc12_layer)
        self.work_crs = str(work_crs)
        self.output_crs = str(output_crs) if output_crs else self.work_crs
        self.include_geometry = bool(include_geometry)
        self.simplify_m = float(simplify_m)
        self.extra_fields = tuple(str(f).lower() for f in extra_fields)
        self.stitch_domains = bool(stitch_domains)
        self.stitch_snap_m = float(stitch_snap_m)
        self.overwrite = bool(overwrite)

    @property
    def db_path(self) -> Path:
        """Returns the output path."""
        return self.db_dir / self.db_name

    @property
    def qa_dir(self) -> Path:
        """Returns the QA folder, beside the output."""
        return self.db_dir / "database_qa"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "domains": [str(p) for p in self.sources],
            "db_dir": str(self.db_dir),
            "db_name": self.db_name,
            "output_format": self.output_format,
            "layer_name": self.layer_name,
            "catchment_layer": self.catchment_layer,
            "segment_layer": self.segment_layer,
            "huc12_layer": self.huc12_layer,
            "work_crs": self.work_crs,
            "output_crs": self.output_crs,
            "include_geometry": self.include_geometry,
            "simplify_m": self.simplify_m,
            "extra_fields": list(self.extra_fields),
            "stitch_domains": self.stitch_domains,
            "stitch_snap_m": self.stitch_snap_m,
            "overwrite": self.overwrite,
        }


# =============================================================================
# Helpers
# =============================================================================


def _clean_id(value: Any) -> str | None:
    """Returns an ID as a non-empty string, or None."""
    if isinstance(value, str):
        return value.strip() or None
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value)


def _end_point(line: Any) -> Point | None:
    """Downstream end of a segment (NHDPlus HR lines run downstream)."""
    if line is None or line.is_empty:
        return None
    if line.geom_type == "MultiLineString":
        merged = shapely.line_merge(line)
        line = (merged if merged.geom_type == "LineString"
                else list(merged.geoms)[-1])
    return Point(line.coords[-1])


def _start_point(line: Any) -> Point | None:
    """Upstream end of a segment."""
    if line is None or line.is_empty:
        return None
    if line.geom_type == "MultiLineString":
        merged = shapely.line_merge(line)
        line = (merged if merged.geom_type == "LineString"
                else list(merged.geoms)[0])
    return Point(line.coords[0])


# =============================================================================
# Builder
# =============================================================================


class DatabaseBuilder:
    """Builds the MIHMS routing table.

    Args:
        config: Build settings.
    """

    def __init__(self, config: DatabaseConfig) -> None:
        """Initializes the builder."""
        self.config = config
        self.stitched = pd.DataFrame()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Builds and writes the routing table.

        Returns:
            JSON-compatible QA report.
        """
        units, segments, hucs = self._load()
        self._huc_fields(units, hucs)
        if self.config.stitch_domains and len(self.config.sources) > 1:
            self._stitch(units, segments, hucs)
        table = self._table(units)
        report, tables = self._report(units, table, hucs)
        self._write(table, report, tables)
        return report

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame,
                             gpd.GeoDataFrame]:
        """Reads every domain's units, segments, and HUC12s."""
        cfg = self.config
        frames: dict[str, list[gpd.GeoDataFrame]] = {
            "units": [], "segments": [], "hucs": []}
        for source in tqdm(cfg.sources, desc="Reading domains",
                           unit="domain", disable=len(cfg.sources) == 1):
            layers = {name for name, _ in pyogrio.list_layers(source)}
            for layer in (cfg.catchment_layer, cfg.huc12_layer):
                if layer not in layers:
                    raise ValueError(f"Layer {layer!r} not found in "
                                     f"{source}.")

            def read(layer: str) -> gpd.GeoDataFrame:
                return lower_columns(
                    gpd.read_file(source, layer=layer)).to_crs(cfg.work_crs)

            domain = source.parent.name
            c = read(cfg.catchment_layer)
            if "final_method" not in c.columns:
                tqdm.write(f"WARNING: {source} {cfg.catchment_layer} is not "
                           "from Finalize_Routing.py; run the finalize stage "
                           "so ditch pieces and HUC12 routing are settled.")
            c["domain"] = domain
            frames["units"].append(c)
            if cfg.segment_layer in layers:
                s = read(cfg.segment_layer)
                s["domain"] = domain
                frames["segments"].append(s)
            h = read(cfg.huc12_layer)
            frames["hucs"].append(h)

        def combine(items: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
            if not items:
                return gpd.GeoDataFrame(geometry=[], crs=cfg.work_crs)
            return gpd.GeoDataFrame(pd.concat(items, ignore_index=True),
                                    geometry="geometry", crs=cfg.work_crs)

        units = combine(frames["units"])
        segments = combine(frames["segments"])
        hucs = combine(frames["hucs"])

        for column in ("catchment_id", "to_catchment_id"):
            if column not in units.columns:
                raise KeyError(f"{cfg.catchment_layer} has no {column}.")
        units["catchment_id"] = units["catchment_id"].map(_clean_id)
        if units["catchment_id"].isna().any():
            raise ValueError("Units without a catchment_id.")
        duplicated = units["catchment_id"].duplicated()
        if duplicated.any():
            raise ValueError(
                f"{int(duplicated.sum())} units appear more than once (in "
                "two domains?), for example "
                f"{units.loc[duplicated, 'catchment_id'].iloc[0]}.")
        units["to_catchment_id"] = units["to_catchment_id"].map(_clean_id)
        units["stitched"] = 0
        units = units.set_index("catchment_id", drop=False)
        units.index.name = None

        hucs["huc12"] = hucs["huc12"].astype(str).str.strip()
        hucs = hucs.drop_duplicates("huc12").reset_index(drop=True)
        if "source_id" in segments.columns:
            segments["source_id"] = segments["source_id"].map(_clean_id)
        tqdm.write(f"Read {len(units):,} units from {len(cfg.sources)} "
                   "domain(s)")
        return units, segments, hucs

    # ------------------------------------------------------------------
    # HUC fields
    # ------------------------------------------------------------------

    @staticmethod
    def _huc_fields(units: gpd.GeoDataFrame, hucs: gpd.GeoDataFrame) -> None:
        """Huc12 from Finalize_Routing.py; representative point otherwise."""
        if "huc12" in units.columns:
            huc = units["huc12"].map(_clean_id)
        else:
            huc = pd.Series(None, index=units.index, dtype=object)
        missing = huc.isna()
        if missing.any():
            points = gpd.GeoDataFrame(
                geometry=units.loc[missing].geometry.representative_point(),
                crs=units.crs)
            joined = gpd.sjoin(points, hucs[["huc12", "geometry"]],
                               predicate="within", how="left")
            joined = joined[~joined.index.duplicated()]
            huc.loc[missing] = joined["huc12"]
            still = huc.isna()
            if still.any():
                near = gpd.sjoin_nearest(points.loc[still[still].index],
                                         hucs[["huc12", "geometry"]],
                                         how="left")
                near = near[~near.index.duplicated()]
                huc.loc[still] = near["huc12"]
        units["huc12"] = huc.astype(object)
        units["huc8"] = units["huc12"].map(
            lambda h: h[:8] if isinstance(h, str) and len(h) >= 8 else None)

    # ------------------------------------------------------------------
    # Stitching domains
    # ------------------------------------------------------------------

    def _stitch(
        self,
        units: gpd.GeoDataFrame,
        segments: gpd.GeoDataFrame,
        hucs: gpd.GeoDataFrame,
    ) -> None:
        """Links each domain outlet to its receiver in another domain."""
        cfg = self.config
        status = units.get("routing_status",
                           pd.Series("routed", index=units.index))
        outlets = units.index[units["to_catchment_id"].isna()
                              & (status == "routed")]
        if len(outlets) == 0 or segments.empty:
            tqdm.write("Stitching skipped: no outlets or no segments.")
            return

        tohuc = {h: str(t).strip() for h, t in
                 zip(hucs["huc12"], hucs.get("tohuc", [None] * len(hucs)))
                 if isinstance(t, str) and t.strip()}
        own = {sid: cid for cid, sid in zip(
            units["catchment_id"],
            units.get("source_id", units["catchment_id"]).map(_clean_id))}
        seg_by_source = {s: g for s, g in zip(segments["source_id"],
                                              segments.geometry)}
        seg_domain = segments["domain"].to_numpy()
        seg_source = segments["source_id"].to_numpy()
        starts = [_start_point(g) for g in segments.geometry]
        has_start = np.array([p is not None for p in starts])
        start_geoms = np.array(starts, dtype=object)[has_start]
        start_tree = shapely.STRtree(start_geoms)
        start_index = np.nonzero(has_start)[0]
        unit_tree = shapely.STRtree(units.geometry.values)
        unit_ids = units.index.to_numpy()
        unit_domain = units["domain"].to_numpy()
        area = segments.get("drainage_area_km2")
        seg_area = (pd.to_numeric(area, errors="coerce").fillna(0).to_numpy()
                    if area is not None else None)

        rows = []
        for u in tqdm(outlets, desc="Stitching domain outlets",
                      unit="outlet", disable=len(outlets) < 50):
            domain = units.at[u, "domain"]
            source = _clean_id(units.at[u, "source_id"]) if (
                "source_id" in units.columns) else u
            line = seg_by_source.get(source)
            point = _end_point(line)
            how, receiver, distance = "none", None, np.nan
            if point is not None:
                # 2. A segment of another domain starting at P.
                best = None
                for k in start_tree.query(point.buffer(cfg.stitch_snap_m)):
                    i = start_index[k]
                    if seg_domain[i] == domain:
                        continue
                    target = own.get(seg_source[i])
                    if target is None:
                        continue
                    d = point.distance(start_geoms[k])
                    rank = (d, -(seg_area[i] if seg_area is not None else 0))
                    if best is None or rank < best[0]:
                        best = (rank, target, d)
                if best is not None:
                    how, receiver, distance = "segment_start", best[1], best[2]
                else:
                    # 3. The other domain's unit under P.
                    best = None
                    for i in unit_tree.query(
                            point.buffer(cfg.stitch_snap_m)):
                        if unit_domain[i] == domain:
                            continue
                        d = units.geometry.values[i].distance(point)
                        if best is None or d < best[0]:
                            best = (d, unit_ids[i])
                    if best is not None:
                        how, receiver, distance = ("unit_at_end", best[1],
                                                   best[0])
            h = units.at[u, "huc12"]
            rh = units.at[receiver, "huc12"] if receiver else None
            rows.append({
                "outlet_id": u, "outlet_domain": domain,
                "outlet_huc12": h, "wbd_tohuc": tohuc.get(h, ""),
                "receiver_id": receiver or "",
                "receiver_domain": (units.at[receiver, "domain"]
                                    if receiver else ""),
                "receiver_huc12": rh or "",
                "method": how,
                "distance_m": round(float(distance), 3)
                if not np.isnan(distance) else None,
                "huc12_matches_wbd": int(bool(receiver) and (
                    rh == h or rh == tohuc.get(h))),
            })
            if receiver:
                units.at[u, "to_catchment_id"] = receiver
                units.at[u, "stitched"] = 1

        stitched = pd.DataFrame(rows)
        # A stitch must not close a loop (it should not, between domains).
        graph = nx.DiGraph()
        graph.add_edges_from((u, t) for u, t in
                             zip(units.index, units["to_catchment_id"])
                             if isinstance(t, str))
        undone = 0
        while True:
            try:
                cycle = nx.find_cycle(graph)
            except nx.NetworkXNoCycle:
                break
            u = next((a for a, _ in cycle if units.at[a, "stitched"] == 1),
                     None)
            if u is None:
                raise ValueError(f"Routing loop inside a domain: {cycle}")
            graph.remove_edge(u, units.at[u, "to_catchment_id"])
            units.at[u, "to_catchment_id"] = None
            units.at[u, "stitched"] = 0
            stitched.loc[stitched["outlet_id"] == u, "method"] = "loop_undone"
            undone += 1
        self.stitched = stitched
        n = int(units["stitched"].sum())
        tqdm.write(f"Stitched {n} of {len(outlets)} domain outlets "
                   f"({undone} undone to avoid loops)")

    # ------------------------------------------------------------------
    # Output table
    # ------------------------------------------------------------------

    def _table(self, units: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Builds the output table with the required field names."""
        cfg = self.config
        out = pd.DataFrame({
            "ToCatchment": units["to_catchment_id"].astype(object),
            "NHDPlusID": units["catchment_id"].astype(str),
            "Huc12ID": units["huc12"].astype(object),
            "Huc8ID": units["huc8"].astype(object),
        }, index=units.index)
        for field in cfg.extra_fields:
            if field not in units.columns:
                tqdm.write(f"extra field {field!r} not found; skipped.")
                continue
            if field in {"tocatchment", "nhdplusid", "huc12id", "huc8id"}:
                continue
            out[field] = units[field]
        out = out.where(pd.notna(out), None)
        if cfg.include_geometry:
            geometry = units.geometry
            if cfg.simplify_m > 0:
                geometry = geometry.simplify(cfg.simplify_m,
                                             preserve_topology=True)
            out = gpd.GeoDataFrame(out, geometry=geometry.values,
                                   crs=cfg.work_crs).to_crs(cfg.output_crs)
        out = out.sort_values(["Huc8ID", "Huc12ID", "NHDPlusID"],
                              na_position="last", kind="stable")
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # QA
    # ------------------------------------------------------------------

    def _report(
        self,
        units: gpd.GeoDataFrame,
        table: pd.DataFrame,
        hucs: gpd.GeoDataFrame,
    ) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
        """Checks the routing table and builds the report."""
        ids = set(table["NHDPlusID"])
        to = dict(zip(table["NHDPlusID"], table["ToCatchment"]))
        huc12 = dict(zip(table["NHDPlusID"], table["Huc12ID"]))
        huc8 = dict(zip(table["NHDPlusID"], table["Huc8ID"]))
        status = units.get("routing_status",
                           pd.Series("", index=units.index)).to_dict()
        tohuc = {h: str(t).strip() for h, t in
                 zip(hucs["huc12"], hucs.get("tohuc", [None] * len(hucs)))
                 if isinstance(t, str) and t.strip()}

        dangling = [u for u, t in to.items() if t is not None and t not in ids]
        graph = nx.DiGraph()
        graph.add_nodes_from(ids)
        graph.add_edges_from((u, t) for u, t in to.items()
                             if t is not None and t in ids)
        is_forest = nx.is_directed_acyclic_graph(graph)

        # Terminals by kind.
        terminal_rows = []
        for u, t in to.items():
            if t is not None:
                continue
            s = status.get(u, "")
            kind = ("sink" if s in SINK_STATUSES
                    else "outlet" if s == "routed" else "unresolved")
            terminal_rows.append({"NHDPlusID": u, "Huc12ID": huc12.get(u),
                                  "Huc8ID": huc8.get(u), "kind": kind,
                                  "routing_status": s})
        terminals = pd.DataFrame(terminal_rows, columns=[
            "NHDPlusID", "Huc12ID", "Huc8ID", "kind", "routing_status"])

        # HUC12 and HUC8 crossings.
        lateral = [u for u, t in to.items() if t in ids
                   and isinstance(huc12.get(u), str)
                   and isinstance(huc12.get(t), str)
                   and huc12[t] != huc12[u]
                   and huc12[t] != tohuc.get(huc12[u])]
        links: dict[tuple[str, str], list[str]] = defaultdict(list)
        for u, t in to.items():
            if t in ids and huc8.get(u) != huc8.get(t):
                links[(huc8.get(u) or "", huc8.get(t) or "")].append(u)
        huc8_links = pd.DataFrame([
            {"from_huc8": a, "to_huc8": b, "n_links": len(v),
             "NHDPlusIDs": ",".join(sorted(v))}
            for (a, b), v in sorted(links.items())],
            columns=["from_huc8", "to_huc8", "n_links", "NHDPlusIDs"])
        multi = (huc8_links.groupby("from_huc8")["to_huc8"].nunique()
                 if not huc8_links.empty else pd.Series(dtype=int))
        multi = multi[multi > 1]

        pieces = table["NHDPlusID"].str.contains("_", regex=False)
        width = max((len(str(v)) for v in table["NHDPlusID"]), default=0)
        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "domains": [str(p) for p in self.config.sources],
            "rows": int(len(table)),
            "rows_by_domain": {str(k): int(v) for k, v in
                               units["domain"].value_counts().items()},
            "ditch_pieces": int(pieces.sum()),
            "huc8_count": int(table["Huc8ID"].nunique()),
            "huc12_count": int(table["Huc12ID"].nunique()),
            "rows_without_huc12": int(table["Huc12ID"].isna().sum()),
            "terminal_counts": {str(k): int(v) for k, v in
                                terminals["kind"].value_counts().items()},
            "stitched_links": int(units["stitched"].sum()),
            "stitch_methods": (
                {str(k): int(v) for k, v in
                 self.stitched["method"].value_counts().items()}
                if not self.stitched.empty else {}),
            "stitched_huc12_not_wbd": (
                int(((self.stitched["receiver_id"] != "")
                     & (self.stitched["huc12_matches_wbd"] == 0)).sum())
                if not self.stitched.empty else 0),
            "dangling_to_catchment": int(len(dangling)),
            "routing_is_forest": bool(is_forest),
            "max_id_length": int(width),
            "ids_fit_field_width": bool(width <= ID_FIELD_WIDTH),
            "huc12_lateral_exits": int(len(lateral)),
            "huc8_links": int(len(huc8_links)),
            "huc8_draining_to_several_huc8": sorted(multi.index.tolist()),
        }
        if dangling:
            tqdm.write(f"WARNING: {len(dangling)} ToCatchment values are not "
                       f"in the table, for example {dangling[0]}.")
        if not is_forest:
            tqdm.write("WARNING: the routing has a loop.")
        if width > ID_FIELD_WIDTH:
            tqdm.write(f"WARNING: an ID is {width} characters, longer than "
                       f"the {ID_FIELD_WIDTH}-character field.")
        return report, {"terminals": terminals, "huc8_links": huc8_links}

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    def _write(
        self,
        table: pd.DataFrame,
        report: dict[str, Any],
        tables: dict[str, pd.DataFrame],
    ) -> None:
        """Writes the routing layer, QA tables, report, and snapshot."""
        cfg = self.config
        path = cfg.db_path
        if path.exists():
            if not cfg.overwrite:
                raise FileExistsError(f"{path} exists (overwrite=False).")
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()

        # Object ID field named OBJECTID in both formats (esriFieldTypeOID
        # in a File Geodatabase).
        options: dict[str, Any] = {"layer_options": {"FID": "OBJECTID"}}
        if isinstance(table, gpd.GeoDataFrame):
            pyogrio.write_dataframe(table, path, layer=cfg.layer_name,
                                    driver=cfg.driver, promote_to_multi=True,
                                    **options)
        else:
            pyogrio.write_dataframe(table, path, layer=cfg.layer_name,
                                    driver=cfg.driver, **options)

        cfg.qa_dir.mkdir(parents=True, exist_ok=True)
        tables["terminals"].to_csv(cfg.qa_dir / "terminals.csv", index=False)
        tables["huc8_links"].to_csv(cfg.qa_dir / "huc8_links.csv",
                                    index=False)
        self.stitched.to_csv(cfg.qa_dir / "stitched_links.csv", index=False)
        report["output"] = str(path)
        report["layer"] = cfg.layer_name
        (cfg.qa_dir / "database_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "database_config.toml")
        tqdm.write(f"Wrote {len(table):,} rows to {path} "
                   f"(layer {cfg.layer_name})")


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Builds the Gallatin (Logan) routing table."""
    config = DatabaseConfig(
        # Domain GeoPackage (input).
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        # Output location. Change to wherever it should live.
        db_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\MIHMS_routing\database"
        ),
        db_name="mihms_routing.gdb",
        output_format="gdb",
    )
    # Statewide alternative: one table from every HU4 domain built by
    # main_statewide.py (HU4_<code> folders with their GeoPackages); domain
    # outlets are stitched to the next HU4.
    #
    # build_dir = Path(r"C:\Users\CND367\Documents\PRMS\MIHMS_build")
    # config = DatabaseConfig(
    #     domains=[(folder, "nhdhr.gpkg")
    #              for folder in sorted(build_dir.glob("HU4_*"))
    #              if (folder / "nhdhr.gpkg").exists()],
    #     db_dir=Path(r"C:\Users\CND367\Documents\PRMS\MIHMS_database"),
    #     db_name="mihms_routing.gdb",
    # )

    report = DatabaseBuilder(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
