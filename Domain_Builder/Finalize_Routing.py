r"""Finalize the catchment routing into one tree for table-lookup routing.

The statewide model is an assemblage of HUC8 PRMS models, so every bit of
routing must be settled before the database is built: a watershed is the
set of units upstream of a unit through ``to_catchment_id``, nothing more
(no query-time HUC12 walk, trace contributors, cracked routing, or canal
fill). This stage turns the Route_Orphans.py output into that tree.

Steps:

    1. Ditch pieces become routing units (HRUs). Each ditch catchment that
       was cracked (refactor step) and consolidated (orphan step) is
       replaced by its pieces. Final IDs are ``<parent catchment_id>_01``
       to ``_99``, numbered by area, largest first (more than 99 pieces
       stops the run: the cracking is far too fine). A piece's
       ``catchment_id`` and ``source_id`` are its piece ID; the ditch's IDs
       are kept in ``parent_catchment_id`` and ``parent_source_id``. A piece
       drains to its terrain receiver (``cracked_to_catchment_id``, the
       first non-ditch catchment its cells reach). The parent's conveyance
       routing is kept on the piece as ``parent_to_catchment_id``, for
       reference only.

    2. Units that drained into a removed ditch catchment (via-ditch
       divergence and canal-fed catchments, and pieces whose terrain trace
       found nothing) are re-routed by terrain: the receiver most of their
       D8 cells drain into next, as in Route_Orphans.py, falling back to the
       touching unit with the longest shared boundary. Loops are never
       created.

    3. HUC12 integrity (``enforce_huc12``). Every unit is assigned the HUC12
       containing its representative point (pieces carry the HUC12 they
       were cracked into). A unit may leave its HUC12 only into the WBD
       ToHUC. Any other exit (a lateral exit) is re-routed inside its HUC12
       (or into the ToHUC) by the same terrain rule, restricted to allowed
       receivers. With ``enforce_on_own_flowline`` (default) this includes
       catchments of retained natural flowlines: their catchment routing
       follows WBD while their segment keeps the NHD path, and they are
       flagged ``segment_huc12_conflict``. A conflict that cannot be fixed
       keeps its routing and is flagged ``huc12_unresolved``.

    4. Fields. ``hru_segment`` and ``hru_to_source_id`` are recomputed for
       every changed unit and everything upstream of it: the segment of the
       first retained-flowline catchment downstream. ``routing_status`` for
       changed units: ``routed_piece`` (pieces), ``routed_orphan`` (step 2),
       ``routed_huc12`` (step 3), ``routed_to_sink`` when the path ends at a
       retained sink, ``unresolved`` when it ends nowhere. ``hru_id`` is
       renumbered (routed HRUs by segment, then the rest, each by
       ``catchment_id``, as Reroute.py numbers them). ``final_method`` says
       what this stage did to each unit (``unchanged`` for most).

    5. QA (no routing changes): trace contributors that are not upstream of
       their receiver (``n_trace_conflicts`` on the receiver, monitored for
       now), units enclosed by a drainage group they do not drain to
       (watershed holes), routing links between units that do not touch,
       the HUC12 exit table, and graph checks.

Inputs (same GeoPackage):

    orphan_catchments   Route_Orphans.py output
    cracked_ditches     consolidated ditch pieces (Route_Orphans.py)
    prepared_huc12      HUC12 polygons with ``tohuc`` (NHD_PlusHR.py)
    model_waterbodies   optional, for the pieces' ``waterbody_frac``

Outputs:

    domain_catchments   final routing units (catchments and ditch pieces)
    domain_hrus         trimmed PRMS table, joinable on catchment_id
    finalize_flags      units changed or flagged by this stage, for maps
    domain_qa/finalize/finalize_qa.json, finalize_config.toml,
        unit_changes.csv, huc12_exits.csv, trace_contributors.csv,
        enclosures.csv
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, pyogrio writer, TOML writer, column helpers).
from utils import lower_columns, write_layer, write_toml
from ditch_pieces import MAX_PIECES_PER_DITCH, renumber_pieces
from terrain_trace import d8_offsets, ranked_candidates, trace_next_catchments
import finalize_qa as qa

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyogrio
import shapely
from tqdm import tqdm


# =============================================================================
# Constants
# =============================================================================

SQ_M_PER_ACRE = 4046.8564224

# routing_status values of units whose path ends at a retained sink.
SINK_STATUSES = ("sink_retained", "routed_to_sink")

# Orphan-step fields cleared on pieces (they describe the parent ditch).
ORPHAN_FIELDS = ("orphan_method", "orphan_receiver_id", "orphan_purity",
                 "orphan_runner_up_id", "orphan_runner_up_share",
                 "orphan_unreached_share", "orphan_cells", "sink_depth_m")

# Piece fields carried from the piece layer onto the piece's unit.
PIECE_FIELDS = ("part_index", "n_parts", "polygon_part", "crack_method",
                "cracked_to_catchment_id", "merged_from")


# =============================================================================
# Configuration
# =============================================================================


class FinalizeConfig:
    """Stores routing-finalization settings.

    Args:
        data_dir: Folder containing the GeoPackage.
        gpkg_name: GeoPackage file name; inputs are read from and outputs
            written to it.
        flow_direction: D8 raster as ``(folder, file_name)``, the same one
            the refactor and orphan steps used.
        flow_direction_encoding: ``esri`` (1-128) or ``internal`` (0-8).
        catchment_layer: Route_Orphans.py output layer.
        piece_layer: Consolidated ditch piece layer.
        huc12_layer: HUC12 polygons with ``huc12`` and ``tohuc``.
        waterbody_layer: Waterbodies for the pieces' ``waterbody_frac``
            (skipped if missing).
        work_crs: Projected CRS for areas and adjacency.
        pieces_as_hrus: Replace cracked ditch catchments by their pieces.
            False keeps ditch catchments whole (their conveyance routing).
        max_pieces_per_ditch: Stop if any ditch has more pieces than this.
        enforce_huc12: Re-route lateral HUC12 exits (step 3).
        enforce_on_own_flowline: Include catchments of retained natural
            flowlines in step 3. False only flags them.
        max_trace_m: Window padding for terrain traces.
        tile_size_m: Terrain traces run in tiles of this size (0 = one).
        adjacent_tolerance_m: Units within this distance touch (fallback
            receivers and the routing-gap check).
        enclosure_min_share: Share of a unit inside a drainage group's holes
            for it to count as enclosed.
        min_hru_area_m2: Pieces smaller than this get ``small_hru`` = 1
            (Reroute.py's setting; 0 = off).
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        flow_direction: tuple[str | Path, str],
        flow_direction_encoding: str = "esri",
        catchment_layer: str = "orphan_catchments",
        piece_layer: str = "cracked_ditches",
        huc12_layer: str = "prepared_huc12",
        waterbody_layer: str = "model_waterbodies",
        work_crs: str = "EPSG:5070",
        pieces_as_hrus: bool = True,
        max_pieces_per_ditch: int = MAX_PIECES_PER_DITCH,
        enforce_huc12: bool = True,
        enforce_on_own_flowline: bool = True,
        max_trace_m: float = 20000.0,
        tile_size_m: float = 100000.0,
        adjacent_tolerance_m: float = 1.0,
        enclosure_min_share: float = 0.9,
        min_hru_area_m2: float = 0.0,
    ) -> None:
        """Initializes and validates finalization settings."""
        self.data_dir = Path(data_dir)
        self.gpkg_name = str(gpkg_name)
        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        folder, file_name = flow_direction
        self.flow_direction = (Path(folder), str(file_name))
        if not self.flow_direction_path.exists():
            raise FileNotFoundError(
                f"Flow-direction raster not found: {self.flow_direction_path}"
            )
        self.flow_direction_encoding = str(flow_direction_encoding).lower()
        d8_offsets(self.flow_direction_encoding)  # validates

        self.catchment_layer = str(catchment_layer)
        self.piece_layer = str(piece_layer)
        self.huc12_layer = str(huc12_layer)
        self.waterbody_layer = str(waterbody_layer)
        self.work_crs = str(work_crs)
        self.pieces_as_hrus = bool(pieces_as_hrus)
        self.max_pieces_per_ditch = int(max_pieces_per_ditch)
        if not 1 <= self.max_pieces_per_ditch <= 99:
            raise ValueError("max_pieces_per_ditch must be 1 to 99 (two-"
                             "digit piece IDs).")
        self.enforce_huc12 = bool(enforce_huc12)
        self.enforce_on_own_flowline = bool(enforce_on_own_flowline)
        self.max_trace_m = float(max_trace_m)
        self.tile_size_m = float(tile_size_m)
        self.adjacent_tolerance_m = float(adjacent_tolerance_m)
        self.enclosure_min_share = float(enclosure_min_share)
        if not 0.0 < self.enclosure_min_share <= 1.0:
            raise ValueError("enclosure_min_share must be in (0, 1].")
        self.min_hru_area_m2 = float(min_hru_area_m2)

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.data_dir / self.gpkg_name

    @property
    def flow_direction_path(self) -> Path:
        """Returns the flow-direction raster path."""
        return self.flow_direction[0] / self.flow_direction[1]

    @property
    def qa_dir(self) -> Path:
        """Returns the finalize QA folder."""
        return self.data_dir / "domain_qa" / "finalize"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "flow_direction": [str(self.flow_direction[0]),
                               self.flow_direction[1]],
            "flow_direction_encoding": self.flow_direction_encoding,
            "catchment_layer": self.catchment_layer,
            "piece_layer": self.piece_layer,
            "huc12_layer": self.huc12_layer,
            "waterbody_layer": self.waterbody_layer,
            "work_crs": self.work_crs,
            "pieces_as_hrus": self.pieces_as_hrus,
            "max_pieces_per_ditch": self.max_pieces_per_ditch,
            "enforce_huc12": self.enforce_huc12,
            "enforce_on_own_flowline": self.enforce_on_own_flowline,
            "max_trace_m": self.max_trace_m,
            "tile_size_m": self.tile_size_m,
            "adjacent_tolerance_m": self.adjacent_tolerance_m,
            "enclosure_min_share": self.enclosure_min_share,
            "min_hru_area_m2": self.min_hru_area_m2,
        }


# =============================================================================
# Finalizer
# =============================================================================


def _clean_id(value: Any) -> str | None:
    """Returns an ID as a non-empty string, or None."""
    if isinstance(value, str):
        return value or None
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return str(value)


class RoutingFinalizer:
    """Builds the final single-tree catchment routing.

    Args:
        config: Finalization settings.
    """

    def __init__(self, config: FinalizeConfig) -> None:
        """Initializes the finalizer."""
        self.config = config
        self.cat = gpd.GeoDataFrame()
        self.to: dict[str, str | None] = {}
        self.changed: dict[str, str] = {}   # unit -> final_method
        self.counts: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Finalizes routing and writes the domain layers.

        Returns:
            JSON-compatible QA report.
        """
        self._load()
        self._assign_huc12()
        orphans = self._expand_pieces() if self.config.pieces_as_hrus else []
        self._break_cycles(orphans)
        if orphans:
            self._route_units(orphans, stage="orphan")
        if self.config.enforce_huc12:
            self._enforce_huc12()
        self._resolve_fields()
        report = self._report()
        self._write(report)
        return report

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _layers(self) -> set[str]:
        return {name for name, _ in pyogrio.list_layers(self.config.gpkg_path)}

    def _read(self, layer: str) -> gpd.GeoDataFrame:
        return lower_columns(gpd.read_file(
            self.config.gpkg_path, layer=layer)).to_crs(self.config.work_crs)

    def _load(self) -> None:
        """Reads the orphan-step catchments, pieces, and HUC12s."""
        cfg = self.config
        layers = self._layers()
        layer = cfg.catchment_layer
        if layer not in layers:
            if "domain_catchments" not in layers:
                raise ValueError(f"{layer} not found; run Route_Orphans.py "
                                 "first.")
            older = self._read("domain_catchments")
            if "final_method" in older.columns:
                raise ValueError(
                    f"{layer} not found and domain_catchments is already "
                    "finalized; rerun Route_Orphans.py (it writes "
                    f"{layer}) before finalizing again.")
            tqdm.write(f"{layer} not found; reading domain_catchments from an "
                       "older Route_Orphans.py run.")
            layer = "domain_catchments"
        c = self._read(layer)
        for column in ("catchment_id", "to_catchment_id", "routing_status",
                       "hru_segment", "hru_routing", "source_id"):
            if column not in c.columns:
                raise KeyError(f"{layer} has no {column}; rerun the earlier "
                               "stages.")
        c["catchment_id"] = c["catchment_id"].astype(str)
        c["source_id"] = c["source_id"].astype(str)
        c["to_catchment_id"] = c["to_catchment_id"].map(_clean_id)
        c["hru_segment"] = c["hru_segment"].fillna(0).astype(int)
        c = c.set_index("catchment_id", drop=False)
        c.index.name = None
        if c.index.duplicated().any():
            raise ValueError("Duplicate catchment_id values.")

        # Retained-flowline catchments: their own segment is their
        # hru_segment, so they anchor every hru_segment upstream.
        c["is_anchor"] = ((c["hru_routing"] == "own_flowline")
                          & (c["routing_status"] == "routed")
                          & (c["hru_segment"] > 0))
        c["parent_catchment_id"] = None
        c["parent_source_id"] = None
        c["final_method"] = "unchanged"
        c["final_prior_to_catchment_id"] = None
        c["final_purity"] = np.nan
        c["segment_huc12_conflict"] = 0
        c["huc12_unresolved"] = 0
        self.cat = c
        self.to = {u: _clean_id(v) for u, v in
                   zip(c.index, c["to_catchment_id"])}

        self.pieces = (self._read(cfg.piece_layer)
                       if cfg.piece_layer in layers else None)
        if cfg.huc12_layer not in layers:
            raise ValueError(f"{cfg.huc12_layer} not found; run "
                             "NHD_PlusHR.py.")
        hucs = self._read(cfg.huc12_layer)
        hucs["huc12"] = hucs["huc12"].astype(str).str.strip()
        hucs = hucs.drop_duplicates("huc12").reset_index(drop=True)
        self.hucs = hucs
        self.tohuc = {h: str(t).strip() for h, t in
                      zip(hucs["huc12"], hucs.get("tohuc", [None] * len(hucs)))
                      if isinstance(t, str) and t.strip()}
        self.waterbodies = (self._read(cfg.waterbody_layer)
                            if cfg.waterbody_layer in layers else None)
        tqdm.write(f"Finalize: {len(c):,} catchments, "
                   f"{0 if self.pieces is None else len(self.pieces):,} "
                   f"ditch pieces, {len(hucs)} HUC12s")

    # ------------------------------------------------------------------
    # HUC12 assignment
    # ------------------------------------------------------------------

    def _assign_huc12(self) -> None:
        """Assigns each catchment the HUC12 containing its representative
        point, falling back to the nearest HUC12 (the database's rule)."""
        c = self.cat
        c["huc12"], c["huc12_assigned_by"] = self._huc12_of(c.geometry)

    def _huc12_of(self, geometry: gpd.GeoSeries) -> tuple[pd.Series,
                                                           pd.Series]:
        hucs = self.hucs[["huc12", "geometry"]]
        points = gpd.GeoDataFrame(
            geometry=geometry.representative_point(), crs=geometry.crs)
        joined = gpd.sjoin(points, hucs, predicate="within", how="left")
        joined = joined[~joined.index.duplicated()]
        huc = joined["huc12"].reindex(geometry.index)
        missing = huc.isna()
        if missing.any():
            near = gpd.sjoin_nearest(points[missing], hucs, how="left")
            near = near[~near.index.duplicated()]
            huc.loc[missing] = near["huc12"]
        by = pd.Series(np.where(missing, "nearest", "contains"),
                       index=geometry.index)
        return huc, by

    # ------------------------------------------------------------------
    # Step 1: ditch pieces become units
    # ------------------------------------------------------------------

    def _expand_pieces(self) -> list[str]:
        """Replaces cracked ditch catchments by their pieces.

        Returns:
            Units that need a terrain receiver: pieces without a usable
            terrain receiver, and units that drained into a removed ditch.
        """
        cfg = self.config
        c = self.cat
        pieces = self.pieces
        if pieces is None or pieces.empty:
            tqdm.write("No ditch pieces; ditch catchments stay whole.")
            self.pieces_of: dict[str, list[str]] = {}
            return []

        pieces = pieces.copy()
        pieces["part_id"] = pieces["part_id"].astype(str)
        pieces["parent_catchment_id"] = pieces["parent_catchment_id"].astype(
            str)
        unknown = ~pieces["parent_catchment_id"].isin(c.index)
        if unknown.any():
            tqdm.write(f"WARNING: {int(unknown.sum())} ditch pieces have no "
                       f"parent in {cfg.catchment_layer}; dropped.")
            pieces = pieces[~unknown]
        pieces, mapping = renumber_pieces(pieces, cfg.max_pieces_per_ditch)
        self.piece_id_map = mapping
        parents = set(pieces["parent_catchment_id"])
        self.pieces_of = {
            p: list(g["part_id"]) for p, g in pieces.groupby(
                "parent_catchment_id")}

        # Piece rows: the parent's row, with the piece's own fields.
        base = c.loc[pieces["parent_catchment_id"]].reset_index(drop=True)
        rows = base.copy()
        rows["catchment_id"] = pieces["part_id"].to_numpy()
        rows["source_id"] = pieces["part_id"].to_numpy()
        rows["parent_catchment_id"] = base["catchment_id"].to_numpy()
        rows["parent_source_id"] = base["source_id"].to_numpy()
        rows["parent_network_role"] = base.get("network_role")
        rows["parent_to_catchment_id"] = base["to_catchment_id"].to_numpy()
        rows["network_role"] = "ditch_piece"
        rows["is_anchor"] = False
        rows["hru_segment"] = 0
        rows["pending_status"] = "ditch_piece"
        rows["sink_retained"] = 0
        for field in ORPHAN_FIELDS:
            if field in rows.columns:
                rows[field] = None if rows[field].dtype == object else np.nan
        for field in ("trace_contributor_ids", "trace_contributor_part_ids"):
            if field in rows.columns:
                rows[field] = ""
        for field in ("n_trace_contributors", "n_trace_contributor_parts"):
            if field in rows.columns:
                rows[field] = 0
        for field in PIECE_FIELDS:
            if field in pieces.columns:
                rows[field] = pieces[field].to_numpy()
        piece_huc = (pieces["huc12"].map(_clean_id) if "huc12" in pieces
                     else pd.Series(None, index=pieces.index))
        rows["geometry"] = pieces.geometry.values
        rows = gpd.GeoDataFrame(rows, geometry="geometry", crs=c.crs)
        rows.index = rows["catchment_id"].to_numpy()
        point_huc, point_by = self._huc12_of(rows.geometry)
        rows["huc12"] = np.where(piece_huc.notna().to_numpy(),
                                 piece_huc.to_numpy(), point_huc.to_numpy())
        rows["huc12_assigned_by"] = np.where(piece_huc.notna().to_numpy(),
                                             "cracked", point_by.to_numpy())

        # Receivers: the terrain receiver when it is a unit that is not
        # itself a removed ditch.
        receiver = pieces.get("cracked_to_catchment_id",
                              pd.Series(None, index=pieces.index))
        receiver = receiver.map(_clean_id).to_numpy()
        usable = [r if (r is not None and r in c.index and r not in parents)
                  else None for r in receiver]
        rows["to_catchment_id"] = usable
        rows["final_prior_to_catchment_id"] = receiver
        rows["final_method"] = ["ditch_piece" if r is not None
                                else "piece_pending" for r in usable]

        # Units that drained into a removed ditch lose their receiver.
        into_ditch = [u for u, t in self.to.items()
                      if t in parents and u not in parents]
        for u in into_ditch:
            c.at[u, "final_prior_to_catchment_id"] = self.to[u]
            c.at[u, "final_method"] = "via_ditch_pending"
            c.at[u, "to_catchment_id"] = None

        kept = c.drop(index=list(parents))
        for column in rows.columns:
            if column not in kept.columns:
                kept[column] = None
        self.cat = gpd.GeoDataFrame(
            pd.concat([kept, rows[kept.columns]]), geometry="geometry",
            crs=c.crs)
        self.cat.index = self.cat["catchment_id"].to_numpy()
        self.to = {u: _clean_id(v) for u, v in
                   zip(self.cat.index, self.cat["to_catchment_id"])}
        self._remap_part_ids(mapping)
        self._piece_waterbodies(rows.index)

        for pid, method in zip(rows.index, rows["final_method"]):
            self.changed[pid] = method
        for u in into_ditch:
            self.changed[u] = "via_ditch_pending"

        pending = [u for u in rows.index if self.to[u] is None]
        self.counts.update({
            "ditch_catchments_retired": int(len(parents)),
            "ditch_pieces_as_hrus": int(len(rows)),
            "ditch_piece_area_km2": round(float(rows.geometry.area.sum()
                                                / 1e6), 3),
            "max_pieces_per_ditch": int(pieces.groupby(
                "parent_catchment_id").size().max()),
            "pieces_without_terrain_receiver": int(len(pending)),
            "units_into_removed_ditch": int(len(into_ditch)),
            "units_into_removed_ditch_area_km2": round(float(
                c.loc[into_ditch].geometry.area.sum() / 1e6), 3),
        })
        tqdm.write(f"Ditch pieces: {len(parents)} ditch catchments -> "
                   f"{len(rows)} piece HRUs; {len(into_ditch)} units drained "
                   f"into a ditch and {len(pending)} pieces have no receiver")
        return pending + into_ditch

    def _remap_part_ids(self, mapping: dict[str, str]) -> None:
        """Rewrites trace-contributor piece IDs to the final piece IDs."""
        column = "trace_contributor_part_ids"
        if column not in self.cat.columns:
            return

        def remap(text: Any) -> Any:
            if not isinstance(text, str) or not text:
                return text
            return ",".join(sorted({mapping.get(i, i)
                                    for i in text.split(",") if i}))
        self.cat[column] = self.cat[column].map(remap)

    def _piece_waterbodies(self, piece_ids: pd.Index) -> None:
        """Open-water fraction and area fields for the pieces."""
        c = self.cat
        area = c.loc[piece_ids].geometry.area
        c.loc[piece_ids, "hru_area_m2"] = area
        c.loc[piece_ids, "hru_area_acres"] = area / SQ_M_PER_ACRE
        if "small_hru" in c.columns:
            c.loc[piece_ids, "small_hru"] = (
                area < self.config.min_hru_area_m2).astype(int)
        if "waterbody_frac" not in c.columns:
            return
        water = self.waterbodies
        c.loc[piece_ids, "waterbody_frac"] = 0.0
        if water is None or water.empty:
            return
        water = water[water.geometry.notna() & ~water.geometry.is_empty]
        dissolved = shapely.union_all(water.geometry.make_valid().values)
        geoms = c.loc[piece_ids].geometry.values
        wet = shapely.area(shapely.intersection(geoms, dissolved))
        c.loc[piece_ids, "waterbody_frac"] = np.clip(
            wet / np.maximum(shapely.area(geoms), 1e-9), 0.0, 1.0)

    def _break_cycles(self, pending: list[str]) -> None:
        """Clears links that close a loop (should not happen; checked so the
        later steps can rely on a tree). Cleared units are re-routed."""
        graph = nx.DiGraph()
        graph.add_edges_from((u, t) for u, t in self.to.items()
                             if t is not None)
        broken = 0
        while True:
            try:
                cycle = nx.find_cycle(graph)
            except nx.NetworkXNoCycle:
                break
            # Break at a changed unit if the loop has one.
            nodes = [u for u, _ in cycle]
            u = next((n for n in nodes if n in self.changed), nodes[0])
            graph.remove_edge(u, self.to[u])
            self.cat.at[u, "final_prior_to_catchment_id"] = self.to[u]
            self.to[u] = None
            self.cat.at[u, "to_catchment_id"] = None
            self.changed[u] = self.changed.get(u, "loop_pending")
            if u not in pending:
                pending.append(u)
            broken += 1
        self.counts["loops_broken"] = broken
        if broken:
            tqdm.write(f"WARNING: {broken} routing loops found and cleared")

    # ------------------------------------------------------------------
    # Terrain routing (steps 2 and 3)
    # ------------------------------------------------------------------

    def _allowed(self, u: str, r: str) -> bool:
        """True if ``u`` may drain into ``r`` (HUC12 rule, when enforced)."""
        if not self.config.enforce_huc12:
            return True
        huc = self.cat["huc12"]
        return qa.is_valid_exit(huc.get(u), huc.get(r), self.tohuc)

    def _ends_at_outlet(self, r: str) -> bool:
        """True if the path from ``r`` ends at a domain outlet (not at a
        retained sink or an unresolved unit)."""
        status = self.cat["routing_status"]
        node, seen = r, set()
        while node is not None and node not in seen:
            seen.add(node)
            nxt = self.to.get(node)
            if nxt is None:
                return status.get(node) == "routed"
            node = nxt
        return False

    def _creates_loop(self, u: str, r: str) -> bool:
        """True if routing ``u`` into ``r`` would close a loop."""
        return r == u or qa.reaches(self.to, r, u)

    def _route_units(self, todo: list[str], stage: str) -> list[str]:
        """Routes units by D8 majority, then by longest shared boundary.

        Args:
            todo: Units to route; their current receiver is ignored.
            stage: ``orphan`` (step 2) or ``huc12`` (step 3).

        Returns:
            Units left without a receiver.
        """
        cfg = self.config
        c = self.cat
        todo = list(dict.fromkeys(todo))
        for u in todo:
            self.to[u] = None
        todo_set = set(todo)

        ordered = c.index[~c.index.isin(todo_set)].append(pd.Index(todo))
        ids = ordered.to_numpy()
        receivable = np.ones(len(ordered) + 1, dtype=bool)
        group = group_down = None
        if cfg.enforce_huc12:
            codes = {h: i for i, h in enumerate(sorted(
                {h for h in c["huc12"] if isinstance(h, str)}))}
            huc = c.loc[ordered, "huc12"]
            group = np.concatenate([[-1], [codes.get(h, -1) for h in huc]])
            group_down = np.concatenate([[-1], [
                codes.get(self.tohuc.get(h, ""), -1) if isinstance(h, str)
                else -1 for h in huc]])
        traced = trace_next_catchments(
            cfg.flow_direction_path, d8_offsets(cfg.flow_direction_encoding),
            c.loc[ordered].geometry, np.arange(len(ordered) - len(todo),
                                               len(ordered)),
            receivable, cfg.tile_size_m, cfg.max_trace_m, group=group,
            group_down=group_down,
            label="Piece/ditch" if stage == "orphan" else "HUC12 conflict")
        candidates, stats = ranked_candidates(traced["counts"], ids)

        # Most confident first, so uncertain units adapt to them.
        # A receiver whose path reaches the outlet is preferred; one ending
        # at a retained sink or an unresolved unit is taken only if no
        # allowed receiver reaches the outlet.
        order = sorted(candidates, key=lambda u: -candidates[u][0][1])
        for u in order:
            for require_outlet in (True, False):
                chosen = None
                for rank, (r, share) in enumerate(candidates[u]):
                    if not self._allowed(u, r) or self._creates_loop(u, r):
                        continue
                    if require_outlet and not self._ends_at_outlet(r):
                        continue
                    chosen = (rank, r, share)
                    break
                if chosen is not None:
                    rank, r, share = chosen
                    self._set(u, r, stage, "majority" if rank == 0
                              else "majority_loop_avoided", share,
                              candidates[u], rank, stats.get(u))
                    break

        left = [u for u in todo if self.to[u] is None]
        left = self._route_adjacent(left, stage, todo_set)
        return left

    def _route_adjacent(self, todo: list[str], stage: str,
                        pending: set[str]) -> list[str]:
        """Routes units to the allowed touching unit with the longest shared
        boundary. Passes repeat so units bordering only other pending units
        route through an assigned one."""
        c = self.cat
        tol = self.config.adjacent_tolerance_m
        tree = shapely.STRtree(c.geometry.values)
        ids = c.index.to_numpy()
        while todo:
            changed = False
            for u in list(todo):
                geometry = c.at[u, "geometry"]
                boundary = geometry.boundary
                options = []
                for i in tree.query(geometry.buffer(tol),
                                    predicate="intersects"):
                    r = ids[i]
                    if r == u or (r in pending and self.to.get(r) is None):
                        continue
                    if not self._allowed(u, r) or self._creates_loop(u, r):
                        continue
                    shared = boundary.intersection(
                        c.geometry.values[i].buffer(tol)).length
                    if shared > 0:
                        options.append((self._ends_at_outlet(r), shared, r))
                # Outlet-reaching neighbors first, then longest boundary.
                best = max(options)[2] if options else None
                if best is not None:
                    self._set(u, best, stage, "adjacent", np.nan)
                    todo.remove(u)
                    changed = True
            if not changed:
                break
        return todo

    def _set(self, u: str, r: str, stage: str, how: str, share: float,
             options: list | None = None, rank: int = 0,
             stats: dict | None = None) -> None:
        """Records a new receiver for ``u``."""
        c = self.cat
        self.to[u] = r
        c.at[u, "to_catchment_id"] = r
        c.at[u, "final_purity"] = share
        kind = self.changed.get(u, "")
        if stage == "huc12":
            method = f"huc12_{how}"
        elif kind.startswith("piece"):
            method = f"piece_{how}"
        else:
            method = f"via_ditch_{how}"
        self.changed[u] = method
        c.at[u, "final_method"] = method
        if stage == "orphan" and not kind.startswith("piece"):
            # Same fields Route_Orphans fills, so maps and reports agree.
            c.at[u, "pending_status"] = "pending_via_ditch"
            c.at[u, "orphan_method"] = how
            c.at[u, "orphan_receiver_id"] = r
            c.at[u, "orphan_purity"] = share
            if stats:
                c.at[u, "orphan_cells"] = stats["cells"]
                c.at[u, "orphan_unreached_share"] = stats["unreached_share"]
            runner = [o for i, o in enumerate(options or []) if i != rank]
            if runner:
                c.at[u, "orphan_runner_up_id"] = str(runner[0][0])
                c.at[u, "orphan_runner_up_share"] = float(runner[0][1])

    def _enforce_huc12(self) -> None:
        """Re-routes lateral HUC12 exits inside the HUC12 (step 3)."""
        cfg = self.config
        c = self.cat
        conflicts = qa.lateral_exits(c, self.to, self.tohuc)
        own = set(c.index[c["is_anchor"]])
        flagged_only = []
        if not cfg.enforce_on_own_flowline:
            flagged_only = [u for u in conflicts if u in own]
            conflicts = [u for u in conflicts if u not in own]
        prior = {u: self.to[u] for u in conflicts}
        area = c.geometry.area / 1e6
        self.counts.update({
            "huc12_conflicts": int(len(conflicts) + len(flagged_only)),
            "huc12_conflict_area_km2": round(float(
                area.loc[conflicts + flagged_only].sum()), 3),
            "huc12_conflicts_own_flowline": int(sum(
                u in own for u in conflicts + flagged_only)),
        })
        c.loc[flagged_only, "segment_huc12_conflict"] = 1
        if not conflicts:
            self.counts.update({"huc12_conflicts_fixed": 0,
                                "huc12_conflicts_unresolved": 0})
            return

        tqdm.write(f"HUC12 conflicts: {len(conflicts)} units drain into a "
                   "HUC12 other than their own or its WBD ToHUC")
        for u in conflicts:
            if c.at[u, "final_prior_to_catchment_id"] is None:
                c.at[u, "final_prior_to_catchment_id"] = prior[u]
        left = self._route_units(conflicts, stage="huc12")
        for u in left:  # keep the old link rather than cut the unit off
            self.to[u] = prior[u]
            c.at[u, "to_catchment_id"] = prior[u]
            c.at[u, "huc12_unresolved"] = 1
        fixed = [u for u in conflicts if u not in left]
        c.loc[[u for u in fixed if u in own], "segment_huc12_conflict"] = 1
        self.counts.update({
            "huc12_conflicts_fixed": int(len(fixed)),
            "huc12_conflicts_unresolved": int(len(left)),
        })

    # ------------------------------------------------------------------
    # Step 4: fields
    # ------------------------------------------------------------------

    def _resolve_fields(self) -> None:
        """Recomputes segments, statuses, and HRU IDs from the final tree."""
        c = self.cat
        to = self.to
        c["to_catchment_id"] = [to[u] for u in c.index]
        anchor = c["is_anchor"].to_dict()
        segment = c["hru_segment"].to_dict()
        source = c["hru_to_source_id"].to_dict()
        status = c["routing_status"].to_dict()

        # How each path ends (outlet, retained sink, or nowhere), and the
        # first anchor (retained-flowline catchment) on it.
        end_of = qa.terminals(to)

        def end_kind(u: str) -> str:
            end = end_of.get(u, u)
            if status.get(end) in SINK_STATUSES:
                return "sink"
            if status.get(end) == "routed" and to.get(end) is None:
                return "outlet"
            return "dead"

        first_anchor: dict[str, str | None] = {}

        def find_anchor(start: str) -> str | None:
            path, node, seen = [], start, set()
            result = None
            while node is not None and node not in seen:
                if node in first_anchor:
                    result = first_anchor[node]
                    break
                if anchor.get(node):
                    result = node
                    break
                path.append(node)
                seen.add(node)
                node = to.get(node)
            for item in path:
                first_anchor[item] = result
            return result

        def resolve(u: str) -> tuple[str | None, str]:
            kind = end_kind(u)
            a = find_anchor(u) if kind == "outlet" else None
            return a, ("network" if kind == "outlet" else kind)

        ends = {u: resolve(u) for u in c.index}

        # Everything upstream of a changed unit may have a new segment.
        graph = nx.DiGraph()
        graph.add_nodes_from(c.index)
        graph.add_edges_from((u, t) for u, t in to.items() if t is not None)
        affected = set(self.changed)
        for u in list(self.changed):
            affected |= nx.ancestors(graph, u)
        self.graph = graph

        mismatch = 0
        for u, (a, how) in ends.items():
            new_segment = int(segment[a]) if a is not None else 0
            if u not in affected:
                if not anchor.get(u) and new_segment != int(segment[u]) \
                        and status.get(u) not in SINK_STATUSES:
                    mismatch += 1
                continue
            if anchor.get(u):
                continue  # keeps its own segment
            c.at[u, "hru_segment"] = new_segment
            if a is not None:
                c.at[u, "hru_to_source_id"] = source[a]
            if u in self.changed:
                if how == "sink":
                    c.at[u, "routing_status"] = "routed_to_sink"
                    c.at[u, "hru_segment"] = 0
                elif how == "dead":
                    c.at[u, "routing_status"] = "unresolved"
                    c.at[u, "hru_segment"] = 0
                else:
                    c.at[u, "routing_status"] = self._status_for(u)
            elif how == "dead" and status.get(u) != "sink_retained":
                c.at[u, "routing_status"] = "unresolved"
                c.at[u, "hru_segment"] = 0
            elif how == "sink" and status.get(u) not in SINK_STATUSES:
                c.at[u, "routing_status"] = "routed_to_sink"
                c.at[u, "hru_segment"] = 0
        # Anchors that were re-routed (HUC12) keep their own segment.
        for u in self.changed:
            if anchor.get(u):
                how = ends[u][1]
                c.at[u, "routing_status"] = (
                    self._status_for(u) if how == "network"
                    else "routed_to_sink" if how == "sink" else "unresolved")
        self.counts["hru_segment_mismatch_unchanged"] = int(mismatch)
        c["final_method"] = [self.changed.get(u, "unchanged")
                             for u in c.index]
        c["hru_segment"] = c["hru_segment"].fillna(0).astype(int)

        # hru_id: routed HRUs by segment, then the rest, each by
        # catchment_id (Reroute.py's numbering).
        order = c.sort_values(
            by=["hru_segment", "catchment_id"],
            key=lambda col: col.replace(0, np.iinfo(np.int64).max)
            if col.name == "hru_segment" else col).index
        c.loc[order, "hru_id"] = np.arange(1, len(order) + 1)
        c["hru_id"] = c["hru_id"].astype(int)

    def _status_for(self, u: str) -> str:
        """routing_status of a changed unit whose path reaches the network."""
        method = self.changed.get(u, "")
        if method.startswith("huc12"):
            return "routed_huc12"
        if method == "ditch_piece" or method.startswith("piece"):
            return "routed_piece"
        if method.startswith("via_ditch") or method == "loop_pending":
            return "routed_orphan"
        return str(self.cat.at[u, "routing_status"])

    # ------------------------------------------------------------------
    # Step 5: QA
    # ------------------------------------------------------------------

    def _report(self) -> dict[str, Any]:
        """Runs the QA checks and builds the report."""
        cfg = self.config
        c = self.cat
        to = self.to
        area = c.geometry.area / 1e6

        def counts(series: pd.Series) -> dict[str, int]:
            return {str(k): int(v) for k, v in
                    series.value_counts(dropna=False).items()}

        def areas(series: pd.Series) -> dict[str, float]:
            return {str(k): round(float(v), 3) for k, v in
                    area.groupby(series).sum().items()}

        # Trace contributors.
        traces = qa.trace_contributor_check(c, to,
                                            getattr(self, "pieces_of", {}))
        conflicts = traces[traces["class"].isin(("off_tree", "loop_risk"))]
        by_receiver = conflicts.groupby("receiver_id")["contributor_id"].agg(
            lambda s: ",".join(sorted(set(s))))
        c["trace_conflict_ids"] = c.index.map(by_receiver).fillna("")
        c["n_trace_conflicts"] = c["trace_conflict_ids"].map(
            lambda t: len(t.split(",")) if t else 0)

        # Enclosures, gaps, HUC12 exits.
        enclosed = qa.enclosure_check(c, to, cfg.enclosure_min_share)
        first = enclosed.drop_duplicates("catchment_id").set_index(
            "catchment_id")["enclosed_by_exit"]
        c["enclosed_by_exit"] = pd.Series(c.index.map(first),
                                          index=c.index).fillna("")
        gaps = qa.routing_gaps(c, to)
        c["to_catchment_gap_m"] = gaps.round(2)
        far = gaps > cfg.adjacent_tolerance_m
        exits = qa.huc12_exit_table(c, to, self.tohuc,
                                    set(self.hucs["huc12"]))
        remaining = qa.lateral_exits(c, to, self.tohuc)

        outlets = [u for u in c.index if to[u] is None
                   and c.at[u, "routing_status"] == "routed"]
        reaching: set[str] = set()
        for o in outlets:
            reaching |= nx.ancestors(self.graph, o) | {o}
        routed = c.index[c["routing_status"].astype(str).str.startswith(
            "routed") & (c["routing_status"] != "routed_to_sink")]

        changed = c[c["final_method"] != "unchanged"]
        self.tables = {"traces": traces, "enclosed": enclosed,
                       "exits": exits}
        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "units": int(len(c)),
            "units_area_km2": round(float(area.sum()), 3),
            **self.counts,
            "final_method_counts": counts(c["final_method"]),
            "final_method_area_km2": areas(c["final_method"]),
            "final_status_counts": counts(c["routing_status"]),
            "final_status_area_km2": areas(c["routing_status"]),
            "changed_units": int(len(changed)),
            "changed_area_km2": round(float(area.loc[changed.index].sum()),
                                      3),
            "huc12_lateral_exits_remaining": int(len(remaining)),
            "huc12_closed": int(exits["closed"].sum()) if not exits.empty
            else 0,
            "huc12_with_multiple_exit_hucs": int(
                (exits["exit_hucs"].str.count(",") > 0).sum())
            if not exits.empty else 0,
            "segment_huc12_conflicts": int(c["segment_huc12_conflict"].sum()),
            "trace_contributor_classes": counts(traces["class"])
            if not traces.empty else {},
            "trace_contributor_class_area_km2": {
                str(k): round(float(v), 3) for k, v in
                traces.groupby("class")["area_km2"].sum().items()}
            if not traces.empty else {},
            "trace_conflict_receivers": int((c["n_trace_conflicts"] > 0)
                                            .sum()),
            "enclosed_units": counts(enclosed["kind"])
            if not enclosed.empty else {},
            "enclosed_area_km2": {
                str(k): round(float(v), 3) for k, v in
                enclosed.groupby("kind")["area_km2"].sum().items()}
            if not enclosed.empty else {},
            "non_adjacent_links": int(far.sum()),
            "non_adjacent_links_by_method": counts(c.loc[far,
                                                         "final_method"]),
            "catchment_graph_is_dag": bool(
                nx.is_directed_acyclic_graph(self.graph)),
            "network_outlets": int(len(outlets)),
            "routed_not_reaching_outlet": int(
                (~pd.Index(routed).isin(list(reaching))).sum()),
            "routed_area_pct": round(100 * float(
                area.loc[routed].sum() / area.sum()), 2),
        }
        return report

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------

    def _write(self, report: dict[str, Any]) -> None:
        """Writes domain layers, QA tables, report, and snapshot."""
        cfg = self.config
        cfg.qa_dir.mkdir(parents=True, exist_ok=True)
        c = self.cat.drop(columns=["is_anchor"]).reset_index(drop=True)
        c = c.sort_values("hru_id").reset_index(drop=True)

        lead = [col for col in (
            "hru_id", "catchment_id", "source_id", "parent_catchment_id",
            "parent_source_id", "to_catchment_id", "hru_segment",
            "hru_to_source_id", "routing_status", "final_method",
            "final_prior_to_catchment_id", "final_purity", "huc12",
            "huc12_assigned_by", "network_role", "hru_routing",
            "pending_status", "orphan_method", "orphan_receiver_id",
            "orphan_purity", "sink_retained", "segment_huc12_conflict",
            "huc12_unresolved", "n_trace_conflicts", "trace_conflict_ids",
            "enclosed_by_exit", "to_catchment_gap_m",
        ) if col in c.columns]
        rest = [col for col in c.columns if col not in lead]
        domain = gpd.GeoDataFrame(c[lead + rest], geometry="geometry",
                                  crs=cfg.work_crs)

        hru_fields = [col for col in (
            "hru_id", "hru_segment", "catchment_id", "parent_catchment_id",
            "routing_status", "huc12", "hru_area_m2", "hru_area_acres",
            "waterbody_frac", "small_hru", "geometry",
        ) if col in c.columns]
        domain["hru_area_m2"] = domain.geometry.area
        domain["hru_area_acres"] = domain["hru_area_m2"] / SQ_M_PER_ACRE
        hrus = domain[hru_fields]

        flagged = domain[
            (domain["final_method"] != "unchanged")
            | (domain["n_trace_conflicts"] > 0)
            | (domain["enclosed_by_exit"] != "")
            | (domain["huc12_unresolved"] == 1)
            | (domain["segment_huc12_conflict"] == 1)
        ]
        flag_fields = [col for col in (
            "hru_id", "catchment_id", "parent_catchment_id", "huc12",
            "to_catchment_id", "final_prior_to_catchment_id", "final_method",
            "final_purity", "routing_status", "network_role",
            "segment_huc12_conflict", "huc12_unresolved",
            "n_trace_conflicts", "trace_conflict_ids", "enclosed_by_exit",
            "to_catchment_gap_m", "geometry") if col in flagged.columns]

        for name, gdf in (("domain_catchments", domain),
                          ("domain_hrus", hrus),
                          ("finalize_flags", flagged[flag_fields])):
            write_layer(gpd.GeoDataFrame(gdf, crs=cfg.work_crs),
                        cfg.gpkg_path, name)

        changes = domain[domain["final_method"] != "unchanged"]
        changes[[col for col in flag_fields if col != "geometry"]].to_csv(
            cfg.qa_dir / "unit_changes.csv", index=False)
        self.tables["exits"].to_csv(cfg.qa_dir / "huc12_exits.csv",
                                    index=False)
        self.tables["traces"].to_csv(cfg.qa_dir / "trace_contributors.csv",
                                     index=False)
        self.tables["enclosed"].to_csv(cfg.qa_dir / "enclosures.csv",
                                       index=False)
        (cfg.qa_dir / "finalize_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "finalize_config.toml")


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Finalizes the Logan (Gallatin) domain."""
    rasters = Path(r"C:\Users\CND367\Documents\PRMS\rasters")
    config = FinalizeConfig(
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        flow_direction=(rasters, "Gallatin_10m_flowdir.tif"),
        flow_direction_encoding="esri",
    )
    report = RoutingFinalizer(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
