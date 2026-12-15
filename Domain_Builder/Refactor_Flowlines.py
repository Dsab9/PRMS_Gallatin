r"""Build a natural, dendritic flowline network from prepared NHDPlus HR layers.

The goal is a routed, dendritic surface network:

    - Canals, ditches, and pipelines are removed (FType 336, 428), except
      channelized natural streams that carry a stream name (for example a
      CanalDitch reach named "Dry Creek"). This is optional: with
      ``remove_artificial=False`` they are retained as ordinary network
      reaches and only divergences are removed.
    - Minor divergence paths (Divergence = 2) are removed, along with the
      side-channel reaches downstream of them that carry only diverted water.
    - With canal removal on, natural reaches fed only by canals
      (``source_class = canal_fed`` roots and the reaches below them until a
      naturally sourced tributary joins) are removed too
      (``remove_canal_fed``). These are mostly short connectors and stream
      segments strung between ditches.
    - Natural reaches that drained into a removed feature ("captured"
      reaches) are reconnected to a natural receiver.
    - Natural reaches that end at a mapped NHDPlus sink (DnHydroSeq = 0) are
      also reconnected by terrain when ``connect_mapped_sinks`` is on
      (default). NHD overestimates sinks; a reach whose DEM path reaches the
      network is connected, and one whose path does not stays a sink.
      NHDPlus sink catchments with no flowline are left to Route_Orphans.py.

Flowline and catchment routing are resolved together. Every catchment in
``natural_catchments`` gets an ``hru_to_source_id`` (the natural flowline its
HRU drains to) and an ``hru_routing`` method:

    own_flowline            catchment of a retained natural flowline
    preserved_divergence    removed divergence/braid; follows the original
                            NHD path through removed divergence reaches to the
                            first natural flowline (where the braid rejoins)
    preserved_canal_fed     removed canal-fed reach; same rule
    preserved_ditch         (``preserve_ditch_routing=True``)
                            canal/ditch/pipeline catchment; follows the
                            ditch's original NHD path (through any removed
                            reaches) to the first natural flowline
    preserved_via_ditch     divergence/canal-fed catchment whose path runs
                            through a ditch; same rule
    traced_no_downstream    the path ended without reaching a natural
                            flowline (ditch ending in a field, dead-end
                            divergence, path leaving the domain), so a D8
                            flow trace from the end of the path's last
                            flowline found the receiver
    pending_no_downstream   no path and no trace result
    pending_ditch           canal/ditch/pipeline catchment, routing cleared
                            (``preserve_ditch_routing=False``)
    pending_via_ditch       path runs into a ditch
                            (``preserve_ditch_routing=False``)
    pending_sink            NHDPlus sink catchment

Preserved and traced catchments also get ``hru_next_source_id``: the next
flowline on their original NHD path that owns a catchment (or the receiver
when none lies between). Reroute.py uses it for ``to_catchment_id``, so
catchment routing steps down a ditch or braid one catchment at a time
instead of jumping to the receiver at its end.
    pending_missing_flowline  no matching prepared flowline

Trace contributors (``record_trace_contributors``, default on): a repair
path (DEM trace, extension, passthrough) often runs through catchments that
belong to neither the repaired reach nor its receiver, such as the canal
strips it cuts across. Those catchments are recorded on the receiver's
catchment as ``trace_contributor_ids`` (comma-separated, merged when several
repairs end at the same receiver), with ``n_trace_contributors``. With
``crack_ditches``, ditches are recorded by part instead, in
``trace_contributor_part_ids`` (with ``n_trace_contributor_parts``). A
watershed that includes the receiver also includes the repaired reach, so
get_watershed.py can add these to close gaps along the trace (slightly
overestimating). Path length inside a catchment must exceed
``trace_contributor_min_m``, so edge grazes are skipped.

Cracked ditches (``crack_ditches``, default on): many ditch catchments are
multipart polygons strung along a canal for kilometers. A new layer,
``cracked_ditches``, holds one row per polygon part of every ditch
catchment (single-part ditches get one part), with ID
``<catchment_id>_NN`` numbered by part area, largest first. Parts are
geometry only here: routing stays on the parent catchment until
Finalize_Routing.py makes the (consolidated) pieces routing units with final
IDs ``<catchment_id>_01`` to ``_99``.

WBD cracking (``crack_at_huc12``, default on): before anything else, ditch
catchments are cut at HUC12 boundaries (``prepared_huc12``), so no piece
crosses one and HUC12 routing stays whole. Each part and piece records its
``huc12``. The cracking code is in refactor_cracking.py, the reconnection
methods in refactor_reconnect.py, and the geometry helpers and D8 tracer in
refactor_geometry.py.

Terrain cracking (``terrain_crack_ditches``, default on with a flow-direction
raster): each polygon part is further split by where its cells drain. Every
cell is traced down the D8 raster to the first catchment that is not a ditch
or via-ditch catchment; cells sharing a receiver form one piece, and the
piece records it as ``cracked_to_catchment_id`` ("cracked routing"). The
parent's original ditch routing is untouched, so canals can still be
reinserted with their conveyance routing; get_watershed.py can use the
cracked routing to add the pieces that drain into a watershed. To keep
pieces meaningful drainage units rather than slivers: a part whose cells
mostly drain one way (at least ``terrain_crack_keep_purity``) stays whole,
and pieces smaller than ``terrain_crack_min_m2`` or
``terrain_crack_min_share`` of their part are merged into a neighboring
piece of the same part. Without a raster, parts are polygon parts
(``crack_method`` = polygon). Trace contributors then record the specific
ditch pieces a trace crosses
(``trace_contributor_part_ids``) instead of whole ditch catchments, so a
watershed picks up only the pieces the trace actually passes through.

Reconnection candidates carry a ``reconnect_reason``: ``captured`` (drained
into a removed feature), ``mapped_sink`` (ends at a mapped sink), or
``no_vaa`` (no NHD downstream record). Passthrough is skipped for mapped
sinks, which have no NHD downstream link to follow.

Reconnection methods, tried in configured order for each candidate:

    passthrough
        Follow the original NHD link through removed features to the first
        natural flowline, accepted only when that receiver lies within
        ``passthrough_max_m`` of the captured reach's downstream end. Handles
        culverts and short canal crossings without following a canal's
        course for kilometers.
    dem_trace
        Follow a D8 flow-direction raster downhill from the downstream end
        until it reaches a natural flowline. This is the physically based
        method for the valley floor. Use a DEM that is NOT burned with canal
        lines (for example 3DEP lidar or 1/3 arc-second conditioned without
        NHD burning); the NHDPlus HR hydrodem is conditioned with burn lines
        and can route water back into the removed canals.
    extension
        Extend the reach's downstream tail in a straight line and take the
        first natural flowline crossed. Works in confined canyon reaches.

Each accepted link is checked against the working graph so no combination of
repairs can create a cycle. Receivers are always natural, retained flowlines.

Inputs (from NHD_PlusHR.py):

    prepared_flowlines, prepared_catchments

Outputs written to the same GeoPackage (layer names do not change with
``remove_artificial``; with it False, ``natural_flowlines`` also holds the
retained canals, labeled by ``class_reason``):

    natural_flowlines     retained network with final to_source_id
    removed_flowlines     canals, pipelines, divergences, side channels
    natural_repairs       reconnection geometry (trace, extension, passthrough)
    natural_catchments    every prepared catchment with its network role
    natural_catchment_traces
                          D8 traces that routed no-downstream catchments
    cracked_ditches       one row per polygon part of each ditch catchment

QA outputs in ``domain_qa/natural_network``:

    natural_network_qa.json, natural_repairs.csv, and
    natural_network_config.toml. Maps are drawn by Plotting.py.

Reroute.py should read ``natural_flowlines`` and ``natural_catchments``.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from utils import lower_columns, write_layer, write_toml

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point
from tqdm import tqdm

# Split-out parts of this stage (see each module's docstring). The geometry
# helpers and D8 offsets are re-exported here for older imports.
from refactor_cracking import DitchCrackingMixin
from refactor_geometry import (  # noqa: F401
    D8Tracer, downstream_end, downstream_part, raster_cell_size_m,
    tail_heading)
from refactor_reconnect import ReconnectionMixin
from ditch_pieces import drop_slivers  # noqa: F401
from terrain_trace import ESRI_D8_OFFSETS, INTERNAL_D8_OFFSETS  # noqa: F401

# =============================================================================
# Constants
# =============================================================================

VALID_METHODS = ("passthrough", "dem_trace", "extension")


# =============================================================================
# Configuration
# =============================================================================


class NaturalNetworkConfig:
    """Stores settings for building the natural dendritic network.

    Args:
        data_dir: Folder containing the prepared GeoPackage.
        gpkg_name: Prepared GeoPackage file name; outputs are written to it.
        flow_direction: Optional D8 raster as ``(folder, file_name)``.
            Required for the ``dem_trace`` method.
        flow_direction_encoding: ``esri`` (1-128) or ``internal`` (0-8,
            the Route_Orphan_Catchments convention).
        outlet_mode: ``all`` (default): every natural network end is an
            outlet (flowlines leaving the domain and, with
            ``outlets_include_terminals``, NHD terminal networks), so a
            domain can drain out in several places, as an HU4 does.
            ``single``: one outlet, the largest domain-leaving network.
        min_outlet_area_km2: In ``all`` mode, networks smaller than this
            (default 5 km2, mostly closed basins) are not outlets; their
            catchments are left for Route_Orphans to route to a neighbor or
            keep as sinks.
        outlets_include_terminals: In ``all`` mode, NHD terminal networks
            (closed basins, network ends at the border) are outlets too.
        outlet_source_id: Optional explicit outlet. Otherwise the natural
            flowline leaving the domain with the most upstream flowlines.
        flowline_layer: Prepared flowline layer name.
        catchment_layer: Prepared catchment layer name.
        work_crs: Projected CRS for distances.
        remove_artificial: Remove canals, ditches, and pipelines. When False,
            artificial-FType reaches stay in the network (``class_reason =
            artificial_retained``), no reaches are captured, and only
            divergences are removed. ``force_artificial_ids`` are still
            removed either way, since they are explicit.
        artificial_ftypes: NHD FType codes treated as artificial.
        natural_name_pattern: Regex; an artificial-FType reach whose name
            matches this (and not ``artificial_name_pattern``) is treated as
            a channelized natural stream and kept.
        artificial_name_pattern: Regex marking names as artificial.
        force_natural_ids: source_ids always treated as natural.
        force_artificial_ids: source_ids always removed as artificial.
        drop_minor_divergences: Remove Divergence = 2 flowlines.
        drop_divergence_branches: Also remove downstream side-channel reaches
            whose only source is a removed minor divergence.
        remove_canal_fed: With ``remove_artificial``, also remove natural
            reaches fed only by canals: ``canal_fed`` roots and the reaches
            below them until a naturally sourced tributary joins. Has no
            effect when ``remove_artificial`` is False (nothing is canal-fed).
            Protect specific reaches with ``force_natural_ids``.
        keep_named_distributaries: Keep a divergence-fed branch if any reach
            in it carries a natural stream name (``natural_name_pattern`` and
            not ``artificial_name_pattern``), for example Baker Creek, a
            braided spring creek fed by Gallatin River divergences. Unnamed
            braids are removed. Kept branches are listed in the QA report;
            use ``force_artificial_ids`` to remove any that are braids.
        preserve_ditch_routing: Keep ditch routing for catchments of removed
            ditches, and of divergence/canal-fed reaches whose path runs
            through a ditch: follow the original NHD path through removed
            reaches to the first natural flowline. When False (default),
            those catchments are left pending for Route_Orphans.py.
        trace_no_downstream: When a catchment's path ends without reaching a
            natural flowline, trace D8 from the end of the path's last
            flowline to a natural flowline. Needs the flow-direction raster.
        crack_ditches: Write ``cracked_ditches`` (one row per polygon part
            of each ditch catchment, ID ``<catchment_id>_NN``) and record
            trace contributors by ditch part. Routing is unchanged.
        crack_at_huc12: Cut ditch catchments at WBD HUC12 boundaries before
            any other cracking, so every piece lies in one HUC12 (needs
            ``huc12_layer``; skipped with a note if it is missing).
        huc12_layer: HUC12 polygon layer (from NHD_PlusHR.py).
        huc12_crack_min_m2: Boundary fragments smaller than this join the
            touching part of the same ditch (WBD and catchment edges rarely
            match exactly).
        huc12_crack_min_width_m: Boundary fragments thinner than this on
            average (2 x area / perimeter) join a touching part too.
        terrain_crack_ditches: Split each ditch part by D8 receiver (needs
            ``flow_direction``) and record ``cracked_to_catchment_id``.
        terrain_crack_min_m2: Pieces smaller than this (default 1 ha) are
            merged into a neighboring piece of the same part. Larger values
            give fewer pieces but mix drainage: at 5 ha, about 60% of pieces
            drain mostly to receivers other than their own.
        terrain_crack_min_share: Pieces smaller than this share of their
            part are merged too (0 = off).
        terrain_crack_keep_purity: A part whose majority receiver gets at
            least this share of its cells stays whole (one piece).
        terrain_crack_tile_m: Ditch parts are cracked in square tiles of
            this size (by centroid), each reading only its own window
            (padded by 1.5 x ``dem_max_trace_m``), so memory stays bounded
            on large domains such as a whole HU4 (0 = one window).
        terrain_crack_sieve_m2: Before polygonizing, groups of cells smaller
            than this (default 0.5 ha) join their largest neighbor, which
            removes D8 speckle on flat ground (0 = off).
        terrain_crack_pad_m: Margin around the ditch parts for the raster
            window; traces leaving it get no receiver.
        record_trace_contributors: Record the catchments each accepted
            repair path passes through on the receiver's catchment
            (``trace_contributor_ids``).
        trace_contributor_min_m: Minimum path length inside a catchment for
            it to count as passed through.
        connect_mapped_sinks: Also try to reconnect natural reaches that end
            at a mapped NHDPlus sink. Reaches that cannot be connected stay
            sinks (``network_status = mapped_sink``).
        methods: Reconnection methods in the order tried.
        passthrough_max_m: Maximum end-to-receiver distance for passthrough.
        dem_max_trace_m: Maximum D8 trace length.
        dem_snap_m: Distance from a trace cell center to a natural flowline
            that counts as reaching it. Defaults to 1.5 cell widths (>= 15 m).
        extension_m: Straight extension length.
        extension_tail_m: Length of the downstream tail used for heading.
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        flow_direction: tuple[str | Path, str] | None = None,
        flow_direction_encoding: str = "esri",
        outlet_source_id: str | None = None,
        outlet_mode: str = "all",
        min_outlet_area_km2: float = 5.0,
        outlets_include_terminals: bool = True,
        flowline_layer: str = "prepared_flowlines",
        catchment_layer: str = "prepared_catchments",
        work_crs: str = "EPSG:5070",
        remove_artificial: bool = True,
        artificial_ftypes: tuple[int, ...] = (336, 428),
        natural_name_pattern: str = (
            r"\b(?:creek|river|fork|slough|spring|branch|run)\b"
        ),
        artificial_name_pattern: str = (
            r"\b(?:ditch|canal|lateral|drain|flume|pipeline)\b"
        ),
        force_natural_ids: tuple[str, ...] = (),
        force_artificial_ids: tuple[str, ...] = (),
        drop_minor_divergences: bool = True,
        drop_divergence_branches: bool = True,
        remove_canal_fed: bool = True,
        keep_named_distributaries: bool = True,
        connect_mapped_sinks: bool = True,
        preserve_ditch_routing: bool = False,
        trace_no_downstream: bool = True,
        crack_ditches: bool = True,
        crack_at_huc12: bool = True,
        huc12_layer: str = "prepared_huc12",
        huc12_crack_min_m2: float = 10000.0,
        huc12_crack_min_width_m: float = 20.0,
        terrain_crack_ditches: bool = True,
        terrain_crack_min_m2: float = 10000.0,
        terrain_crack_min_share: float = 0.0,
        terrain_crack_keep_purity: float = 0.98,
        terrain_crack_sieve_m2: float = 5000.0,
        terrain_crack_tile_m: float = 100000.0,
        terrain_crack_pad_m: float = 5000.0,
        record_trace_contributors: bool = True,
        trace_contributor_min_m: float = 10.0,
        methods: tuple[str, ...] = ("passthrough", "dem_trace", "extension"),
        passthrough_max_m: float = 150.0,
        dem_max_trace_m: float = 10000.0,
        dem_snap_m: float | None = None,
        extension_m: float = 250.0,
        extension_tail_m: float = 30.0,
    ) -> None:
        """Initializes and validates natural-network settings."""
        self.data_dir = Path(data_dir)
        self.gpkg_name = str(gpkg_name)

        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        self.flow_direction: tuple[Path, str] | None = None
        if flow_direction is not None:
            folder, file_name = flow_direction
            self.flow_direction = (Path(folder), str(file_name))
            if not self.flow_direction_path.exists():
                raise FileNotFoundError(
                    f"Flow-direction raster not found: "
                    f"{self.flow_direction_path}"
                )

        self.remove_artificial = bool(remove_artificial)

        self.flow_direction_encoding = str(flow_direction_encoding).lower()
        if self.flow_direction_encoding not in ("esri", "internal"):
            raise ValueError("flow_direction_encoding: 'esri' or 'internal'.")

        self.outlet_mode = str(outlet_mode).lower()
        if self.outlet_mode not in ("all", "single"):
            raise ValueError("outlet_mode must be 'all' or 'single'.")
        self.min_outlet_area_km2 = float(min_outlet_area_km2)
        self.outlets_include_terminals = bool(outlets_include_terminals)
        self.outlet_source_id = (
            str(outlet_source_id) if outlet_source_id else None
        )
        self.flowline_layer = str(flowline_layer)
        self.catchment_layer = str(catchment_layer)
        self.work_crs = str(work_crs)

        self.artificial_ftypes = tuple(int(v) for v in artificial_ftypes)
        self.natural_name_pattern = str(natural_name_pattern)
        self.artificial_name_pattern = str(artificial_name_pattern)
        self.force_natural_ids = tuple(str(v) for v in force_natural_ids)
        self.force_artificial_ids = tuple(
            str(v) for v in force_artificial_ids
        )

        overlap = set(self.force_natural_ids) & set(self.force_artificial_ids)
        if overlap:
            raise ValueError(
                f"IDs forced both natural and artificial: {sorted(overlap)}"
            )

        self.drop_minor_divergences = bool(drop_minor_divergences)
        self.drop_divergence_branches = bool(drop_divergence_branches)
        self.remove_canal_fed = bool(remove_canal_fed)
        self.keep_named_distributaries = bool(keep_named_distributaries)
        self.connect_mapped_sinks = bool(connect_mapped_sinks)
        self.preserve_ditch_routing = bool(preserve_ditch_routing)
        self.trace_no_downstream = bool(trace_no_downstream)
        self.crack_ditches = bool(crack_ditches)
        self.crack_at_huc12 = bool(crack_at_huc12)
        self.huc12_layer = str(huc12_layer)
        self.huc12_crack_min_m2 = float(huc12_crack_min_m2)
        self.huc12_crack_min_width_m = float(huc12_crack_min_width_m)
        self.terrain_crack_ditches = bool(terrain_crack_ditches)
        self.terrain_crack_min_m2 = float(terrain_crack_min_m2)
        self.terrain_crack_min_share = float(terrain_crack_min_share)
        self.terrain_crack_keep_purity = float(terrain_crack_keep_purity)
        self.terrain_crack_sieve_m2 = float(terrain_crack_sieve_m2)
        self.terrain_crack_tile_m = float(terrain_crack_tile_m)
        self.terrain_crack_pad_m = float(terrain_crack_pad_m)
        self.record_trace_contributors = bool(record_trace_contributors)
        self.trace_contributor_min_m = float(trace_contributor_min_m)

        self.methods = tuple(str(m).lower() for m in methods)
        invalid = set(self.methods) - set(VALID_METHODS)
        if invalid:
            raise ValueError(
                f"Unknown methods {sorted(invalid)}; valid: {VALID_METHODS}"
            )
        if "dem_trace" in self.methods and self.flow_direction is None:
            if self.remove_artificial or self.connect_mapped_sinks:
                raise ValueError(
                    "methods includes 'dem_trace' but no flow_direction "
                    "raster was given. Supply one or remove 'dem_trace'."
                )
            # Without canal removal almost nothing is captured, so the DEM
            # is optional; drop the method instead of failing.
            self.methods = tuple(m for m in self.methods if m != "dem_trace")

        self.passthrough_max_m = float(passthrough_max_m)
        self.dem_max_trace_m = float(dem_max_trace_m)
        self.dem_snap_m = float(dem_snap_m) if dem_snap_m else None
        self.extension_m = float(extension_m)
        self.extension_tail_m = float(extension_tail_m)

        for name in ("passthrough_max_m", "dem_max_trace_m",
                     "extension_m", "extension_tail_m"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be greater than zero.")

    @property
    def gpkg_path(self) -> Path:
        """Returns the prepared/output GeoPackage path."""
        return self.data_dir / self.gpkg_name

    @property
    def flow_direction_path(self) -> Path | None:
        """Returns the flow-direction raster path, if configured."""
        if self.flow_direction is None:
            return None
        return self.flow_direction[0] / self.flow_direction[1]

    @property
    def qa_dir(self) -> Path:
        """Returns the natural-network QA folder."""
        return self.data_dir / "domain_qa" / "natural_network"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "flow_direction": (
                [str(self.flow_direction[0]), self.flow_direction[1]]
                if self.flow_direction
                else []
            ),
            "flow_direction_encoding": self.flow_direction_encoding,
            "outlet_source_id": self.outlet_source_id or "",
            "outlet_mode": self.outlet_mode,
            "min_outlet_area_km2": self.min_outlet_area_km2,
            "outlets_include_terminals": self.outlets_include_terminals,
            "flowline_layer": self.flowline_layer,
            "catchment_layer": self.catchment_layer,
            "work_crs": self.work_crs,
            "remove_artificial": self.remove_artificial,
            "artificial_ftypes": list(self.artificial_ftypes),
            "natural_name_pattern": self.natural_name_pattern,
            "artificial_name_pattern": self.artificial_name_pattern,
            "force_natural_ids": list(self.force_natural_ids),
            "force_artificial_ids": list(self.force_artificial_ids),
            "drop_minor_divergences": self.drop_minor_divergences,
            "drop_divergence_branches": self.drop_divergence_branches,
            "remove_canal_fed": self.remove_canal_fed,
            "keep_named_distributaries": self.keep_named_distributaries,
            "connect_mapped_sinks": self.connect_mapped_sinks,
            "preserve_ditch_routing": self.preserve_ditch_routing,
            "trace_no_downstream": self.trace_no_downstream,
            "crack_ditches": self.crack_ditches,
            "crack_at_huc12": self.crack_at_huc12,
            "huc12_layer": self.huc12_layer,
            "huc12_crack_min_m2": self.huc12_crack_min_m2,
            "huc12_crack_min_width_m": self.huc12_crack_min_width_m,
            "terrain_crack_ditches": self.terrain_crack_ditches,
            "terrain_crack_min_m2": self.terrain_crack_min_m2,
            "terrain_crack_min_share": self.terrain_crack_min_share,
            "terrain_crack_keep_purity": self.terrain_crack_keep_purity,
            "terrain_crack_sieve_m2": self.terrain_crack_sieve_m2,
            "terrain_crack_tile_m": self.terrain_crack_tile_m,
            "terrain_crack_pad_m": self.terrain_crack_pad_m,
            "record_trace_contributors": self.record_trace_contributors,
            "trace_contributor_min_m": self.trace_contributor_min_m,
            "methods": list(self.methods),
            "passthrough_max_m": self.passthrough_max_m,
            "dem_max_trace_m": self.dem_max_trace_m,
            "dem_snap_m": self.dem_snap_m or 0.0,
            "extension_m": self.extension_m,
            "extension_tail_m": self.extension_tail_m,
        }


# =============================================================================
# Natural network builder
# =============================================================================


class NaturalNetworkBuilder(ReconnectionMixin, DitchCrackingMixin):
    """Builds the natural dendritic network and catchment network roles.

    Reconnection methods come from ``refactor_reconnect.ReconnectionMixin``
    and ditch cracking from ``refactor_cracking.DitchCrackingMixin``.

    Args:
        config: Natural-network settings.
    """

    def __init__(self, config: NaturalNetworkConfig) -> None:
        """Initializes the builder."""
        self.config = config
        self.flowlines = gpd.GeoDataFrame()
        self.catchments = gpd.GeoDataFrame()
        self.repairs: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Builds and writes the natural network.

        Returns:
            JSON-compatible QA report.
        """
        self._load()
        self._classify()
        self._prune_divergence_branches()

        graph = self._natural_graph()
        self._reconnect(graph)
        self.ditch_parts = self._crack_ditches()

        outlets = self._select_outlets(graph)
        self._finalize(graph, outlets)

        catchments = self._catchment_roles()
        report = self._report(graph, outlets, catchments)
        self._write(catchments, report)

        return report

    # ------------------------------------------------------------------
    # Loading and classification
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Reads prepared layers and normalizes IDs."""
        path = self.config.gpkg_path

        flowlines = lower_columns(
            gpd.read_file(path, layer=self.config.flowline_layer)
        ).to_crs(self.config.work_crs)
        catchments = lower_columns(
            gpd.read_file(path, layer=self.config.catchment_layer)
        ).to_crs(self.config.work_crs)

        required = {"source_id", "to_source_id", "ftype", "divergence"}
        missing = required - set(flowlines.columns)
        if missing:
            raise KeyError(
                f"{self.config.flowline_layer} is missing {sorted(missing)}. "
                "Re-run NHD_PlusHR.py to write the current prepared schema."
            )

        flowlines["source_id"] = flowlines["source_id"].astype(str)
        flowlines["to_source_id"] = flowlines["to_source_id"].map(
            lambda v: str(v) if isinstance(v, str) and v else None
        )
        if flowlines["source_id"].duplicated().any():
            raise ValueError("Duplicate flowline source_id values.")

        flowlines["original_to_source_id"] = flowlines["to_source_id"]
        catchments["source_id"] = catchments["source_id"].astype(str)

        self.flowlines = flowlines.set_index("source_id", drop=False)
        self.catchments = catchments

    def _classify(self) -> None:
        """Labels each flowline natural, artificial, or minor_divergence.

        With ``remove_artificial=False``, artificial-FType reaches keep
        ``flow_class = natural`` (they stay in the network), so a canal that
        is itself a minor divergence is still removed as a divergence.
        """
        f = self.flowlines
        names = f.get("source_name", pd.Series("", index=f.index))
        names = names.fillna("").astype(str)

        natural_name = names.str.contains(
            self.config.natural_name_pattern, case=False, regex=True
        ) & ~names.str.contains(
            self.config.artificial_name_pattern, case=False, regex=True
        )

        artificial = f["ftype"].isin(self.config.artificial_ftypes)
        channelized = artificial & natural_name

        f["flow_class"] = "natural"
        f["class_reason"] = "natural_ftype"

        if self.config.remove_artificial:
            f.loc[artificial, ["flow_class", "class_reason"]] = [
                "artificial", "artificial_ftype",
            ]
        else:
            f.loc[artificial, "class_reason"] = "artificial_retained"

        f.loc[channelized, ["flow_class", "class_reason"]] = [
            "natural", "channelized_natural_name",
        ]

        if self.config.drop_minor_divergences:
            minor = (f["divergence"] == 2) & (f["flow_class"] == "natural")
            f.loc[minor, ["flow_class", "class_reason"]] = [
                "minor_divergence", "divergence_2",
            ]

        forced_natural = f.index.isin(self.config.force_natural_ids)
        forced_artificial = f.index.isin(self.config.force_artificial_ids)
        f.loc[forced_natural, ["flow_class", "class_reason"]] = [
            "natural", "forced_natural",
        ]
        f.loc[forced_artificial, ["flow_class", "class_reason"]] = [
            "artificial", "forced_artificial",
        ]

        unknown = set(self.config.force_natural_ids) | set(
            self.config.force_artificial_ids
        )
        unknown -= set(f.index)
        if unknown:
            tqdm.write(f"WARNING: forced IDs not in flowlines: {sorted(unknown)}")

    def _prune_divergence_branches(self) -> None:
        """Removes side channels fed only by removed minor divergences.

        Each root of the natural graph is labeled by what originally fed it:

            headwater        NHD StartFlag = 1, or no original upstream
            canal_fed        an artificial flowline fed it (spring creeks,
                             return channels): kept as a natural headwater
            divergence_fed   only removed minor divergences fed it

        A natural flowline is kept if any natural source reaches it, so a
        side channel is removed only until a sourced tributary joins it.
        Roots that count as unsourced: ``divergence_fed`` (when
        ``drop_divergence_branches``) and ``canal_fed`` (when
        ``remove_canal_fed`` with ``remove_artificial``). Removed reaches are
        labeled ``divergence_branch`` if only divergences feed them, else
        ``canal_fed_branch``. Divergence-only components with their own
        stream name are kept as named distributaries; canal-fed branches are
        removed regardless of name (use ``force_natural_ids`` to keep one).
        """
        f = self.flowlines
        f["source_class"] = None

        natural = f.index[f["flow_class"] == "natural"]
        natural_set = set(natural)

        original_upstream: dict[str, list[str]] = {}
        for source_id, to_id in zip(f.index, f["original_to_source_id"]):
            if isinstance(to_id, str):
                original_upstream.setdefault(to_id, []).append(source_id)

        graph = nx.DiGraph()
        graph.add_nodes_from(natural)
        graph.add_edges_from(
            (s, t)
            for s, t in zip(natural, f.loc[natural, "original_to_source_id"])
            if t in natural_set
        )

        start_flag = f.get("start_flag", pd.Series(0, index=f.index))

        for node in natural:
            if graph.in_degree(node) > 0:
                continue

            feeders = original_upstream.get(node, [])
            classes = set(f.loc[feeders, "flow_class"]) if feeders else set()

            if start_flag.get(node, 0) == 1 or not feeders:
                f.at[node, "source_class"] = "headwater"
            elif "artificial" in classes:
                f.at[node, "source_class"] = "canal_fed"
            elif classes == {"minor_divergence"}:
                f.at[node, "source_class"] = "divergence_fed"
            else:
                f.at[node, "source_class"] = "headwater"

        unsourced_classes: set[str] = set()
        if self.config.drop_divergence_branches:
            unsourced_classes.add("divergence_fed")
        if self.config.remove_artificial and self.config.remove_canal_fed:
            unsourced_classes.add("canal_fed")

        if not unsourced_classes:
            return

        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Original natural network contains a cycle.")

        order = list(nx.topological_sort(graph))

        def propagate(unsourced: set[str]) -> dict[str, bool]:
            sourced: dict[str, bool] = {}
            for node in order:
                if graph.in_degree(node) == 0:
                    sourced[node] = f.at[node, "source_class"] not in unsourced
                else:
                    sourced[node] = any(
                        sourced[parent] for parent in graph.predecessors(node)
                    )
            return sourced

        sourced_all = propagate(unsourced_classes)
        removed = {node for node, ok in sourced_all.items() if not ok}

        # Reaches still unsourced when canal-fed roots count as sources are
        # fed only by divergences; the rest involve a canal-fed root.
        if "divergence_fed" in unsourced_classes:
            sourced_div = propagate({"divergence_fed"})
            branch = {n for n in removed if not sourced_div[n]}
        else:
            branch = set()
        canal_branch = removed - branch

        if self.config.keep_named_distributaries and branch:
            kept = self._named_distributary_nodes(
                graph, branch, original_upstream
            )
            branch -= kept
            roots = [n for n in kept if f.at[n, "source_class"]]
            f.loc[roots, "source_class"] = "named_distributary"
            f.loc[sorted(kept), "class_reason"] = "named_distributary"

        f.loc[sorted(branch), ["flow_class", "class_reason"]] = [
            "divergence_branch", "fed_only_by_minor_divergence",
        ]
        f.loc[sorted(canal_branch), ["flow_class", "class_reason"]] = [
            "canal_fed_branch", "fed_only_by_canal",
        ]

        # Explicitly protected reaches stay, whatever feeds them.
        protected = f.index.isin(self.config.force_natural_ids)
        f.loc[protected, ["flow_class", "class_reason"]] = [
            "natural", "forced_natural",
        ]

    def _named_distributary_nodes(
        self,
        graph: nx.DiGraph,
        branch: set[str],
        original_upstream: dict[str, list[str]],
    ) -> set[str]:
        """Returns branch nodes in components that carry a natural name.

        The divergence reaches that feed a branch have no upstream link in
        the dendritic VAA graph, so the parent channel's name cannot be
        recovered from prepared layers. The rule is therefore name-based:
        a branch component is kept if any reach has a natural stream name.
        """
        f = self.flowlines
        names = (
            f.get("source_name", pd.Series("", index=f.index))
            .fillna("")
            .astype(str)
        )
        natural_name = names.str.contains(
            self.config.natural_name_pattern, case=False, regex=True
        ) & ~names.str.contains(
            self.config.artificial_name_pattern, case=False, regex=True
        )

        kept: set[str] = set()
        for component in nx.weakly_connected_components(graph.subgraph(branch)):
            if natural_name.loc[list(component)].any():
                kept |= component

        return kept

    # ------------------------------------------------------------------
    # Graph and reconnection
    # ------------------------------------------------------------------

    def _natural_ids(self) -> pd.Index:
        """Returns retained natural flowline IDs."""
        return self.flowlines.index[self.flowlines["flow_class"] == "natural"]

    def _natural_graph(self) -> nx.DiGraph:
        """Builds the working graph of natural-to-natural original links."""
        f = self.flowlines
        natural = self._natural_ids()
        natural_set = set(natural)

        f["to_source_id"] = [
            t if t in natural_set else None
            for t in f["original_to_source_id"]
        ]
        f.loc[~f.index.isin(natural_set), "to_source_id"] = None

        graph = nx.DiGraph()
        graph.add_nodes_from(natural)
        graph.add_edges_from(
            (s, t)
            for s, t in zip(natural, f.loc[natural, "to_source_id"])
            if isinstance(t, str)
        )
        return graph












    # ------------------------------------------------------------------
    # Outlet, status, and natural upstream area
    # ------------------------------------------------------------------

    def _select_outlets(self, graph: nx.DiGraph) -> list[str]:
        """Returns the outlets: one (explicit or ``single``) or every
        natural network end (``all``), largest first.

        In ``all`` mode, network ends that leave the domain are outlets,
        and NHD terminal networks too with ``outlets_include_terminals``.
        Unresolved captured reaches are not outlets. Networks below
        ``min_outlet_area_km2`` are skipped. Size is the natural catchment
        area draining to each end.
        """
        cfg = self.config
        if cfg.outlet_source_id is not None or cfg.outlet_mode == "single":
            return [self._select_outlet(graph)]

        f = self.flowlines
        status = f.get("dn_status", pd.Series("", index=f.index))
        net = f.get("network_status", pd.Series("", index=f.index))
        accepted = {"outside_domain", "outside_source"}
        if cfg.outlets_include_terminals:
            accepted.add("terminal")
        ends = [n for n in graph if graph.out_degree(n) == 0
                and status.get(n) in accepted
                and net.get(n) not in ("repaired", "unresolved")]

        area = self._network_area(graph)
        ends = [n for n in ends if area.get(n, 0.0) >= cfg.min_outlet_area_km2]
        if not ends:
            return [self._select_outlet(graph)]
        ends.sort(key=lambda n: -area.get(n, 0.0))
        tqdm.write(
            f"Outlets: {len(ends)} (largest {ends[0]}, "
            f"{area.get(ends[0], 0.0):,.1f} km2 natural catchment area)"
        )
        return ends

    def _network_area(self, graph: nx.DiGraph) -> dict[str, float]:
        """Natural catchment area accumulated down the graph."""
        own = (self.catchments.assign(a=self.catchments.geometry.area / 1e6)
               .groupby("source_id")["a"].sum())
        area = {node: float(own.get(node, 0.0)) for node in graph}
        for node in nx.topological_sort(graph):
            for child in graph.successors(node):
                area[child] += area[node]
        return area

    def _select_outlet(self, graph: nx.DiGraph) -> str:
        """Returns the explicit outlet or the best domain-leaving flowline.

        Ranks by upstream flowline count, not TotDASqKm, because NHDPlus
        accumulates drainage area through canals in irrigated valleys.
        """
        f = self.flowlines

        if self.config.outlet_source_id is not None:
            outlet = self.config.outlet_source_id
            if outlet not in graph:
                raise ValueError(
                    f"outlet_source_id {outlet} is not a retained natural "
                    "flowline."
                )
            return outlet

        status = f.get("dn_status", pd.Series("", index=f.index))
        leaving = [
            node
            for node in graph
            if graph.out_degree(node) == 0
            and status.get(node) in ("outside_domain", "outside_source")
        ]
        candidates = leaving or [
            node for node in graph if graph.out_degree(node) == 0
        ]

        outlet = max(candidates, key=lambda n: len(nx.ancestors(graph, n)))
        tqdm.write(
            f"Outlet: {outlet} "
            f"({len(nx.ancestors(graph, outlet)):,} upstream flowlines)"
        )
        return outlet

    def _finalize(self, graph: nx.DiGraph, outlets: list[str]) -> None:
        """Assigns network status, outlet reach, and natural upstream area.

        Every flowline draining to an outlet gets ``reaches_outlet`` = 1 and
        ``outlet_id`` (the outlet it drains to).
        """
        f = self.flowlines
        natural = self._natural_ids()

        outlet_of: dict[str, str] = {}
        for outlet in outlets:
            for node in nx.ancestors(graph, outlet) | {outlet}:
                outlet_of.setdefault(node, outlet)
        f["outlet_id"] = f.index.map(outlet_of)
        f["reaches_outlet"] = f["outlet_id"].notna().astype(int)
        outlet_set = set(outlets)
        f["is_outlet"] = f.index.isin(outlet_set).astype(int)

        dn_status = f.get("dn_status", pd.Series("", index=f.index))

        for node in natural:
            if f.at[node, "network_status"] in ("repaired", "unresolved"):
                continue
            if node in outlet_set:
                f.at[node, "network_status"] = "outlet"
            elif graph.out_degree(node) > 0:
                f.at[node, "network_status"] = "linked"
            elif dn_status.get(node) == "terminal":
                f.at[node, "network_status"] = "mapped_sink"
            elif dn_status.get(node) in ("outside_domain", "outside_source"):
                f.at[node, "network_status"] = "leaves_domain"
            else:
                f.at[node, "network_status"] = "unresolved"

        removed = ~f.index.isin(natural)
        f.loc[removed, "network_status"] = "removed"
        f.loc[removed, "reaches_outlet"] = 0
        f.loc[removed, "outlet_id"] = None

        # Natural upstream area: own catchment areas accumulated down the
        # final natural graph. Independent of NHD TotDASqKm.
        own_area = (
            self.catchments.assign(a=self.catchments.geometry.area / 1e6)
            .groupby("source_id")["a"]
            .sum()
        )
        area = {node: float(own_area.get(node, 0.0)) for node in graph}
        for node in nx.topological_sort(graph):
            for child in graph.successors(node):
                area[child] += area[node]
        f["natural_upstream_area_km2"] = f.index.map(area)

    # ------------------------------------------------------------------
    # Catchment roles
    # ------------------------------------------------------------------

    def _catchment_roles(self) -> gpd.GeoDataFrame:
        """Labels each catchment by the network role of its flowline.

        network_role values:

            natural             owns a retained natural flowline
            removed_artificial  owns a removed canal/pipeline
            removed_divergence  owns a removed minor divergence or branch
            removed_canal_fed   owns a removed canal-fed reach
            nhd_sink            NHDPlus sink catchment (no flowline)
            missing_flowline    no matching prepared flowline

        HRU routing (``hru_to_source_id``, ``hru_routing``) is resolved here,
        alongside the flowline routing; see the module docstring.
        """
        catchments = self.catchments.copy()
        f = self.flowlines

        flow_class = catchments["source_id"].map(f["flow_class"])
        role = pd.Series("missing_flowline", index=catchments.index)
        role[flow_class == "natural"] = "natural"
        role[flow_class == "artificial"] = "removed_artificial"
        role[flow_class.isin(("minor_divergence", "divergence_branch"))] = (
            "removed_divergence"
        )
        role[flow_class == "canal_fed_branch"] = "removed_canal_fed"

        if "source_fc" in catchments.columns:
            role[catchments["source_fc"] == "sink"] = "nhd_sink"

        catchments["network_role"] = role
        catchments["flowline_status"] = catchments["source_id"].map(
            f["network_status"]
        )
        catchments["to_source_id"] = catchments["source_id"].map(
            f["to_source_id"]
        )
        catchments["reaches_outlet"] = (
            catchments["source_id"].map(f["reaches_outlet"]).fillna(0)
            .astype(int)
        )
        catchments["area_km2"] = catchments.geometry.area / 1e6

        self._catchment_owners = set(catchments["source_id"])

        receivers, methods, path_ends = [], [], []
        for source_id, catchment_role in zip(
            catchments["source_id"], catchments["network_role"]
        ):
            receiver, method, last = self._hru_route(source_id, catchment_role)
            receivers.append(receiver)
            methods.append(method)
            path_ends.append(last)

        catchments["hru_to_source_id"] = receivers
        catchments["hru_routing"] = methods
        catchments["hru_path_end_source_id"] = path_ends
        catchments["hru_trace_distance_m"] = np.nan

        self._trace_catchment_paths(catchments)

        # Terrain cracking needs final HUC routing (to know which
        # catchments are valid receivers); contributors then use the pieces.
        self.ditch_parts = self._terrain_crack(catchments)
        self._record_trace_contributors()

        contributors = getattr(self, "trace_contributors", {})
        part_contributors = getattr(self, "trace_contributor_parts", {})
        catchments["trace_contributor_ids"] = [
            ",".join(sorted(contributors.get(source_id, ())))
            for source_id in catchments["source_id"]
        ]
        catchments["n_trace_contributors"] = [
            len(contributors.get(source_id, ()))
            for source_id in catchments["source_id"]
        ]
        catchments["trace_contributor_part_ids"] = [
            ",".join(sorted(part_contributors.get(source_id, ())))
            for source_id in catchments["source_id"]
        ]
        catchments["n_trace_contributor_parts"] = [
            len(part_contributors.get(source_id, ()))
            for source_id in catchments["source_id"]
        ]

        catchments["hru_next_source_id"] = [
            self._next_on_path(source_id, routing, receiver)
            for source_id, routing, receiver in zip(
                catchments["source_id"], catchments["hru_routing"],
                catchments["hru_to_source_id"],
            )
        ]
        catchments["hru_reaches_outlet"] = (
            catchments["hru_to_source_id"].map(f["reaches_outlet"])
            .fillna(0)
            .astype(int)
        )

        return catchments

    def _hru_route(
        self,
        source_id: str,
        role: str,
    ) -> tuple[str | None, str, str | None]:
        """Returns the natural flowline a catchment's HRU drains to.

        Removed-flowline catchments follow the removed flowline's original
        NHD downstream links through removed reaches to the first natural
        flowline. Which removed reaches may be passed through depends on
        ``preserve_ditch_routing``: when True, any removed reach (ditches
        included); when False, only divergence and canal-fed reaches, and
        ditch catchments are left pending.

        Returns:
            Receiver source_id (or None), the hru_routing method, and the
            last flowline on the path when it ended without a natural
            receiver (the start point for a flow trace).
        """
        f = self.flowlines
        canal = self.config.preserve_ditch_routing

        if role == "natural":
            return source_id, "own_flowline", None
        if role == "nhd_sink":
            return None, "pending_sink", None
        if role == "removed_artificial" and not canal:
            return None, "pending_ditch", None
        if role not in ("removed_artificial", "removed_divergence",
                        "removed_canal_fed"):
            return None, "pending_missing_flowline", None

        soft = {"minor_divergence", "divergence_branch", "canal_fed_branch"}
        passable = soft | ({"artificial"} if canal else set())

        node = f.at[source_id, "original_to_source_id"]
        last = source_id
        seen = {source_id}
        through_ditch = role == "removed_artificial"

        while isinstance(node, str) and node in f.index and node not in seen:
            seen.add(node)
            node_class = f.at[node, "flow_class"]
            if node_class == "natural":
                if role == "removed_artificial":
                    kind = "preserved_ditch"
                elif through_ditch:
                    kind = "preserved_via_ditch"
                elif role == "removed_divergence":
                    kind = "preserved_divergence"
                else:
                    kind = "preserved_canal_fed"
                return node, kind, None
            if node_class not in passable:
                return None, "pending_via_ditch", None
            if node_class == "artificial":
                through_ditch = True
            last = node
            node = f.at[node, "original_to_source_id"]

        # Path ended (terminal, loop, or left the domain) with no natural
        # receiver: trace from the end of the last flowline on the path.
        return None, "pending_no_downstream", last

    def _next_on_path(
        self,
        source_id: str,
        routing: str,
        receiver: str | None,
    ) -> str | None:
        """Returns the next flowline on a catchment's routing path that owns
        a catchment, for sequential catchment-to-catchment routing.

        Preserved and traced catchments follow their removed flowline's
        original NHD path. Instead of pointing every catchment on a ditch
        straight at the natural receiver at the ditch's end, each points at
        the next catchment along the ditch, so routing steps down the ditch
        one catchment at a time. When no catchment lies between the
        catchment and its receiver, the receiver is the next step.
        Own-flowline and pending catchments return None (Reroute.py uses the
        natural network for the former; the latter have no path yet).
        """
        if receiver is None or routing == "own_flowline" or str(
            routing
        ).startswith("pending"):
            return None

        f = self.flowlines
        owners = self._catchment_owners
        node = f.at[source_id, "original_to_source_id"]
        seen = {source_id}

        while isinstance(node, str) and node in f.index and node not in seen:
            if node == receiver or node in owners:
                return node
            seen.add(node)
            node = f.at[node, "original_to_source_id"]

        # Path ended before the receiver (traced catchments): the trace
        # carries the last step.
        return receiver

    def _trace_catchment_paths(self, catchments: gpd.GeoDataFrame) -> None:
        """Routes pending_no_downstream catchments by D8 flow trace.

        Starts at the downstream end of the last flowline on the
        catchment's path and follows D8 to the first natural flowline.
        Assigning an HRU to a receiver cannot create a loop in the flowline
        network, so no cycle check is needed here.
        """
        if not self.config.trace_no_downstream:
            return
        if self.config.flow_direction_path is None:
            tqdm.write("No flow-direction raster; no_downstream catchments "
                       "stay pending.")
            return

        f = self.flowlines
        todo = catchments.index[
            (catchments["hru_routing"] == "pending_no_downstream")
            & catchments["hru_path_end_source_id"].notna()
        ]
        if todo.empty:
            return

        ends = {
            idx: downstream_end(
                f.at[catchments.at[idx, "hru_path_end_source_id"], "geometry"]
            )
            for idx in todo
        }
        xs = [p.x for p in ends.values()]
        ys = [p.y for p in ends.values()]
        pad = self.config.dem_max_trace_m + 500.0
        tracer = D8Tracer(
            self.config.flow_direction_path,
            self.config.flow_direction_encoding,
            (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad),
            self.config.work_crs,
        )

        natural = f.loc[self._natural_ids()]
        tree = shapely.STRtree(natural.geometry.values)
        tree_ids = natural.index.to_numpy()
        snap = self.config.dem_snap_m or max(15.0, 1.5 * tracer.cell_size)

        self.catchment_traces: list[dict[str, Any]] = []
        for idx in tqdm(todo, desc="Tracing no-downstream catchments",
                        unit="catchment"):
            end = ends[idx]
            cells, stop = tracer.trace(end.x, end.y,
                                       self.config.dem_max_trace_m)
            if not cells:
                continue
            points = shapely.points(np.asarray(cells))
            hits = tree.query(points, predicate="dwithin", distance=snap)
            if len(hits[0]) == 0:
                continue

            first = int(np.argmin(hits[0]))
            cell_index, tree_index = int(hits[0][first]), int(hits[1][first])
            receiver = str(tree_ids[tree_index])
            line = LineString([end] + [Point(c) for c in
                                       cells[: cell_index + 1]])

            catchments.at[idx, "hru_to_source_id"] = receiver
            catchments.at[idx, "hru_routing"] = "traced_no_downstream"
            catchments.at[idx, "hru_trace_distance_m"] = float(line.length)
            self.catchment_traces.append({
                "catchment_id": catchments.at[idx, "catchment_id"],
                "path_end_source_id": catchments.at[
                    idx, "hru_path_end_source_id"],
                "receiver_source_id": receiver,
                "distance_m": float(line.length),
                "geometry": line,
            })

    # ------------------------------------------------------------------
    # QA and outputs
    # ------------------------------------------------------------------

    def _report(
        self,
        graph: nx.DiGraph,
        outlets: list[str],
        catchments: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Builds the QA report."""
        outlet = outlets[0]
        f = self.flowlines
        natural = f.loc[self._natural_ids()]
        repairs = pd.DataFrame(self.repairs)

        def counts(series: pd.Series) -> dict[str, int]:
            return {
                str(k): int(v)
                for k, v in series.value_counts(dropna=False).items()
            }

        role_area = catchments.groupby("network_role")["area_km2"].sum()
        not_reaching = catchments[
            (catchments["network_role"] == "natural")
            & (catchments["reaches_outlet"] == 0)
        ]

        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "outlet_source_id": outlet,
            "n_outlets": int(len(outlets)),
            "largest_outlets": {
                o: round(float(f.at[o, "natural_upstream_area_km2"]), 1)
                for o in outlets[:10]
            },
            "remove_artificial": self.config.remove_artificial,
            "is_dag": bool(nx.is_directed_acyclic_graph(graph)),
            "flow_class_counts": counts(f["flow_class"]),
            "class_reason_counts": counts(f["class_reason"]),
            "channelized_natural_ids": f.index[
                f["class_reason"] == "channelized_natural_name"
            ].tolist(),
            "root_source_class_counts": counts(
                natural["source_class"].dropna()
            ),
            "named_distributary_reaches": counts(
                natural.loc[
                    natural["class_reason"] == "named_distributary",
                    "source_name",
                ].fillna("unnamed")
            ),
            "natural_network_status_counts": counts(
                natural["network_status"]
            ),
            **self._crack_counts(),
            "trace_contributor_part_receivers": int(sum(
                1 for v in getattr(self, "trace_contributor_parts",
                                   {}).values() if v)),
            "trace_contributor_parts": int(len(set().union(
                *getattr(self, "trace_contributor_parts", {}).values()))
                if getattr(self, "trace_contributor_parts", {}) else 0),
            "trace_contributor_receivers": int(sum(
                1 for v in getattr(self, "trace_contributors", {}).values()
                if v)),
            "trace_contributor_catchments": int(len(set().union(
                *getattr(self, "trace_contributors", {}).values()))
                if getattr(self, "trace_contributors", {}) else 0),
            "repair_method_counts": (
                counts(repairs["method"].fillna("unresolved"))
                if not repairs.empty
                else {}
            ),
            "natural_flowlines": int(len(natural)),
            "natural_reaching_outlet": int(natural["reaches_outlet"].sum()),
            "catchment_area_by_role_km2": {
                str(k): round(float(v), 3) for k, v in role_area.items()
            },
            "natural_area_not_reaching_outlet_km2": round(
                float(not_reaching["area_km2"].sum()), 3
            ),
            "outlet_natural_upstream_area_km2": round(
                float(f.at[outlet, "natural_upstream_area_km2"]), 3
            ),
            "hru_routing_counts": counts(catchments["hru_routing"]),
            "hru_routing_area_km2": {
                str(k): round(float(v), 3)
                for k, v in catchments.groupby("hru_routing")["area_km2"]
                .sum()
                .items()
            },
        }

        if not repairs.empty:
            report["reconnect_by_reason"] = {
                str(reason): {
                    "candidates": int(len(group)),
                    "connected": int(group["method"].notna().sum()),
                }
                for reason, group in repairs.groupby("reconnect_reason")
            }
            accepted = repairs[repairs["method"].notna()]
            report["repair_distance_m"] = {
                method: {
                    "median": round(float(group["distance_m"].median()), 1),
                    "max": round(float(group["distance_m"].max()), 1),
                }
                for method, group in accepted.groupby("method")
            }
            failed = repairs["method"].isna()
            report["unresolved_ids"] = repairs.loc[
                failed & (repairs["reconnect_reason"] != "mapped_sink"),
                "source_id",
            ].tolist()
            report["sinks_left_unconnected_ids"] = repairs.loc[
                failed & (repairs["reconnect_reason"] == "mapped_sink"),
                "source_id",
            ].tolist()

        return report



    def _catchment_trace_layer(self) -> gpd.GeoDataFrame:
        """Returns the no-downstream catchment flow traces for review."""
        traces = getattr(self, "catchment_traces", [])
        if not traces:
            return gpd.GeoDataFrame(geometry=[], crs=self.config.work_crs)
        return gpd.GeoDataFrame(traces, geometry="geometry",
                                crs=self.config.work_crs)

    def _write(
        self,
        catchments: gpd.GeoDataFrame,
        report: dict[str, Any],
    ) -> None:
        """Writes layers, QA tables, map, and TOML snapshot."""
        cfg = self.config
        cfg.qa_dir.mkdir(parents=True, exist_ok=True)
        f = self.flowlines.reset_index(drop=True)

        natural = f[f["flow_class"] == "natural"].copy()
        removed = f[f["flow_class"] != "natural"].copy()

        repair_columns = ["source_id", "reconnect_reason",
                          "original_to_source_id",
                          "removed_receiver_class", "receiver_source_id",
                          "method", "distance_m", "passed_catchment_ids",
                          "passed_part_ids", "attempts"]
        repairs = pd.DataFrame(self.repairs, columns=repair_columns + ["geometry"])
        repair_layer = gpd.GeoDataFrame(
            repairs[repairs["geometry"].notna()],
            geometry="geometry",
            crs=cfg.work_crs,
        )

        layers = {
            "natural_flowlines": natural,
            "removed_flowlines": removed[
                [c for c in ("source_id", "original_to_source_id", "ftype",
                             "fcode", "source_name", "divergence",
                             "flow_class", "class_reason", "geometry")
                 if c in removed.columns]
            ],
            "natural_repairs": repair_layer,
            "natural_catchments": catchments,
            "natural_catchment_traces": self._catchment_trace_layer(),
            "cracked_ditches": self._cracked_ditch_layer(catchments),
        }

        for name, gdf in tqdm(layers.items(), desc="Writing", unit="layer"):
            write_layer(gpd.GeoDataFrame(gdf, crs=cfg.work_crs),
                        cfg.gpkg_path, name)

        repairs[repair_columns].to_csv(
            cfg.qa_dir / "natural_repairs.csv", index=False
        )
        (cfg.qa_dir / "natural_network_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "natural_network_config.toml")


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Builds the natural network for the full Gallatin domain."""
    config = NaturalNetworkConfig(
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        # Unburned DEM-derived D8 recommended (see module docstring).
        flow_direction=(
            Path(r"C:\Users\CND367\Documents\PRMS\rasters"),
            "Gallatin_10mflowdir.tif"),
        flow_direction_encoding="esri",
        methods=("passthrough", "dem_trace", "extension"),
        drop_divergence_branches=True,
        remove_artificial=True,
        remove_canal_fed=True,
        preserve_ditch_routing=True,
    )

    report = NaturalNetworkBuilder(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
