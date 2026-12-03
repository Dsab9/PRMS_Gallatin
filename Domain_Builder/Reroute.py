r"""Build the PRMS routing domain from the natural dendritic network.

This module reads the outputs of Repair_Flowline_Topology.py and turns them
into model segments and HRUs. Topology decisions (canal and divergence
removal, reconnection, HRU receivers) are already made upstream; this module
numbers, measures, and packages them.

Inputs (same GeoPackage):

    natural_flowlines
        source_id, to_source_id, network_status, repair_distance_m,
        is_outlet, plus NHD attributes.
    natural_catchments
        catchment_id, source_id, network_role, hru_to_source_id,
        hru_routing.
    natural_repairs (optional)
        Reconnection geometry for repaired reaches (DEM traces, extensions,
        passthrough connectors).
    prepared_waterbodies (optional)
        Clipped to the catchment footprint, with ftype.

Segments:
    Natural flowlines upstream of (and including) the outlet. Numbered in
    topological order, upstream before downstream, so every
    ``to_segment_id`` is greater than its ``segment_id`` (PRMS convention).
    ``seg_length_m`` is the flowline length plus, for repaired reaches, the
    reconnection distance, so the new flow path has travel length even though
    it is not a separate segment. With ``extend_segment_geometry`` the
    repaired segment's geometry also includes its reconnection path, so the
    drawn segment matches ``seg_length_m``; the path alone is kept in
    ``model_repairs``.

Catchments and HRUs:
    ``model_catchments`` keeps every field from natural_catchments
    (including ``to_source_id``, the final downstream flowline of each
    catchment's own flowline, and ``hru_to_source_id``) and adds the routing
    fields below plus segment IDs. ``model_hrus`` is the same set of polygons
    with a trimmed PRMS-only table, joinable on ``catchment_id``.

    ``to_catchment_id`` is the downstream catchment for catchment-based
    routing (for example an interactive model that routes through
    catchments selected from a flowline):

        own_flowline catchments   the catchment of the next downstream
                                  flowline that has one (flowlines without a
                                  catchment, such as some connectors, are
                                  skipped)
        preserved and traced      the next catchment along the original
        catchments                NHD path (``hru_next_source_id``), so
                                  ditches and braids route one catchment at
                                  a time; the receiving flowline's catchment
                                  when none lies between
        pending catchments        none until Route_Orphans.py assigns them
        outlet catchment          none

    Reconnection traces are part of the reach they start from (its segment
    geometry), never separate features, so selecting a trace selects that
    reach, and catchment routing starts from that reach's catchment.

    Every catchment gets a stable ``hru_id``. ``hru_segment`` is the segment
    of the catchment's ``hru_to_source_id`` when that flowline is a segment,
    otherwise 0. ``routing_status`` says which:

        routed                   hru_segment assigned
        receiver_not_in_network  receiver is a natural flowline that does not
                                 reach the outlet (mapped-sink chain or
                                 unresolved reach)
        pending_ditch, pending_via_ditch, pending_no_downstream,
        pending_sink, pending_missing_flowline
                                 carried from hru_routing; the orphan step
                                 assigns these

Outputs:

    model_segments, model_repairs, model_catchments, model_hrus,
    model_waterbodies                               (GeoPackage layers)
    segments.csv, catchments.csv, hru_to_segment.csv  (data_dir)
    domain_qa/routing_qa.json, domain_qa/routing_config.toml
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, pyogrio writer, TOML writer, column helpers).
from utils import lower_columns, write_layer, write_toml

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
import pyogrio
import shapely
from tqdm import tqdm

SQ_M_PER_ACRE = 4046.8564224

# Layers written by the previous Routing.py that this version no longer uses.
LEGACY_LAYERS = ("unrouted_catchments",)


# =============================================================================
# Geometry helpers
# =============================================================================


def extend_line(flowline, path):
    """Appends a reconnection path to the downstream end of a flowline.

    NHDPlus HR flowlines are often single-part MultiLineStrings and are
    digitized downstream; the path starts at the flowline's downstream end.
    Coordinates are concatenated directly rather than unioned, because a
    union nodes the line wherever a D8 staircase touches the flowline again.
    Falls back to keeping both parts when the endpoints do not meet.
    """
    line = flowline
    if line.geom_type == "MultiLineString":
        merged = shapely.line_merge(line)
        line = merged

    if path is None or path.is_empty:
        return flowline

    path_parts = list(getattr(path, "geoms", [path]))
    first = path_parts[0]

    if line.geom_type == "LineString":
        end = shapely.Point(line.coords[-1])
        start = shapely.Point(first.coords[0])
        if end.distance(start) < 1e-3:
            coords = list(line.coords) + list(first.coords)[1:]
            extended = shapely.LineString(coords)
            if len(path_parts) == 1:
                return extended
            return shapely.MultiLineString([extended] + path_parts[1:])

    parts = list(getattr(line, "geoms", [line])) + path_parts
    return shapely.MultiLineString(parts)


# =============================================================================
# Configuration
# =============================================================================


class RoutingConfig:
    """Stores PRMS routing-domain settings.

    Args:
        data_dir: Folder containing the GeoPackage.
        gpkg_name: GeoPackage file name; inputs are read from and outputs
            written to it.
        outlet_source_id: Optional explicit outlet. Defaults to the flowline
            flagged ``is_outlet`` by Repair_Flowline_Topology.py.
        flowline_layer: Natural flowline layer name.
        catchment_layer: Natural catchment layer name.
        waterbody_layer: Optional waterbody layer name.
        repair_layer: Optional reconnection-geometry layer name.
        extend_segment_geometry: Append each repaired segment's accepted
            reconnection path to its geometry.
        work_crs: Projected CRS for lengths and areas.
        add_repair_length: Add ``repair_distance_m`` to the length of
            repaired segments.
        waterbody_ftypes: NHD waterbody FTypes counted as open water for
            HRU waterbody fractions and segment flags. Default LakePond (390)
            and Reservoir (436); SwampMarsh (466) is excluded. Ignored if the
            waterbody layer has no ftype field.
        min_hru_area_m2: HRUs smaller than this are flagged (``small_hru``),
            not removed.
        remove_legacy_layers: Delete ``unrouted_catchments`` left by the
            original Routing.py.
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        outlet_source_id: str | None = None,
        flowline_layer: str = "natural_flowlines",
        catchment_layer: str = "natural_catchments",
        waterbody_layer: str = "prepared_waterbodies",
        repair_layer: str = "natural_repairs",
        extend_segment_geometry: bool = True,
        work_crs: str = "EPSG:5070",
        add_repair_length: bool = True,
        waterbody_ftypes: tuple[int, ...] = (390, 436),
        min_hru_area_m2: float = 0.0,
        remove_legacy_layers: bool = True,
    ) -> None:
        """Initializes and validates routing settings."""
        self.data_dir = Path(data_dir)
        self.gpkg_name = str(gpkg_name)

        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        self.outlet_source_id = (
            str(outlet_source_id) if outlet_source_id else None
        )
        self.flowline_layer = str(flowline_layer)
        self.catchment_layer = str(catchment_layer)
        self.waterbody_layer = str(waterbody_layer)
        self.repair_layer = str(repair_layer)
        self.extend_segment_geometry = bool(extend_segment_geometry)
        self.work_crs = str(work_crs)
        self.add_repair_length = bool(add_repair_length)
        self.waterbody_ftypes = tuple(int(v) for v in waterbody_ftypes)
        self.min_hru_area_m2 = float(min_hru_area_m2)
        self.remove_legacy_layers = bool(remove_legacy_layers)

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.data_dir / self.gpkg_name

    @property
    def qa_dir(self) -> Path:
        """Returns the QA folder shared with the other modules."""
        return self.data_dir / "domain_qa"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "outlet_source_id": self.outlet_source_id or "",
            "flowline_layer": self.flowline_layer,
            "catchment_layer": self.catchment_layer,
            "waterbody_layer": self.waterbody_layer,
            "repair_layer": self.repair_layer,
            "extend_segment_geometry": self.extend_segment_geometry,
            "work_crs": self.work_crs,
            "add_repair_length": self.add_repair_length,
            "waterbody_ftypes": list(self.waterbody_ftypes),
            "min_hru_area_m2": self.min_hru_area_m2,
            "remove_legacy_layers": self.remove_legacy_layers,
        }


# =============================================================================
# Router
# =============================================================================


class DendriticRouter:
    """Builds PRMS segments and HRUs from the natural network.

    Args:
        config: Routing settings.
    """

    REQUIRED_FLOWLINE_FIELDS = {"source_id", "to_source_id"}
    REQUIRED_CATCHMENT_FIELDS = {
        "catchment_id",
        "source_id",
        "hru_to_source_id",
        "hru_routing",
    }

    def __init__(self, config: RoutingConfig) -> None:
        """Initializes the router."""
        self.config = config
        self.flowlines = gpd.GeoDataFrame()
        self.catchments = gpd.GeoDataFrame()
        self.waterbodies = gpd.GeoDataFrame()
        self.repairs = gpd.GeoDataFrame()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def build(self) -> dict[str, Any]:
        """Builds and writes the routing domain.

        Returns:
            JSON-compatible QA report.
        """
        self._load()

        outlets = self._select_outlets()
        graph = self._graph()
        segments = self._build_segments(graph, outlets)
        repairs = self._segment_repairs(segments)
        hrus = self._build_hrus(segments)

        segments, hrus, waterbodies = self._add_waterbodies(segments, hrus)

        report = self._report(graph, outlets, segments, hrus)
        self._write(segments, repairs, hrus, waterbodies, report)

        return report

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _read(self, layer: str, required: bool = True) -> gpd.GeoDataFrame:
        """Reads a GeoPackage layer in the working CRS."""
        available = {
            name for name, _ in pyogrio.list_layers(self.config.gpkg_path)
        }
        if layer not in available:
            if required:
                raise ValueError(
                    f"Layer {layer!r} not found in {self.config.gpkg_name}. "
                    "Run Repair_Flowline_Topology.py first."
                )
            return gpd.GeoDataFrame(geometry=[], crs=self.config.work_crs)

        return lower_columns(
            gpd.read_file(self.config.gpkg_path, layer=layer)
        ).to_crs(self.config.work_crs)

    def _load(self) -> None:
        """Reads and validates the natural network and catchments."""
        flowlines = self._read(self.config.flowline_layer)
        catchments = self._read(self.config.catchment_layer)

        for name, frame, required in (
            ("flowline", flowlines, self.REQUIRED_FLOWLINE_FIELDS),
            ("catchment", catchments, self.REQUIRED_CATCHMENT_FIELDS),
        ):
            missing = required - set(frame.columns)
            if missing:
                raise KeyError(
                    f"{name} layer is missing {sorted(missing)}. Re-run "
                    "Repair_Flowline_Topology.py to write the current schema."
                )

        def clean_id(value: Any) -> str | None:
            if value is None or (isinstance(value, float) and np.isnan(value)):
                return None
            text = str(value)
            return text if text and text.lower() not in ("nan", "none") else None

        flowlines["source_id"] = flowlines["source_id"].astype(str)
        flowlines["to_source_id"] = flowlines["to_source_id"].map(clean_id)
        if flowlines["source_id"].duplicated().any():
            raise ValueError("Duplicate flowline source_id values.")

        catchments["source_id"] = catchments["source_id"].astype(str)
        catchments["catchment_id"] = catchments["catchment_id"].astype(str)
        catchments["hru_to_source_id"] = catchments["hru_to_source_id"].map(
            clean_id
        )
        if "hru_next_source_id" in catchments.columns:
            catchments["hru_next_source_id"] = catchments[
                "hru_next_source_id"
            ].map(clean_id)
        else:
            catchments["hru_next_source_id"] = None
        if catchments["catchment_id"].duplicated().any():
            raise ValueError("Duplicate catchment_id values.")

        self.flowlines = flowlines.set_index("source_id", drop=False)
        self.catchments = catchments
        self.waterbodies = self._read(self.config.waterbody_layer,
                                      required=False)

        repairs = self._read(self.config.repair_layer, required=False)
        if not repairs.empty and {"source_id", "method"}.issubset(
            repairs.columns
        ):
            repairs["source_id"] = repairs["source_id"].astype(str)
            repairs = repairs[
                repairs["method"].notna()
                & repairs.geometry.notna()
                & ~repairs.geometry.is_empty
            ]
            self.repairs = repairs.drop_duplicates("source_id").set_index(
                "source_id", drop=False
            )

    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------

    def _select_outlets(self) -> list[str]:
        """Returns the explicit outlet or every flagged outlet.

        The refactor step flags one outlet (``outlet_mode="single"``) or
        every natural network end (``"all"``); each becomes a segment with
        ``to_segment_id`` = 0, as PRMS allows.
        """
        f = self.flowlines
        if self.config.outlet_source_id is not None:
            return [self._select_outlet()]
        if "is_outlet" not in f.columns or f["is_outlet"].sum() < 1:
            raise ValueError(
                "No flowline has is_outlet = 1; rerun the refactor step or "
                "set outlet_source_id explicitly."
            )
        outlets = [str(i) for i in f.index[f["is_outlet"] == 1]]
        area = f.get("natural_upstream_area_km2",
                     pd.Series(0.0, index=f.index))
        return sorted(outlets, key=lambda o: -float(area.get(o, 0.0) or 0.0))

    def _select_outlet(self) -> str:
        """Returns the explicit outlet or the flagged natural-network outlet."""
        f = self.flowlines

        if self.config.outlet_source_id is not None:
            if self.config.outlet_source_id not in f.index:
                raise ValueError(
                    f"outlet_source_id {self.config.outlet_source_id} is not "
                    f"in {self.config.flowline_layer}."
                )
            return self.config.outlet_source_id

        if "is_outlet" not in f.columns or f["is_outlet"].sum() != 1:
            raise ValueError(
                "Expected exactly one flowline with is_outlet = 1; set "
                "outlet_source_id explicitly."
            )

        return str(f.index[f["is_outlet"] == 1][0])

    def _graph(self) -> nx.DiGraph:
        """Builds the downstream graph of the natural network."""
        f = self.flowlines
        graph = nx.DiGraph()
        graph.add_nodes_from(f.index)
        graph.add_edges_from(
            (s, t) for s, t in zip(f.index, f["to_source_id"])
            if t is not None and t in f.index
        )

        if not nx.is_directed_acyclic_graph(graph):
            raise ValueError("Natural network contains a cycle.")

        return graph

    def _build_segments(
        self,
        graph: nx.DiGraph,
        outlets: list[str],
    ) -> gpd.GeoDataFrame:
        """Numbers segments upstream-to-downstream and measures them.

        Every network draining to an outlet is included; numbering is
        upstream-first across all of them, and each outlet segment has
        ``to_segment_id`` = 0.
        """
        members: set[str] = set()
        for outlet in outlets:
            members |= nx.ancestors(graph, outlet) | {outlet}
        subgraph = graph.subgraph(members)

        # Deterministic topological order: upstream before downstream, ties
        # broken by source_id so reruns give identical numbering.
        order = list(nx.lexicographical_topological_sort(subgraph))

        segments = self.flowlines.loc[order].copy().reset_index(drop=True)
        segments["segment_id"] = np.arange(1, len(segments) + 1)

        source_to_segment = dict(
            zip(segments["source_id"], segments["segment_id"])
        )
        segments["to_segment_id"] = (
            segments["to_source_id"].map(source_to_segment).fillna(0)
            .astype(int)
        )
        segments["is_outlet"] = segments["source_id"].isin(
            set(outlets)).astype(int)
        segments.loc[segments["is_outlet"] == 1, "to_segment_id"] = 0

        segments["geom_length_m"] = segments.geometry.length

        repaired = (
            segments.get("network_status", pd.Series("", index=segments.index))
            .eq("repaired")
        )
        repair = pd.to_numeric(
            segments.get("repair_distance_m",
                         pd.Series(np.nan, index=segments.index)),
            errors="coerce",
        ).fillna(0.0)

        segments["repair_length_m"] = np.where(
            repaired & self.config.add_repair_length, repair, 0.0
        )
        segments["seg_length_m"] = (
            segments["geom_length_m"] + segments["repair_length_m"]
        )

        segments["geometry_extended"] = 0
        if self.config.extend_segment_geometry and not self.repairs.empty:
            for index in segments.index[segments["repair_length_m"] > 0]:
                source_id = segments.at[index, "source_id"]
                if source_id not in self.repairs.index:
                    continue
                path = self.repairs.at[source_id, "geometry"]
                segments.at[index, "geometry"] = extend_line(
                    segments.at[index, "geometry"], path
                )
                segments.at[index, "geometry_extended"] = 1

        return segments

    def _segment_repairs(self, segments: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Returns accepted reconnection paths tagged with segment IDs."""
        if self.repairs.empty:
            return gpd.GeoDataFrame(geometry=[], crs=self.config.work_crs)

        lookup = segments.set_index("source_id")
        repairs = self.repairs[
            self.repairs["source_id"].isin(lookup.index)
        ].copy()

        repairs["segment_id"] = repairs["source_id"].map(lookup["segment_id"])
        repairs["to_segment_id"] = repairs["source_id"].map(
            lookup["to_segment_id"]
        )
        repairs["path_length_m"] = repairs.geometry.length

        keep = [c for c in (
            "segment_id", "to_segment_id", "source_id", "receiver_source_id",
            "reconnect_reason", "method", "distance_m", "path_length_m",
            "attempts", "geometry",
        ) if c in repairs.columns]

        return repairs[keep].reset_index(drop=True)

    # ------------------------------------------------------------------
    # HRUs
    # ------------------------------------------------------------------

    def _build_hrus(self, segments: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Builds one HRU per catchment with its receiving segment."""
        hrus = self.catchments.copy()
        source_to_segment = dict(
            zip(segments["source_id"], segments["segment_id"])
        )

        hrus["hru_segment"] = (
            hrus["hru_to_source_id"].map(source_to_segment).fillna(0)
            .astype(int)
        )
        # Segment of the catchment's own flowline, and of that flowline's
        # downstream flowline (0 if not a segment).
        hrus["segment_id"] = (
            hrus["source_id"].map(source_to_segment).fillna(0).astype(int)
        )
        if "to_source_id" in hrus.columns:
            hrus["to_source_id"] = hrus["to_source_id"].map(
                lambda v: None if v is None or (isinstance(v, float)
                                                and np.isnan(v)) else str(v)
            )
            hrus["to_segment_id"] = (
                hrus["to_source_id"].map(source_to_segment).fillna(0)
                .astype(int)
            )

        routed = hrus["hru_segment"] > 0
        pending = hrus["hru_routing"].astype(str).str.startswith("pending")

        to_catchment, hops = self._to_catchments(hrus, source_to_segment)
        hrus["to_catchment_id"] = to_catchment
        hrus["to_catchment_hops"] = hops

        hrus["routing_status"] = np.where(
            routed,
            "routed",
            np.where(pending, hrus["hru_routing"], "receiver_not_in_network"),
        )

        status = self.flowlines.get("network_status")
        hrus["receiver_status"] = (
            hrus["hru_to_source_id"].map(status) if status is not None else None
        )

        hrus["hru_area_m2"] = hrus.geometry.area
        hrus["hru_area_acres"] = hrus["hru_area_m2"] / SQ_M_PER_ACRE
        hrus["small_hru"] = (
            hrus["hru_area_m2"] < self.config.min_hru_area_m2
        ).astype(int)

        # Stable numbering: routed HRUs by segment, then everything still
        # unassigned, each group ordered by catchment_id.
        hrus = hrus.sort_values(
            by=["hru_segment", "catchment_id"],
            key=lambda col: col.replace(0, np.iinfo(np.int64).max)
            if col.name == "hru_segment"
            else col,
        ).reset_index(drop=True)
        hrus["hru_id"] = np.arange(1, len(hrus) + 1)

        return hrus

    def _to_catchments(
        self,
        hrus: gpd.GeoDataFrame,
        source_to_segment: dict[str, int],
    ) -> tuple[list[str | None], list[int]]:
        """Resolves each catchment's downstream catchment.

        Walks the final flowline network from the catchment's starting
        flowline (its own flowline's downstream link, or its receiver for
        preserved and traced catchments) until a flowline that owns a catchment is
        reached. Returns the catchment IDs and the number of catchment-less
        flowlines skipped (-1 when there is none).
        """
        f = self.flowlines
        to_map = dict(zip(f.index, f["to_source_id"]))
        catchment_of = dict(zip(hrus["source_id"], hrus["catchment_id"]))

        def resolve(start: str | None, own: str) -> tuple[str | None, int]:
            node, hops, seen = start, 0, {own}
            while node is not None and node not in seen:
                seen.add(node)
                if node in catchment_of and catchment_of[node] != own:
                    return catchment_of[node], hops
                node = to_map.get(node)
                hops += 1
            return None, -1

        results: list[str | None] = []
        hop_counts: list[int] = []

        for catchment_id, routing, own_source, receiver, next_source in zip(
            hrus["catchment_id"], hrus["hru_routing"], hrus["source_id"],
            hrus["hru_to_source_id"], hrus["hru_next_source_id"],
        ):
            if routing == "own_flowline":
                start = to_map.get(own_source)
            elif receiver and not str(routing).startswith("pending"):
                # preserved_* and traced_*: step to the next catchment on
                # the original path (sequential), else the receiver.
                start = next_source or receiver
            else:
                results.append(None)
                hop_counts.append(-1)
                continue

            found, hops = resolve(start, catchment_id)
            results.append(found)
            hop_counts.append(hops)

        return results, hop_counts

    # ------------------------------------------------------------------
    # Waterbodies
    # ------------------------------------------------------------------

    def _add_waterbodies(
        self,
        segments: gpd.GeoDataFrame,
        hrus: gpd.GeoDataFrame,
    ) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame, gpd.GeoDataFrame]:
        """Adds segment waterbody flags and HRU open-water fractions."""
        water = self.waterbodies

        if not water.empty and "ftype" in water.columns:
            water = water[water["ftype"].isin(self.config.waterbody_ftypes)]

        water = water[water.geometry.notna() & ~water.geometry.is_empty].copy()

        segments["waterbody_id"] = None
        segments["in_waterbody"] = 0
        hrus["waterbody_frac"] = 0.0

        if water.empty:
            return segments, hrus, water

        if "waterbody_id" not in water.columns:
            water["waterbody_id"] = water.index.astype(str)
        water["geometry"] = water.geometry.make_valid()

        midpoints = gpd.GeoDataFrame(
            segments[["segment_id"]],
            geometry=segments.geometry.interpolate(0.5, normalized=True),
            crs=segments.crs,
        )
        hits = gpd.sjoin(
            midpoints, water[["waterbody_id", "geometry"]],
            how="left", predicate="within",
        ).drop_duplicates("segment_id").set_index("segment_id")

        segments["waterbody_id"] = segments["segment_id"].map(
            hits["waterbody_id"]
        )
        segments["in_waterbody"] = segments["waterbody_id"].notna().astype(int)

        # Dissolve first so overlapping waterbodies are not double counted.
        dissolved = gpd.GeoDataFrame(
            geometry=[water.geometry.union_all()], crs=water.crs
        )
        pieces = gpd.overlay(
            hrus[["hru_id", "geometry"]], dissolved, how="intersection",
            keep_geom_type=True,
        )
        water_area = pieces.geometry.area.groupby(pieces["hru_id"]).sum()
        hrus["waterbody_frac"] = (
            hrus["hru_id"].map(water_area).fillna(0.0) / hrus["hru_area_m2"]
        ).clip(0.0, 1.0)

        return segments, hrus, water

    # ------------------------------------------------------------------
    # QA and outputs
    # ------------------------------------------------------------------

    def _report(
        self,
        graph: nx.DiGraph,
        outlets: list[str],
        segments: gpd.GeoDataFrame,
        hrus: gpd.GeoDataFrame,
    ) -> dict[str, Any]:
        """Builds the routing QA report."""
        outlet = outlets[0]
        non_outlet = segments["is_outlet"] == 0
        order_ok = bool(
            (segments.loc[non_outlet, "to_segment_id"]
             > segments.loc[non_outlet, "segment_id"]).all()
        )

        area = hrus.groupby("routing_status")["hru_area_m2"].sum() / 1e6
        count = hrus["routing_status"].value_counts()

        own_catchment = set(self.catchments["source_id"])

        # Catchment graph for catchment-based routing.
        catchment_graph = nx.DiGraph()
        catchment_graph.add_nodes_from(hrus["catchment_id"])
        catchment_graph.add_edges_from(
            (c, t) for c, t in zip(hrus["catchment_id"],
                                   hrus["to_catchment_id"]) if t
        )
        outlet_catchments = hrus.loc[
            hrus["source_id"].isin(set(outlets)), "catchment_id"
        ]
        routed_catchments = hrus.loc[
            hrus["routing_status"] == "routed", "catchment_id"
        ]
        # A routed catchment must reach some catchment with no downstream
        # catchment (an outlet catchment, or a catchmentless outlet's
        # receiver).
        terminal = {c for c, t in zip(hrus["catchment_id"],
                                      hrus["to_catchment_id"]) if not t}
        reach: set[str] = set()
        for node in set(outlet_catchments) | terminal:
            if node in catchment_graph:
                reach |= nx.ancestors(catchment_graph, node) | {node}
        routed_not_reaching = int((~routed_catchments.isin(reach)).sum())

        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "outlet_source_id": outlet,
            "n_outlets": int(len(outlets)),
            "n_segments": int(len(segments)),
            "n_hrus": int(len(hrus)),
            "is_dag": bool(nx.is_directed_acyclic_graph(graph)),
            "single_outlet": bool(
                (segments["to_segment_id"] == 0).sum() == 1
            ),
            "outlet_segments": int((segments["to_segment_id"] == 0).sum()),
            "outlets_match_segments": bool(
                (segments["to_segment_id"] == 0).sum() == len(outlets)
            ),
            "segment_order_upstream_first": order_ok,
            "catchment_graph_is_dag": bool(
                nx.is_directed_acyclic_graph(catchment_graph)
            ),
            "routed_catchments_not_reaching_outlet_catchment": (
                routed_not_reaching
            ),
            "to_catchment_via_catchmentless_flowline": int(
                (hrus["to_catchment_hops"] > 0).sum()
            ),
            "segments_without_own_hru": int(
                (~segments["source_id"].isin(own_catchment)).sum()
            ),
            "segments_receiving_no_hru": int(
                (~segments["segment_id"].isin(hrus["hru_segment"])).sum()
            ),
            "repaired_segments_lengthened": int(
                (segments["repair_length_m"] > 0).sum()
            ),
            "segments_with_extended_geometry": int(
                segments["geometry_extended"].sum()
            ),
            "repair_length_added_km": round(
                float(segments["repair_length_m"].sum()) / 1000.0, 3
            ),
            "total_seg_length_km": round(
                float(segments["seg_length_m"].sum()) / 1000.0, 3
            ),
            "hru_status_counts": {str(k): int(v) for k, v in count.items()},
            "hru_status_area_km2": {
                str(k): round(float(v), 3) for k, v in area.items()
            },
            "routed_area_km2": round(float(area.get("routed", 0.0)), 3),
            "total_hru_area_km2": round(float(area.sum()), 3),
            "routed_area_pct": round(
                100.0 * float(area.get("routed", 0.0)) / float(area.sum()), 2
            ),
            "segments_in_waterbody": int(segments["in_waterbody"].sum()),
            "hrus_over_25pct_open_water": int(
                (hrus["waterbody_frac"] > 0.25).sum()
            ),
            "small_hrus": int(hrus["small_hru"].sum()),
        }

        if "natural_upstream_area_km2" in segments.columns:
            report["outlet_natural_upstream_area_km2"] = round(
                float(
                    segments.loc[segments["is_outlet"] == 1,
                                 "natural_upstream_area_km2"].max()
                ),
                3,
            )

        return report

    def _write(
        self,
        segments: gpd.GeoDataFrame,
        repairs: gpd.GeoDataFrame,
        hrus: gpd.GeoDataFrame,
        waterbodies: gpd.GeoDataFrame,
        report: dict[str, Any],
    ) -> None:
        """Writes layers, PRMS tables, QA report, and TOML snapshot."""
        cfg = self.config
        cfg.qa_dir.mkdir(parents=True, exist_ok=True)

        segment_fields = [
            "segment_id", "to_segment_id", "source_id", "to_source_id",
            "is_outlet", "seg_length_m", "geom_length_m", "repair_length_m",
            "network_status", "repair_method", "source_name", "ftype",
            "class_reason", "stream_order", "slope", "min_elev_m",
            "max_elev_m", "natural_upstream_area_km2", "drainage_area_km2",
            "waterbody_id", "in_waterbody", "geometry_extended", "geometry",
        ]
        # PRMS-only HRU table; join to model_catchments on catchment_id.
        hru_fields = [
            "hru_id", "hru_segment", "catchment_id", "routing_status",
            "hru_area_m2", "hru_area_acres", "waterbody_frac", "small_hru",
            "geometry",
        ]

        segment_out = segments[[c for c in segment_fields
                                if c in segments.columns]]
        hru_out = hrus[[c for c in hru_fields if c in hrus.columns]]

        # Full catchment table: everything natural_catchments carried, plus
        # routing fields, with the IDs and status up front.
        lead = [c for c in (
            "hru_id", "catchment_id", "source_id", "to_source_id",
            "hru_to_source_id", "to_catchment_id", "to_catchment_hops",
            "segment_id", "to_segment_id", "hru_segment",
            "routing_status", "hru_routing", "network_role",
            "flowline_status", "receiver_status",
        ) if c in hrus.columns]
        catchment_out = hrus[lead + [c for c in hrus.columns
                                     if c not in lead]]

        layers = {
            "model_segments": segment_out,
            "model_repairs": repairs,
            "model_catchments": catchment_out,
            "model_hrus": hru_out,
            "model_waterbodies": waterbodies,
        }
        for name, gdf in tqdm(layers.items(), desc="Writing", unit="layer"):
            write_layer(gpd.GeoDataFrame(gdf, crs=cfg.work_crs),
                        cfg.gpkg_path, name)

        if cfg.remove_legacy_layers:
            self._remove_legacy_layers()

        segment_out.drop(columns="geometry").to_csv(
            cfg.data_dir / "segments.csv", index=False
        )
        catchment_out.drop(columns="geometry").to_csv(
            cfg.data_dir / "catchments.csv", index=False
        )
        hru_out.drop(columns="geometry").to_csv(
            cfg.data_dir / "hru_to_segment.csv", index=False
        )

        (cfg.qa_dir / "routing_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )

        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "routing_config.toml")

    def _remove_legacy_layers(self) -> None:
        """Deletes layers from the previous Routing.py so they cannot be
        mistaken for current output."""
        available = {
            name for name, _ in pyogrio.list_layers(self.config.gpkg_path)
        }
        stale = [layer for layer in LEGACY_LAYERS if layer in available]
        if not stale:
            return

        try:
            from fiona import remove
        except ImportError:
            tqdm.write(
                f"Legacy layers remain (fiona not installed): {stale}"
            )
            return

        for layer in stale:
            remove(self.config.gpkg_path, layer=layer, driver="GPKG")
        tqdm.write(f"Removed legacy layers: {stale}")


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Builds the routing domain for the Gallatin."""
    config = RoutingConfig(
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        add_repair_length=True,
    )

    report = DendriticRouter(config).build()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()