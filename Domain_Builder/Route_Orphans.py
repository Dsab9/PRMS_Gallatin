r"""Route orphan catchments into the routed network by terrain.

Routing.py leaves some catchments without a receiver: canal and ditch
catchments, divergence or canal-fed catchments whose path ran into a ditch,
dead-ends, and NHDPlus sink catchments. This module assigns each of them a
receiving routed catchment, keeping NHD catchments whole (no splitting).

Method (``majority``):

    1. Rasterize routed catchments onto the D8 grid as receivers.
    2. Trace every cell of every orphan catchment downhill until it first
       enters a different catchment: routed, retained sink, or another
       orphan. Orphans chain to their immediate downstream neighbor
       (A -> B -> C -> routed) instead of skipping to the first routed
       catchment. Traces are memoized; each cell is walked once.
    3. The receiver for an orphan is the catchment that most of its cells
       drain into next. Orphans are assigned most confident first; one whose
       top choice would close a loop with another orphan takes its next-best
       receiver (``majority_loop_avoided``). ``orphan_purity`` is that share; the runner-up and
       the unreached share are recorded so lumping can be measured.
    4. An orphan whose cells reach nothing falls back to the routed
       neighbor it shares the longest boundary with (``adjacent``).

Sinks (elevation buffer):

    NHD overestimates sinks. For each sink orphan (``pending_sink`` and
    ``receiver_not_in_network`` by default), the depression depth is the
    lowest elevation on the catchment boundary (its spill point) minus the
    lowest elevation inside, measured on the UNCONDITIONED DEM. A sink no
    deeper than ``sink_elevation_buffer_m`` is not a real sink and is routed
    like any other orphan. A deeper one is kept (``sink_retained``): no
    segment, no downstream catchment. Orphans that drain into a retained sink
    are routed to it (``routed_to_sink``).

Receivers are always routed catchments or retained sinks, and orphans have no
other outgoing links, so assignments cannot create cycles; the catchment
graph is re-checked anyway.

Inputs (from Routing.py):

    model_catchments, model_segments
    D8 flow direction (the same raster as Repair_Flowline_Topology.py)
    Unconditioned DEM (for the sink test)

Outputs (new layers; Routing.py output is left unchanged):

    domain_catchments   model_catchments with orphan fields and final routing
    domain_hrus         trimmed PRMS table, joinable on catchment_id
    domain_qa/orphans/orphan_qa.json, orphan_assignments.csv,
    orphan_config.toml, and optionally orphan_drains_to.tif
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
import rasterio
import shapely
from rasterio import features
from rasterio.mask import mask as raster_mask
from rasterio.windows import Window, from_bounds
from tqdm import tqdm


# =============================================================================
# Constants
# =============================================================================

ESRI_D8_OFFSETS = {
    1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
    16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1),
}
INTERNAL_D8_OFFSETS = {
    1: (0, 1), 2: (1, 1), 3: (1, 0), 4: (1, -1),
    5: (0, -1), 6: (-1, -1), 7: (-1, 0), 8: (-1, 1),
}

SQ_M_PER_ACRE = 4046.8564224

DEFAULT_ORPHAN_STATUSES = (
    "pending_ditch",
    "pending_via_ditch",
    "pending_no_downstream",
    "pending_sink",
    "pending_missing_flowline",
    "receiver_not_in_network",
)
DEFAULT_SINK_STATUSES = ("pending_sink", "receiver_not_in_network")

# Raster codes used while tracing.
UNVISITED = -1
IN_PROGRESS = -2
UNREACHED = 0


# =============================================================================
# Configuration
# =============================================================================


def drop_slivers(
    geometry: Any,
    min_area_m2: float = 1.0,
    min_width_m: float = 0.5,
) -> Any:
    """Removes hairline polygon fragments.

    Clipping raster-derived pieces leaves hairline fragments (near zero
    width) along shared edges; they add no area but draw as stray lines.
    A fragment is dropped if smaller than ``min_area_m2`` or thinner than
    ``min_width_m`` on average (2 x area / perimeter). The largest fragment
    is always kept.
    """
    import shapely
    parts = [g for g in getattr(geometry, "geoms", [geometry])
             if g.geom_type in ("Polygon", "MultiPolygon")]
    if not parts:
        return geometry
    keep = [g for g in parts if g.area >= min_area_m2
            and 2.0 * g.area / max(g.length, 1e-9) >= min_width_m]
    if not keep:
        keep = [max(parts, key=lambda g: g.area)]
    return shapely.union_all(keep) if len(keep) > 1 else keep[0]


def merge_pieces(
    parts: Any,
    to_catchment: dict[str, str],
    max_hops: int = 3,
    min_area_km2: float = 0.10,
) -> tuple[Any, dict[str, str]]:
    """Consolidates terrain-cracked ditch pieces.

    Two passes over touching pieces of the same ditch catchment:

    1. Routing equivalence: merge when the receivers are the same, or one
       drains into the other within ``max_hops`` catchments (0 = same
       receiver only). The merged piece keeps the downstream receiver, so
       it only differs from the fine pieces for a query placed between
       the two receivers.
    2. Size: pieces under ``min_area_km2`` join the touching piece they
       share the most boundary with, keeping its receiver.

    Merged pieces keep the ID of their largest member and list the IDs
    they absorbed in ``merged_from``.

    Returns:
        The consolidated pieces and a map from every original piece ID to
        its surviving ID.
    """
    import shapely
    from collections import defaultdict

    ids = parts["part_id"].astype(str).tolist()
    area = dict(zip(ids, parts.geometry.area / 1e6))
    receiver = dict(zip(ids, parts["cracked_to_catchment_id"]))

    # Touching pieces of the same parent, with shared-edge strength.
    shared: dict[str, dict[str, float]] = defaultdict(dict)
    for _, group in parts.groupby("parent_catchment_id"):
        if len(group) < 2:
            continue
        geoms = group.geometry.values
        gids = group["part_id"].astype(str).to_numpy()
        tree = shapely.STRtree(geoms)
        left, right = tree.query(geoms, predicate="dwithin", distance=0.5)
        for a, b in zip(left, right):
            if a < b:
                edge = shapely.intersection(
                    shapely.buffer(geoms[a], 0.5),
                    shapely.buffer(geoms[b], 0.5)).area
                shared[gids[a]][gids[b]] = edge
                shared[gids[b]][gids[a]] = edge

    root = {i: i for i in ids}
    rec = dict(receiver)
    size = dict(area)

    def find(x: str) -> str:
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    def drains_into(x: Any, y: Any) -> bool:
        node = x
        for _ in range(max_hops):
            node = to_catchment.get(node)
            if node is None:
                return False
            if node == y:
                return True
        return False

    def join(keep: str, drop: str) -> None:
        root[drop] = keep
        size[keep] += size[drop]

    # Pass 1: routing equivalence.
    for a in ids:
        for b in shared.get(a, {}):
            ra, rb = find(a), find(b)
            if ra == rb:
                continue
            x, y = rec[ra], rec[rb]
            if not (isinstance(x, str) and isinstance(y, str)):
                continue
            if x == y or drains_into(x, y):
                join(rb, ra)        # keep the downstream receiver (y)
            elif drains_into(y, x):
                join(ra, rb)

    # Pass 2: size.
    if min_area_km2 > 0:
        for a in sorted(ids, key=lambda i: area[i]):
            ra = find(a)
            if size[ra] >= min_area_km2:
                continue
            best, best_edge = None, 0.0
            for b, edge in shared.get(a, {}).items():
                rb = find(b)
                if rb != ra and edge > best_edge:
                    best, best_edge = rb, edge
            if best is not None:
                join(best, ra)

    groups: dict[str, list[str]] = defaultdict(list)
    for i in ids:
        groups[find(i)].append(i)

    by_id = parts.set_index(parts["part_id"].astype(str))
    rows, mapping = [], {}
    for r, members in groups.items():
        keep = max(members, key=lambda i: area[i])
        row = by_id.loc[keep].to_dict()
        row["part_id"] = keep
        row["geometry"] = drop_slivers(
            by_id.loc[members[0], "geometry"] if len(members) == 1 else
            shapely.union_all(by_id.loc[members, "geometry"].values))
        row["cracked_to_catchment_id"] = rec[r]
        row["merged_from"] = ",".join(sorted(m for m in members
                                             if m != keep))
        rows.append(row)
        for m in members:
            mapping[m] = keep

    import geopandas as gpd
    out = gpd.GeoDataFrame(rows, geometry="geometry", crs=parts.crs)
    out["part_area_km2"] = out.geometry.area / 1e6
    out["n_parts"] = out.groupby("parent_catchment_id")[
        "part_id"].transform("size")
    return out.reset_index(drop=True), mapping


def despeckle_pieces(pieces: Any, min_island_m2: float = 5000.0) -> Any:
    """Moves small detached fragments of a piece into a touching sibling.

    Terrain cracking on flat ground leaves single cells (D8 speckle) that
    trace to a different receiver than their neighbors, so a piece can own
    scattered islands embedded in its siblings. Each fragment of a piece
    that is not its largest and is under ``min_island_m2`` joins the sibling
    piece (same parent ditch) it shares the most boundary with, taking that
    piece's receiver. Fragments touching no sibling stay where they are.
    """
    import shapely

    pieces = pieces.copy()
    geoms = dict(zip(pieces["part_id"], pieces.geometry))
    family: dict[str, list[str]] = {}
    for pid, parent in zip(pieces["part_id"], pieces["parent_catchment_id"]):
        family.setdefault(parent, []).append(pid)

    for parent, members in family.items():
        if len(members) < 2:
            continue
        moves: dict[str, list[Any]] = {m: [] for m in members}
        for pid in members:
            fragments = list(getattr(geoms[pid], "geoms", [geoms[pid]]))
            if len(fragments) < 2:
                continue
            biggest = max(fragments, key=lambda g: g.area)
            keep = []
            for fragment in fragments:
                if fragment is biggest or fragment.area >= min_island_m2:
                    keep.append(fragment)
                    continue
                edge = fragment.buffer(0.5)
                best, best_shared = None, 0.0
                for other in members:
                    if other == pid:
                        continue
                    shared = edge.intersection(geoms[other]).area
                    if shared > best_shared:
                        best, best_shared = other, shared
                if best is None:
                    keep.append(fragment)
                else:
                    moves[best].append(fragment)
            geoms[pid] = shapely.union_all(keep)
        for target, fragments in moves.items():
            if fragments:
                geoms[target] = shapely.union_all([geoms[target], *fragments])

    pieces["geometry"] = [geoms[p] for p in pieces["part_id"]]
    pieces["part_area_km2"] = pieces.geometry.area / 1e6
    return pieces


class OrphanConfig:
    """Stores orphan-routing settings.

    Args:
        data_dir: Folder containing the GeoPackage.
        gpkg_name: GeoPackage file name; inputs are read from and outputs
            written to it.
        flow_direction: D8 raster as ``(folder, file_name)``.
        flow_direction_encoding: ``esri`` (1-128) or ``internal`` (0-8).
        dem: Unconditioned DEM as ``(folder, file_name)``; required when
            ``sink_elevation_buffer_m`` is set.
        sink_elevation_buffer_m: Sinks no deeper than this are routed; deeper
            ones are retained. None routes every sink.
        catchment_layer: Routing.py catchment layer.
        orphan_statuses: ``routing_status`` values treated as orphans.
        sink_statuses: Orphan statuses that get the sink test.
        max_trace_m: Window padding around the orphans, and so the furthest
            an orphan cell can drain to find a receiver.
        work_crs: Projected CRS for areas and adjacency.
        write_label_raster: Also write the drains-to labels for orphan cells
            as a GeoTIFF for review.
        tile_size_m: Orphans are traced in square tiles of this size (by
            centroid), each reading only its own padded window, so memory
            stays bounded on large domains (0 = one window). Results do not
            depend on it.
        pass_through_ditches: Orphan cell traces pass through ditch and
            via-ditch catchments to the first natural receiver, instead of
            routing orphans into canals (where they would count as ditch
            drainage). Matches how terrain cracking routes ditch pieces.
        consolidate_ditch_pieces: Merge the refactor step's terrain-cracked
            ditch pieces into drainage units using the final catchment
            routing (see ``merge_pieces``), writing them back as
            ``ditch_piece_layer`` (fine pieces kept as ``<layer>_fine``)
            and rewriting trace-contributor piece IDs.
        merge_equivalent_pieces: Merge touching pieces of the same ditch
            when one receiver drains into the other within this many
            catchments (0 = same receiver only).
        min_piece_area_ha: Then merge pieces smaller than this into the
            touching piece they share the most boundary with (0 = off).
        min_island_m2: After merging, detached fragments of a piece under
            this area (default 2 ha) join the sibling piece they touch most,
            removing D8 speckle and stray blobs on flat ground (0 = off).
        ditch_piece_layer: Ditch piece layer written by the refactor step.
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        flow_direction: tuple[str | Path, str],
        flow_direction_encoding: str = "esri",
        dem: tuple[str | Path, str] | None = None,
        sink_elevation_buffer_m: float | None = 1.0,
        catchment_layer: str = "model_catchments",
        orphan_statuses: tuple[str, ...] = DEFAULT_ORPHAN_STATUSES,
        sink_statuses: tuple[str, ...] = DEFAULT_SINK_STATUSES,
        max_trace_m: float = 20000.0,
        work_crs: str = "EPSG:5070",
        write_label_raster: bool = False,
        tile_size_m: float = 100000.0,
        pass_through_ditches: bool = True,
        consolidate_ditch_pieces: bool = True,
        merge_equivalent_pieces: int = 3,
        min_piece_area_ha: float = 10.0,
        min_island_m2: float = 20000.0,
        ditch_piece_layer: str = "cracked_ditches",
    ) -> None:
        """Initializes and validates orphan-routing settings."""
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
        if self.flow_direction_encoding not in ("esri", "internal"):
            raise ValueError("flow_direction_encoding: 'esri' or 'internal'.")

        self.dem: tuple[Path, str] | None = None
        if dem is not None:
            folder, file_name = dem
            self.dem = (Path(folder), str(file_name))
            if not self.dem_path.exists():
                raise FileNotFoundError(f"DEM not found: {self.dem_path}")

        self.sink_elevation_buffer_m = (
            float(sink_elevation_buffer_m)
            if sink_elevation_buffer_m is not None
            else None
        )
        if self.sink_elevation_buffer_m is not None:
            if self.sink_elevation_buffer_m < 0:
                raise ValueError("sink_elevation_buffer_m must be >= 0.")
            if self.dem is None:
                raise ValueError(
                    "sink_elevation_buffer_m needs an unconditioned dem; set "
                    "dem=(folder, file_name) or sink_elevation_buffer_m=None."
                )

        self.catchment_layer = str(catchment_layer)
        self.orphan_statuses = tuple(orphan_statuses)
        self.sink_statuses = tuple(sink_statuses)
        self.max_trace_m = float(max_trace_m)
        self.work_crs = str(work_crs)
        self.write_label_raster = bool(write_label_raster)
        self.tile_size_m = float(tile_size_m)
        self.pass_through_ditches = bool(pass_through_ditches)
        self.consolidate_ditch_pieces = bool(consolidate_ditch_pieces)
        self.merge_equivalent_pieces = int(merge_equivalent_pieces)
        self.min_piece_area_ha = float(min_piece_area_ha)
        self.min_island_m2 = float(min_island_m2)
        self.ditch_piece_layer = str(ditch_piece_layer)

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.data_dir / self.gpkg_name

    @property
    def flow_direction_path(self) -> Path:
        """Returns the flow-direction raster path."""
        return self.flow_direction[0] / self.flow_direction[1]

    @property
    def dem_path(self) -> Path | None:
        """Returns the DEM path, if configured."""
        return self.dem[0] / self.dem[1] if self.dem else None

    @property
    def qa_dir(self) -> Path:
        """Returns the orphan QA folder."""
        return self.data_dir / "domain_qa" / "orphans"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "method": "majority",
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "flow_direction": [str(self.flow_direction[0]),
                               self.flow_direction[1]],
            "flow_direction_encoding": self.flow_direction_encoding,
            "dem": [str(self.dem[0]), self.dem[1]] if self.dem else [],
            "sink_elevation_buffer_m": (
                self.sink_elevation_buffer_m
                if self.sink_elevation_buffer_m is not None
                else -1.0
            ),
            "catchment_layer": self.catchment_layer,
            "orphan_statuses": list(self.orphan_statuses),
            "sink_statuses": list(self.sink_statuses),
            "max_trace_m": self.max_trace_m,
            "work_crs": self.work_crs,
            "write_label_raster": self.write_label_raster,
            "tile_size_m": self.tile_size_m,
            "pass_through_ditches": self.pass_through_ditches,
            "consolidate_ditch_pieces": self.consolidate_ditch_pieces,
            "merge_equivalent_pieces": self.merge_equivalent_pieces,
            "min_piece_area_ha": self.min_piece_area_ha,
            "min_island_m2": self.min_island_m2,
            "ditch_piece_layer": self.ditch_piece_layer,
        }


# =============================================================================
# Orphan router
# =============================================================================


class OrphanRouter:
    """Assigns receivers to orphan catchments by D8 majority.

    Args:
        config: Orphan-routing settings.
    """

    def __init__(self, config: OrphanConfig) -> None:
        """Initializes the router."""
        self.config = config
        self.catchments = gpd.GeoDataFrame()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Routes orphans and writes the final domain layers.

        Returns:
            JSON-compatible QA report.
        """
        self._load()
        orphans = self.catchments.index[self.catchments["is_orphan"]]

        self._sink_test(orphans)
        labels = self._trace_labels()
        self._assign(labels)
        self._fallback_adjacent()
        self._finalize_fields()
        self._pieces = self._consolidate_pieces()

        report = self._report()
        if self._pieces is not None:
            report.update(self._pieces["report"])
        self._write(report, labels)
        return report

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> None:
        """Reads Routing.py catchments and marks orphans."""
        layers = {name for name, _ in pyogrio.list_layers(self.config.gpkg_path)}
        if self.config.catchment_layer not in layers:
            raise ValueError(
                f"{self.config.catchment_layer} not found; run Routing.py first."
            )

        c = lower_columns(
            gpd.read_file(self.config.gpkg_path,
                          layer=self.config.catchment_layer)
        ).to_crs(self.config.work_crs)

        required = {"catchment_id", "routing_status", "hru_segment",
                    "hru_to_source_id", "to_catchment_id", "hru_id"}
        missing = required - set(c.columns)
        if missing:
            raise KeyError(
                f"{self.config.catchment_layer} is missing {sorted(missing)}; "
                "re-run Routing.py."
            )

        c["catchment_id"] = c["catchment_id"].astype(str)
        c = c.set_index("catchment_id", drop=False)

        c["pending_status"] = c["routing_status"]
        c["is_orphan"] = c["routing_status"].isin(self.config.orphan_statuses)
        c["is_sink_candidate"] = c["is_orphan"] & c["routing_status"].isin(
            self.config.sink_statuses
        )

        c["orphan_method"] = None
        c["orphan_receiver_id"] = None
        c["orphan_purity"] = np.nan
        c["orphan_runner_up_id"] = None
        c["orphan_runner_up_share"] = np.nan
        c["orphan_unreached_share"] = np.nan
        c["orphan_cells"] = 0
        c["sink_depth_m"] = np.nan
        c["sink_retained"] = 0

        self.catchments = c
        tqdm.write(
            f"Orphans: {int(c['is_orphan'].sum())} catchments, "
            f"{c.loc[c['is_orphan']].geometry.area.sum() / 1e6:,.1f} km2"
        )

    # ------------------------------------------------------------------
    # Sink test
    # ------------------------------------------------------------------

    def _sink_test(self, orphans: pd.Index) -> None:
        """Measures depression depth for sink candidates on the raw DEM.

        Depth = lowest boundary-cell elevation (spill point) minus lowest
        interior elevation. Retains sinks deeper than the buffer.
        """
        c = self.catchments
        if self.config.sink_elevation_buffer_m is None:
            return

        candidates = c.index[c["is_sink_candidate"]]
        if candidates.empty:
            return

        with rasterio.open(self.config.dem_path) as dem:
            geoms = c.loc[candidates].geometry.to_crs(dem.crs)
            nodata = dem.nodata

            for catchment_id, geometry in tqdm(
                zip(candidates, geoms), total=len(candidates),
                desc="Sink depth", unit="sink",
            ):
                try:
                    data, _ = raster_mask(
                        dem, [geometry], crop=True, filled=False,
                        all_touched=False,
                    )
                except ValueError:
                    continue

                values = data[0]
                inside = ~np.ma.getmaskarray(values)
                if nodata is not None:
                    inside &= values.data != nodata
                if inside.sum() < 2:
                    c.at[catchment_id, "sink_depth_m"] = 0.0
                    continue

                # Boundary cells: inside cells with an outside 4-neighbor.
                padded = np.pad(inside, 1, constant_values=False)
                interior = (
                    padded[1:-1, 1:-1]
                    & padded[:-2, 1:-1] & padded[2:, 1:-1]
                    & padded[1:-1, :-2] & padded[1:-1, 2:]
                )
                boundary = inside & ~interior
                if not boundary.any():
                    boundary = inside

                elevation = values.data.astype("float64")
                rim = float(elevation[boundary].min())
                bottom = float(elevation[inside].min())
                c.at[catchment_id, "sink_depth_m"] = max(0.0, rim - bottom)

        deep = c["sink_depth_m"] > self.config.sink_elevation_buffer_m
        retained = c["is_sink_candidate"] & deep
        c.loc[retained, ["sink_retained", "orphan_method"]] = [1, "sink_retained"]

        # A retained sink is a terminal receiver, not an orphan to route.
        c.loc[retained, "is_orphan"] = False

    # ------------------------------------------------------------------
    # Drains-to labels
    # ------------------------------------------------------------------

    def _trace_labels(self) -> dict[str, Any]:
        """Labels each orphan cell with the next catchment it drains into.

        A cell's path is followed downhill until it first enters a catchment
        other than its own: a routed catchment, a retained sink, or another
        orphan. Orphans therefore chain to their immediate downstream
        neighbor rather than skipping to the first routed catchment.
        Cells outside every catchment (gaps) are passed through.

        Memoization: the next catchment is the same for every cell along a
        path inside one catchment, so each in-catchment cell is resolved
        once.

        Tiling (``tile_size_m``): orphans are grouped into square tiles by
        centroid, and each tile reads only its own window (members' bounds
        plus ``max_trace_m``, the same padding a single window uses), so
        memory stays bounded for any domain size and results do not change.

        Returns:
            Dict with ``counts`` (orphan index, receiver index, cell count;
            receiver 0 = reached nothing), the catchment ID lookup, and, when
            the domain fits in one tile, the full rasters for the optional
            label raster.
        """
        c = self.config
        cat = self.catchments
        orphans = cat[cat["is_orphan"]]

        offsets = (ESRI_D8_OFFSETS if c.flow_direction_encoding == "esri"
                   else INTERNAL_D8_OFFSETS)

        # One catchment ordering for every tile. Orphans are burned last so
        # their cells are never hidden by a neighbor at shared edges.
        others = cat[~cat["is_orphan"]]
        ordered = pd.concat([others, orphans])
        catchment_ids = ordered.index.to_numpy()
        is_orphan_index = np.concatenate(
            [[False], ordered["is_orphan"].to_numpy()]
        )

        # Which catchments can receive an orphan. With
        # ``pass_through_ditches``, ditch and via-ditch catchments are passed
        # through (as terrain cracking does), so orphan cells continue
        # across canal strips to the first natural receiver instead of being
        # routed into a canal.
        receivable = np.ones(len(ordered) + 1, dtype=bool)
        if c.pass_through_ditches:
            role = ordered.get("network_role",
                               pd.Series("", index=ordered.index))
            routing = ordered.get("hru_routing",
                                  pd.Series("", index=ordered.index))
            ditch = (role.eq("removed_artificial")
                     | routing.isin(("preserved_ditch", "preserved_via_ditch",
                                     "pending_ditch", "pending_via_ditch")))
            receivable[1:] = ~ditch.to_numpy()

        with rasterio.open(c.flow_direction_path) as src:
            if src.transform.e >= 0 or src.transform.b != 0:
                raise ValueError("Flow-direction raster must be north-up.")
            crs = src.crs
            geoms = ordered.geometry.to_crs(crs)
            orphan_geoms = geoms.iloc[len(others):]

            # Tiles by orphan centroid.
            if c.tile_size_m > 0:
                cx = orphan_geoms.centroid.x // c.tile_size_m
                cy = orphan_geoms.centroid.y // c.tile_size_m
                keys = list(zip(cx.astype(int), cy.astype(int)))
            else:
                keys = [(0, 0)] * len(orphan_geoms)
            groups: dict[tuple[int, int], list[int]] = {}
            for position, key in enumerate(keys):
                groups.setdefault(key, []).append(len(others) + position)
            single = len(groups) == 1
            if not single:
                tqdm.write(f"Orphan tracing in {len(groups)} tiles of "
                           f"{c.tile_size_m / 1000:,.0f} km")

            tree = shapely.STRtree(geoms.values)
            frames = []
            full: dict[str, Any] = {}
            for members in tqdm(list(groups.values()), desc="Orphan tiles",
                                unit="tile", disable=single):
                tile_frame, rasters = self._trace_tile(
                    src, geoms, tree, members, offsets, receivable,
                    is_orphan_index, keep_rasters=single)
                frames.append(tile_frame)
                full = rasters

        counts = (pd.concat(frames, ignore_index=True)
                  .groupby(["orphan", "receiver"], as_index=False)["n"].sum()
                  if frames else
                  pd.DataFrame(columns=["orphan", "receiver", "n"]))
        return {"counts": counts, "catchment_ids": catchment_ids,
                "crs": crs, **full}

    def _trace_tile(
        self,
        src: Any,
        geoms: Any,
        tree: Any,
        members: list[int],
        offsets: dict[int, tuple[int, int]],
        receivable: np.ndarray,
        is_orphan_index: np.ndarray,
        keep_rasters: bool,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Traces the cells of one tile's orphans; returns cell counts."""
        c = self.config
        pad = c.max_trace_m
        bounds = shapely.total_bounds(geoms.values[members])
        window = from_bounds(
            bounds[0] - pad, bounds[1] - pad,
            bounds[2] + pad, bounds[3] + pad,
            src.transform,
        ).round_offsets().round_lengths()
        window = window.intersection(Window(0, 0, src.width, src.height))
        direction = src.read(1, window=window)
        transform = src.window_transform(window)

        rows, cols = direction.shape
        if keep_rasters:
            tqdm.write(f"D8 window: {rows:,} x {cols:,} cells")

        drow = np.zeros(direction.shape, np.int8)
        dcol = np.zeros(direction.shape, np.int8)
        valid = np.zeros(direction.shape, bool)
        for code, (dr, dc) in offsets.items():
            hit = direction == code
            drow[hit], dcol[hit], valid[hit] = dr, dc, True
        del direction

        # Only catchments touching the window, burned in global order so
        # orphans still land last; values are the global index + 1.
        box = shapely.box(*rasterio.windows.bounds(window, src.transform))
        nearby = np.sort(tree.query(box))
        catchment_index = features.rasterize(
            ((geoms.values[i], int(i) + 1) for i in nearby),
            out_shape=(rows, cols), transform=transform, fill=0,
            dtype="int32",
        )

        # Start only from this tile's orphans (others are traced in their
        # own tile), but every orphan can still be a receiver.
        start_mask = np.zeros(len(is_orphan_index), dtype=bool)
        start_mask[np.asarray(members) + 1] = True
        starts = start_mask[catchment_index]
        next_catchment = np.full((rows, cols), UNVISITED, np.int32)
        start_rows, start_cols = np.nonzero(starts)

        for r0, c0 in tqdm(
            zip(start_rows, start_cols), total=len(start_rows),
            desc="Tracing orphan cells", unit="cell", mininterval=2.0,
            leave=keep_rasters,
        ):
            if next_catchment[r0, c0] != UNVISITED:
                continue

            own = catchment_index[r0, c0]
            path_r = [int(r0)]
            path_c = [int(c0)]
            seen = {(int(r0), int(c0))}
            r, col = int(r0), int(c0)
            result = UNREACHED

            while True:
                if not valid[r, col]:
                    break
                r, col = r + int(drow[r, col]), col + int(dcol[r, col])
                if not (0 <= r < rows and 0 <= col < cols):
                    break
                if (r, col) in seen:
                    break  # D8 loop

                here = catchment_index[r, col]
                if here != 0 and here != own and receivable[here]:
                    result = int(here)
                    break
                if here == own:
                    known = next_catchment[r, col]
                    if known != UNVISITED:
                        result = int(known)
                        break
                    path_r.append(r)
                    path_c.append(col)
                seen.add((r, col))

            next_catchment[path_r, path_c] = result

        frame = pd.DataFrame({
            "orphan": catchment_index[starts],
            "receiver": np.where(next_catchment[starts] > 0,
                                 next_catchment[starts], 0),
        })
        frame = frame.groupby(["orphan", "receiver"], as_index=False).size()
        frame = frame.rename(columns={"size": "n"})
        rasters = ({"next_catchment": next_catchment,
                    "catchment_index": catchment_index,
                    "orphan_cells": is_orphan_index[catchment_index],
                    "transform": transform} if keep_rasters else {})
        return frame, rasters

    # ------------------------------------------------------------------
    # Assignment
    # ------------------------------------------------------------------

    def _assign(self, labels: dict[str, Any]) -> None:
        """Chains each orphan to the catchment most of its cells drain into.

        Candidates are ranked by cell share. Orphans are assigned most
        confident first, and an orphan whose top candidate would close a
        loop (A -> B -> A through orphans) takes its next-best candidate.
        If every candidate would close a loop, the orphan is left for the
        adjacent fallback.
        """
        cat = self.catchments
        ids = labels["catchment_ids"]
        counts = labels["counts"].copy()
        if counts.empty:
            return
        totals = counts.groupby("orphan")["n"].transform("sum")
        counts["share"] = counts["n"] / totals
        counts["orphan_id"] = ids[counts["orphan"].to_numpy() - 1]

        for orphan_id, group in counts.groupby("orphan_id"):
            cat.at[orphan_id, "orphan_cells"] = int(group["n"].sum())
            cat.at[orphan_id, "orphan_unreached_share"] = float(
                group.loc[group["receiver"] == 0, "share"].sum()
            )

        reached = counts[counts["receiver"] > 0].copy()
        reached["receiver_id"] = ids[reached["receiver"].to_numpy() - 1]
        reached = reached.sort_values(
            ["orphan_id", "share"], ascending=[True, False]
        )
        candidates = {
            orphan_id: list(zip(group["receiver_id"], group["share"]))
            for orphan_id, group in reached.groupby("orphan_id")
        }

        # Most confident orphans first, so uncertain ones adapt to them.
        order = sorted(candidates, key=lambda o: -candidates[o][0][1])
        graph = nx.DiGraph()
        graph.add_nodes_from(candidates)

        for orphan_id in order:
            options = candidates[orphan_id]
            chosen = None
            for rank, (receiver_id, share) in enumerate(options):
                if receiver_id in graph and nx.has_path(
                    graph, receiver_id, orphan_id
                ):
                    continue  # would close a loop
                chosen = (rank, receiver_id, share)
                break

            if chosen is None:
                continue

            rank, receiver_id, share = chosen
            graph.add_edge(orphan_id, receiver_id)
            cat.at[orphan_id, "orphan_receiver_id"] = str(receiver_id)
            cat.at[orphan_id, "orphan_purity"] = float(share)
            cat.at[orphan_id, "orphan_method"] = (
                "majority" if rank == 0 else "majority_loop_avoided"
            )

            runner = [o for i, o in enumerate(options) if i != rank]
            if runner:
                cat.at[orphan_id, "orphan_runner_up_id"] = str(runner[0][0])
                cat.at[orphan_id, "orphan_runner_up_share"] = float(
                    runner[0][1]
                )

    def _fallback_adjacent(self) -> None:
        """Routes orphans with no reached cells to their longest-boundary
        neighbor.

        Candidates are routed catchments, retained sinks, and orphans already
        assigned. Passes repeat until nothing changes, so slivers that only
        border other orphans route through an assigned neighbor. A neighbor
        whose chain already leads back to the orphan (it chose this orphan
        as its receiver) is skipped, so no loop is created.
        """
        cat = self.catchments

        graph = nx.DiGraph()
        graph.add_edges_from(
            (cid, rid) for cid, rid in zip(cat.index, cat["orphan_receiver_id"])
            if isinstance(rid, str)
        )

        def assigned_mask() -> pd.Series:
            return (
                (cat["routing_status"] == "routed")
                | (cat["sink_retained"] == 1)
                | (cat["is_orphan"] & cat["orphan_receiver_id"].notna())
            )

        while True:
            todo = cat.index[cat["is_orphan"] & cat["orphan_method"].isna()]
            if todo.empty:
                break

            targets = cat[assigned_mask()]
            tree = shapely.STRtree(targets.geometry.values)
            target_ids = targets.index.to_numpy()
            changed = False

            for catchment_id in todo:
                geometry = cat.at[catchment_id, "geometry"]
                boundary = geometry.boundary
                best, best_length = None, 0.0
                for i in tree.query(geometry.buffer(1.0),
                                    predicate="intersects"):
                    neighbor = target_ids[i]
                    if (neighbor in graph and catchment_id in graph
                            and nx.has_path(graph, neighbor, catchment_id)):
                        continue  # would close a loop
                    shared = boundary.intersection(
                        targets.geometry.values[i].buffer(1.0)
                    ).length
                    if shared > best_length:
                        best, best_length = neighbor, shared
                if best is not None:
                    cat.at[catchment_id, "orphan_receiver_id"] = str(best)
                    cat.at[catchment_id, "orphan_method"] = "adjacent"
                    graph.add_edge(catchment_id, str(best))
                    changed = True

            if not changed:
                break

        remaining = cat["is_orphan"] & cat["orphan_method"].isna()
        cat.loc[remaining, "orphan_method"] = "unresolved"

    def _finalize_fields(self) -> None:
        """Writes receivers into both routing systems and sets status."""
        cat = self.catchments
        assigned = cat["is_orphan"] & cat["orphan_receiver_id"].notna()

        receiver = cat.loc[assigned, "orphan_receiver_id"]
        cat.loc[assigned, "to_catchment_id"] = receiver

        # Resolve segment and receiving flowline by following receivers
        # until a routed catchment or retained sink (adjacent fallbacks can
        # point at another assigned orphan).
        def terminal_receiver(catchment_id: str) -> str:
            seen = set()
            node = catchment_id
            while (
                node in cat.index
                and cat.at[node, "is_orphan"]
                and isinstance(cat.at[node, "orphan_receiver_id"], str)
                and node not in seen
            ):
                seen.add(node)
                node = cat.at[node, "orphan_receiver_id"]
            return node

        final = receiver.index.map(terminal_receiver)
        final = pd.Series(final, index=receiver.index)
        receiver_retained = final.map(cat["sink_retained"]).fillna(0) == 1

        cat.loc[assigned, "hru_segment"] = (
            final.map(cat["hru_segment"]).fillna(0).astype(int)
        )
        cat.loc[assigned, "hru_to_source_id"] = final.map(
            cat["hru_to_source_id"]
        )

        to_sink = receiver.index[receiver_retained]
        to_network = receiver.index[~receiver_retained]
        cat.loc[to_network, "routing_status"] = "routed_orphan"
        cat.loc[to_sink, "routing_status"] = "routed_to_sink"
        cat.loc[to_sink, "hru_segment"] = 0

        retained = cat["sink_retained"] == 1
        cat.loc[retained, "routing_status"] = "sink_retained"
        cat.loc[retained, ["hru_segment", "to_catchment_id"]] = [0, None]

        unresolved = cat["is_orphan"] & (cat["orphan_method"] == "unresolved")
        cat.loc[unresolved, "routing_status"] = "unresolved"

        # A chain that ends at an unresolved orphan never reaches the
        # network: keep the chain links but mark it unresolved.
        dead_end = final.map(cat["is_orphan"]).fillna(False).astype(bool)
        dead = dead_end.index[dead_end]
        cat.loc[dead, "routing_status"] = "unresolved"
        cat.loc[dead, "hru_segment"] = 0

        cat["hru_segment"] = cat["hru_segment"].fillna(0).astype(int)

    # ------------------------------------------------------------------
    # QA and outputs
    # ------------------------------------------------------------------

    def _report(self) -> dict[str, Any]:
        """Builds the orphan QA report."""
        cat = self.catchments
        cat["area_km2_final"] = cat.geometry.area / 1e6
        handled = cat["pending_status"].isin(self.config.orphan_statuses)
        o = cat[handled]

        def counts(series: pd.Series) -> dict[str, int]:
            return {str(k): int(v) for k, v in
                    series.value_counts(dropna=False).items()}

        def weighted(group: pd.DataFrame) -> dict[str, Any]:
            g = group[group["orphan_method"].isin(
                ("majority", "majority_loop_avoided"))]
            area = g["area_km2_final"]
            purity = g["orphan_purity"]
            return {
                "catchments": int(len(group)),
                "area_km2": round(float(group["area_km2_final"].sum()), 3),
                "area_weighted_purity": (
                    round(float(np.average(purity, weights=area)), 3)
                    if area.sum() > 0 else None
                ),
                "lumped_area_km2": round(
                    float((area * (1 - purity)).sum()), 3
                ),
                "area_purity_ge_0_8_pct": (
                    round(100 * float(area[purity >= 0.8].sum()
                                      / area.sum()), 1)
                    if area.sum() > 0 else None
                ),
            }

        # Final catchment graph.
        graph = nx.DiGraph()
        graph.add_nodes_from(cat.index)
        graph.add_edges_from(
            (cid, t) for cid, t in zip(cat.index, cat["to_catchment_id"])
            if isinstance(t, str) and t in cat.index
        )
        outlet = cat.index[
            (cat["routing_status"] == "routed") & cat["to_catchment_id"].isna()
        ]
        reaching = set()
        for node in outlet:
            reaching |= nx.ancestors(graph, node) | {node}
        routed = cat.index[cat["routing_status"].isin(
            ("routed", "routed_orphan"))]

        sinks = cat[cat["is_sink_candidate"]]

        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "method": "majority",
            "sink_elevation_buffer_m": self.config.sink_elevation_buffer_m,
            "orphans_in": int(handled.sum()),
            "orphan_area_km2": round(float(o["area_km2_final"].sum()), 3),
            "orphan_method_counts": counts(o["orphan_method"]),
            "final_status_counts": counts(cat["routing_status"]),
            "final_status_area_km2": {
                str(k): round(float(v), 3) for k, v in
                cat.groupby("routing_status")["area_km2_final"].sum().items()
            },
            "majority_by_pending_status": {
                str(k): weighted(g) for k, g in o.groupby("pending_status")
            },
            "majority_overall": weighted(o),
            "sink_test": {
                "candidates": int(len(sinks)),
                "retained": int(sinks["sink_retained"].sum()),
                "retained_area_km2": round(float(
                    sinks.loc[sinks["sink_retained"] == 1,
                              "area_km2_final"].sum()), 3),
                "depth_m_quantiles": {
                    str(q): round(float(v), 2) for q, v in
                    sinks["sink_depth_m"].quantile([0.5, 0.9, 0.99]).items()
                } if sinks["sink_depth_m"].notna().any() else {},
            },
            "orphans_to_orphan": int(
                (o["orphan_receiver_id"].map(cat["is_orphan"]) == True).sum()
            ),
            "orphan_chain_depth_max": self._max_chain_depth(),
            "routed_to_sink": int((cat["routing_status"]
                                   == "routed_to_sink").sum()),
            "catchment_graph_is_dag": bool(
                nx.is_directed_acyclic_graph(graph)
            ),
            "network_outlets": int(len(outlet)),
            "routed_not_reaching_outlet": int(
                (~pd.Index(routed).isin(list(reaching))).sum()
            ),
            "routed_area_pct": round(100 * float(
                cat.loc[routed, "area_km2_final"].sum()
                / cat["area_km2_final"].sum()), 2),
        }
        return report

    def _max_chain_depth(self) -> int:
        """Longest orphan-to-orphan chain before reaching a routed catchment
        or retained sink."""
        cat = self.catchments
        depth: dict[str, int] = {}

        def walk(node: str) -> int:
            if node in depth:
                return depth[node]
            receiver = cat.at[node, "orphan_receiver_id"]
            if (
                not cat.at[node, "is_orphan"]
                or not isinstance(receiver, str)
                or receiver not in cat.index
            ):
                depth[node] = 0
                return 0
            depth[node] = 1 + walk(receiver)
            return depth[node]

        orphans = cat.index[cat["is_orphan"]]
        return max((walk(n) for n in orphans), default=0)

    def _consolidate_pieces(self) -> dict[str, Any] | None:
        """Merges terrain-cracked ditch pieces using the final routing.

        Always merges from the refactor step's fine pieces: a layer without
        ``merged_from`` is fresh from the refactor (and is saved as the
        fine copy); otherwise the fine copy is used, so reruns do not merge
        twice. Trace-contributor piece IDs in the catchments are rewritten
        to the merged IDs.
        """
        cfg = self.config
        if not cfg.consolidate_ditch_pieces:
            return None
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}
        if cfg.ditch_piece_layer not in layers:
            return None
        pieces = lower_columns(gpd.read_file(
            cfg.gpkg_path, layer=cfg.ditch_piece_layer)).to_crs(cfg.work_crs)
        fine_layer = f"{cfg.ditch_piece_layer}_fine"
        if "merged_from" in pieces.columns:
            if fine_layer not in layers:
                tqdm.write(f"{cfg.ditch_piece_layer} is already merged and "
                           f"{fine_layer} is missing; leaving pieces as is.")
                return None
            pieces = lower_columns(gpd.read_file(
                cfg.gpkg_path, layer=fine_layer)).to_crs(cfg.work_crs)
        if pieces.empty or "cracked_to_catchment_id" not in pieces.columns:
            return None

        pieces["part_id"] = pieces["part_id"].astype(str)
        pieces["parent_catchment_id"] = pieces[
            "parent_catchment_id"].astype(str)
        cat = self.catchments
        to = {str(k): str(v) for k, v in cat["to_catchment_id"].items()
              if isinstance(v, str) and v}
        merged, mapping = merge_pieces(
            pieces, to, cfg.merge_equivalent_pieces,
            cfg.min_piece_area_ha / 100.0)
        if cfg.min_island_m2 > 0:
            merged = despeckle_pieces(merged, cfg.min_island_m2)

        column = "trace_contributor_part_ids"
        if column in cat.columns:
            def remap(text: Any) -> Any:
                if not isinstance(text, str) or not text:
                    return text
                return ",".join(sorted({mapping.get(i, i)
                                        for i in text.split(",") if i}))
            cat[column] = cat[column].map(remap)
            if "n_trace_contributor_parts" in cat.columns:
                cat["n_trace_contributor_parts"] = cat[column].map(
                    lambda t: len(t.split(",")) if isinstance(t, str) and t
                    else 0)

        tqdm.write(f"Ditch pieces: {len(pieces)} -> {len(merged)} after "
                   "merging")
        return {
            "fine": gpd.GeoDataFrame(pieces, geometry="geometry",
                                     crs=cfg.work_crs),
            "merged": merged,
            "report": {
                "ditch_pieces_fine": int(len(pieces)),
                "ditch_pieces_merged": int(len(merged)),
                "ditch_pieces_under_10ha_pct": round(
                    100.0 * float((merged["part_area_km2"] < 0.1).mean()), 1),
            },
        }

    def _write(self, report: dict[str, Any], labels: dict[str, Any]) -> None:
        """Writes domain layers, assignments, QA, and snapshot."""
        cfg = self.config
        cfg.qa_dir.mkdir(parents=True, exist_ok=True)
        cat = self.catchments.reset_index(drop=True)

        drop = ["is_orphan", "is_sink_candidate", "area_km2_final"]
        lead = [col for col in (
            "hru_id", "catchment_id", "source_id", "to_source_id",
            "hru_to_source_id", "to_catchment_id", "hru_segment",
            "routing_status", "pending_status", "orphan_method",
            "orphan_receiver_id", "orphan_purity", "orphan_runner_up_id",
            "orphan_runner_up_share", "orphan_unreached_share",
            "orphan_cells", "sink_depth_m", "sink_retained",
        ) if col in cat.columns]
        rest = [col for col in cat.columns if col not in lead + drop]
        domain_catchments = cat[lead + rest]

        hru_fields = [col for col in (
            "hru_id", "hru_segment", "catchment_id", "routing_status",
            "hru_area_m2", "hru_area_acres", "waterbody_frac", "small_hru",
            "geometry",
        ) if col in cat.columns]
        domain_hrus = cat[hru_fields]

        for name, gdf in (("domain_catchments", domain_catchments),
                          ("domain_hrus", domain_hrus)):
            write_layer(gpd.GeoDataFrame(gdf, crs=cfg.work_crs),
                        cfg.gpkg_path, name)

        if self._pieces is not None:
            write_layer(self._pieces["fine"], cfg.gpkg_path,
                        f"{cfg.ditch_piece_layer}_fine")
            write_layer(self._pieces["merged"], cfg.gpkg_path,
                        cfg.ditch_piece_layer)

        assigned = domain_catchments[
            domain_catchments["pending_status"].isin(cfg.orphan_statuses)
        ]
        assigned.drop(columns="geometry").to_csv(
            cfg.qa_dir / "orphan_assignments.csv", index=False
        )

        (cfg.qa_dir / "orphan_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "orphan_config.toml")

        if cfg.write_label_raster:
            if "next_catchment" in labels:
                self._write_label_raster(labels)
            else:
                tqdm.write("Label raster skipped: orphan tracing was tiled "
                           "(set tile_size_m=0 to write it).")

    def _write_label_raster(self, labels: dict[str, Any]) -> None:
        """Writes, for orphan cells, the hru_id of the next catchment each
        cell drains into."""
        cat = self.catchments
        hru_of = cat["hru_id"].to_dict()
        lookup = np.array(
            [0] + [int(hru_of.get(cid, 0)) for cid in labels["catchment_ids"]],
            dtype=np.int32,
        )
        nxt = labels["next_catchment"]
        out = np.where(
            labels["orphan_cells"] & (nxt > 0),
            lookup[np.clip(nxt, 0, None)],
            0,
        ).astype(np.int32)

        profile = {
            "driver": "GTiff", "height": out.shape[0], "width": out.shape[1],
            "count": 1, "dtype": "int32", "crs": labels["crs"],
            "transform": labels["transform"], "nodata": 0,
            "compress": "deflate", "tiled": True,
        }
        with rasterio.open(self.config.qa_dir / "orphan_drains_to.tif", "w",
                           **profile) as dst:
            dst.write(out, 1)


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Routes Gallatin orphan catchments with a 1 m sink buffer."""
    rasters = Path(r"C:\Users\CND367\Documents\PRMS\rasters")

    config = OrphanConfig(
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        flow_direction=(rasters, "Gallatin_10m_flowdir.tif"),
        flow_direction_encoding="esri",
        # Unconditioned (not filled or breached) DEM for the sink test.
        dem=(rasters, "Gallatin_10mDEM.tif"),
        sink_elevation_buffer_m=1.0,
        write_label_raster=True,
    )

    report = OrphanRouter(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
