r"""Get the upstream watershed of a flowline from the domain database.

Given a flowline (``source_id`` or ``segment_id`` from model_segments), find
its catchment in the database built by Build_Database.py and return every
catchment upstream of it through ``to_catchment_id`` routing.

Methods:

    huc12        (default) Trusts HUC12 boundaries. Walks catchments until
                 it reaches the main outlet of an upstream HUC12 (one the
                 HUC12 graph, WBD ToHUC by default, says flows in); that
                 HUC12 is taken whole, plus every HUC12 upstream of it. If
                 the selected catchment is its HUC12's main outlet, the
                 whole HUC12 is taken at once. Approximate where WBD boundaries and
                 catchment drainage disagree; ``Watershed.approximate`` is
                 True.
    interval     One indexed range query on the precomputed depth-first
                 interval. Exact; cost does not grow with watershed size.
    huc12_exact  Like huc12, but only HUC12s flagged ``clean`` are taken
                 whole; others are walked catchment by catchment. Exact.
    catchment    Walk to_catchment_id upstream one catchment at a time.
                 Exact; slowest. Useful as a reference.

Artificial routing: with ``exclude_artificial`` (default), catchments whose
water reaches the network through a ditch (``behind_artificial`` in the
database: ditch catchments, via-ditch catchments, and anything that drains
into them) are left out of catchment-by-catchment walking, and the walk does
not continue upstream of them. This applies to every method. HUC12s taken
whole (``huc12`` and ``huc12_exact``) include every catchment in them,
canals included (``whole_huc12_includes_ditches``, default on), so trusting
a HUC12 boundary leaves no canal holes. The ``huc12`` walk also continues
into catchments outside the whole HUC12s that drain into them, so drainage
that leaves a HUC12 through a neighbor and comes back is not lost.

Trace contributors (``add_trace_contributors``, default on): when the
refactor step reconnected a natural reach across canals, it recorded the
catchments the trace passed through on the receiving catchment
(``trace_contributor_ids``). When a receiver is in the watershed, those
catchments are added; with ``chain_trace_contributors`` (default off), if
one is itself a receiver for other traces, its contributors are added too,
repeating until nothing new is found. Sinks are never added, and with
``trace_contributors_exclude_ditches`` (default on) neither are ditch
catchments (``network_role`` removed_artificial); the canal fill can still
add a ditch that ends up enclosed. This slightly overestimates, but closes gaps along traces.

Ditch parts (``use_ditch_parts``, default on): when the database has the
``ditch_parts`` table (cracked ditch catchments, one row per polygon part),
trace contributors and the canal fill work with parts instead of whole
ditch catchments. A watershed gets only the pieces a trace crosses or that
lie within its footprint, not a whole canal strip running kilometers away.
Parts count in the watershed's area and appear in the GeoJSON with their
parent's ID; a part is skipped if its parent is already in the watershed
whole. Without the table, whole ditch catchments are used as before.

Order: watershed method, then trace contributors, then canal fill, so the
fill checks against the expanded boundary (a canal may only become enclosed
once contributors are added).

Canal fill (``fill_canals``, default on): excluding ditch catchments can
leave holes inside a watershed where canal strips pass through it. With
``fill_canals``, each HUC12 the watershed walks through is checked once:

    1. Footprint: the outline of the watershed's catchments in that HUC12
       and HUC12s within ``fill_context_steps`` WBD links (default 2), holes
       filled, buffered outward by ``fill_buffer_m`` (default 100 m). The walked
       HUC12s' WBD neighbors (not taken whole) are checked too.
    2. Only canal catchments are candidates (``behind_artificial``: ditch
       catchments and catchments whose water reaches the network through a
       ditch); natural catchments belong to their own networks and are
       never added by geometry. Any candidate in that HUC12 that is not in
       the watershed, has at
       least ``fill_min_inside`` of its area within the footprint (default
       0.45), and is not a sink (``routing_status``
       sink_retained or routed_to_sink) is added. It counts in the
       watershed's catchments, area, and GeoJSON.

Set ``fill_canals=False`` to skip the geometry check entirely.

HUC12s taken whole are not checked (they already include their canals).

Speed: when the database has the ``huc12_outline`` table (each HUC12's
dissolved catchment outline, from Build_Database.py), HUC12s taken whole use
their stored outline in the watershed outline and the canal-fill footprint,
so only the walked catchments are dissolved at query time.

A segment without its own catchment (a short connector inside another
catchment) is resolved to the catchments of the segments directly upstream
of it, or, for a headwater connector with nothing upstream, to the catchment
it lies inside.

Typical use:

    finder = WatershedFinder(WatershedConfig(db_dir, "domain.sqlite"))
    shed = finder.watershed("23002900012345")            # by source_id
    shed = finder.watershed(812, id_field="segment_id")  # by segment_id
    print(shed.area_km2, len(shed.catchment_ids))
    polygon = finder.watershed_polygon(shed)              # dissolved outline
    finder.write_geojson(shed, out_dir, "watershed.geojson")  # WGS84 file
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup before GeoPandas).
import utils  # noqa: F401

import geopandas as gpd
import pandas as pd
import shapely
from shapely.geometry import Polygon

VALID_METHODS = ("huc12", "interval", "huc12_exact", "catchment")
VALID_HUC12_GRAPHS = ("wbd", "catchment")

# routing_status values treated as sinks: never added by fill_canals.
SINK_STATUSES = ("sink_retained", "routed_to_sink")


# =============================================================================
# Configuration and result
# =============================================================================


class WatershedConfig:
    """Stores watershed-query settings.

    Everything, geometry included, comes from the database.

    Args:
        db_dir: Folder containing the database.
        db_name: SQLite database file name.
        method: Default method for :meth:`WatershedFinder.watershed`.
        exclude_artificial: Leave out catchments that drain through a
            ditch during catchment-by-catchment walking, and do not walk
            upstream of them.
        whole_huc12_includes_ditches: HUC12s taken whole include all their
            catchments, ditch drainage included. False applies
            ``exclude_artificial`` inside whole HUC12s too (leaves holes).
        huc12_graph: HUC12 links for the ``huc12`` method: ``wbd`` (WBD
            ToHUC, the standard HUC12 hierarchy) or ``catchment`` (links
            derived from catchment routing).
        use_ditch_parts: Use cracked ditch parts (``ditch_parts`` table) in
            place of whole ditch catchments for trace contributors and the
            canal fill. Ignored if the database has no parts.
        add_trace_contributors: Add the catchments recorded as passed
            through by reconnection traces ending at receivers in the
            watershed (with chains), unless they are sinks. Needs a database
            built from a refactor run that recorded them.
        chain_trace_contributors: If a contributor is itself a receiver for
            other traces, add its contributors too (repeating). Those
            chained traces deliver water to the contributor, not
            necessarily to this watershed, so this can overestimate more.
        trace_contributors_exclude_ditches: Skip trace contributors that are
            whole ditch catchments (``network_role`` removed_artificial); a
            skipped ditch is not followed for chains either. Ditch parts
            recorded by a cracked refactor run are always added.
        fill_canals: Run the geometry check that adds excluded catchments
            lying within the watershed's buffered footprint (per walked
            HUC12), unless they are sinks. False skips it entirely.
        fill_buffer_m: Outward buffer applied to the footprint.
        fill_min_inside: Share of a catchment's area that must lie within
            the footprint for it to be added. 1.0 = completely within; a
            lower value (for example 0.5) also adds canal strips that cross
            the watershed boundary.
        fill_context_steps: WBD links around each checked HUC12 whose
            watershed catchments form the footprint (2 catches holes
            enclosed with help from neighbors of neighbors).
    """

    def __init__(
        self,
        db_dir: str | Path,
        db_name: str = "domain.sqlite",
        method: str = "huc12",
        exclude_artificial: bool = True,
        whole_huc12_includes_ditches: bool = True,
        huc12_graph: str = "wbd",
        use_ditch_parts: bool = True,
        add_trace_contributors: bool = True,
        chain_trace_contributors: bool = False,
        trace_contributors_exclude_ditches: bool = True,
        fill_canals: bool = True,
        fill_buffer_m: float = 100.0,
        fill_min_inside: float = 0.45,
        fill_context_steps: int = 2,
    ) -> None:
        """Initializes and validates query settings."""
        self.db_dir = Path(db_dir)
        self.db_name = str(db_name)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Run Build_Database.py."
            )
        if method not in VALID_METHODS:
            raise ValueError(f"method must be one of {VALID_METHODS}.")
        if huc12_graph not in VALID_HUC12_GRAPHS:
            raise ValueError(
                f"huc12_graph must be one of {VALID_HUC12_GRAPHS}."
            )
        self.method = method
        self.exclude_artificial = bool(exclude_artificial)
        self.whole_huc12_includes_ditches = bool(whole_huc12_includes_ditches)
        self.huc12_graph = huc12_graph
        self.use_ditch_parts = bool(use_ditch_parts)
        self.add_trace_contributors = bool(add_trace_contributors)
        self.chain_trace_contributors = bool(chain_trace_contributors)
        self.trace_contributors_exclude_ditches = bool(
            trace_contributors_exclude_ditches)
        self.fill_canals = bool(fill_canals)
        self.fill_buffer_m = float(fill_buffer_m)
        self.fill_min_inside = float(fill_min_inside)
        self.fill_context_steps = int(fill_context_steps)
        if not 0.0 < self.fill_min_inside <= 1.0:
            raise ValueError("fill_min_inside must be in (0, 1].")

    @property
    def db_path(self) -> Path:
        """Returns the database path."""
        return self.db_dir / self.db_name


@dataclass
class Watershed:
    """Result of a watershed query."""

    flowline_id: str
    start_catchment_ids: list[str]
    catchment_ids: list[str]
    area_km2: float
    method: str
    seconds: float
    whole_huc12s: list[str] = field(default_factory=list)
    approximate: bool = False
    excluded_artificial: bool = True
    part_ids: list[str] = field(default_factory=list)
    part_area_km2: float = 0.0
    trace_contributor_ids: list[str] = field(default_factory=list)
    trace_contributor_part_ids: list[str] = field(default_factory=list)
    trace_contributor_area_km2: float = 0.0
    filled_canal_ids: list[str] = field(default_factory=list)
    filled_part_ids: list[str] = field(default_factory=list)
    filled_canal_area_km2: float = 0.0

    def summary(self) -> dict[str, Any]:
        """Returns a short JSON-compatible summary."""
        return {
            "flowline_id": self.flowline_id,
            "method": self.method,
            "catchments": len(self.catchment_ids),
            "area_km2": round(self.area_km2, 3),
            "whole_huc12s": len(self.whole_huc12s),
            "approximate": self.approximate,
            "excluded_artificial": self.excluded_artificial,
            "ditch_parts": len(self.part_ids),
            "ditch_part_area_km2": round(self.part_area_km2, 3),
            "trace_contributors": len(self.trace_contributor_ids),
            "trace_contributor_parts": len(self.trace_contributor_part_ids),
            "trace_contributor_area_km2": round(
                self.trace_contributor_area_km2, 3),
            "filled_canals": len(self.filled_canal_ids),
            "filled_parts": len(self.filled_part_ids),
            "filled_canal_area_km2": round(self.filled_canal_area_km2, 3),
            "seconds": round(self.seconds, 4),
        }


# =============================================================================
# Finder
# =============================================================================


class WatershedFinder:
    """Answers upstream-watershed queries against the domain database.

    Args:
        config: Query settings.
    """

    def __init__(self, config: WatershedConfig) -> None:
        """Opens the database. Graph structures load on first use."""
        self.config = config
        self.db = sqlite3.connect(config.db_path, check_same_thread=False)
        self._graph_loaded = False

    def close(self) -> None:
        """Closes the database connection."""
        self.db.close()

    # ------------------------------------------------------------------
    # Public queries
    # ------------------------------------------------------------------

    def watershed(
        self,
        flowline_id: str | int,
        id_field: str = "source_id",
        method: str | None = None,
    ) -> Watershed:
        """Returns every catchment upstream of a flowline (inclusive).

        Args:
            flowline_id: The flowline's ``source_id`` or ``segment_id``.
            id_field: ``source_id`` or ``segment_id``.
            method: Overrides the configured method for this query.
        """
        method = method or self.config.method
        if method not in VALID_METHODS:
            raise ValueError(f"method must be one of {VALID_METHODS}.")

        t0 = time.perf_counter()
        starts = self.start_catchments(flowline_id, id_field)
        whole: list[str] = []

        if method == "interval":
            ids = self._by_interval(starts)
        else:
            self._load_graph()
            if method == "catchment":
                ids = self._by_catchment(starts)
            elif method == "huc12_exact":
                ids, whole = self._by_huc12_exact(starts)
            else:
                ids, whole = self._by_huc12(starts)

        # Trace contributors first: they can expand the boundary, and the
        # canal fill then checks against the expanded watershed.
        ids = set(ids)
        parts: set[str] = set()
        contributors: list[str] = []
        contributor_parts: list[str] = []
        if self.config.add_trace_contributors:
            contributors, contributor_parts = self._add_trace_contributors(
                ids, parts)

        filled: list[str] = []
        filled_parts: list[str] = []
        if self.config.fill_canals:
            filled, filled_parts = self._fill_canals(ids, set(whole), parts)

        # A part is redundant if its parent ended up in the watershed whole.
        info = self._parts()
        parts = {p for p in parts if info[p]["parent"] not in ids}
        contributor_parts = [p for p in contributor_parts if p in parts]
        filled_parts = [p for p in filled_parts if p in parts]

        seconds = time.perf_counter() - t0
        return Watershed(
            flowline_id=str(flowline_id),
            start_catchment_ids=starts,
            catchment_ids=sorted(ids),
            area_km2=self._area(ids) + self._part_area(parts),
            method=method,
            seconds=seconds,
            whole_huc12s=sorted(whole),
            approximate=method == "huc12",
            excluded_artificial=self.config.exclude_artificial,
            part_ids=sorted(parts),
            part_area_km2=self._part_area(parts),
            trace_contributor_ids=sorted(contributors),
            trace_contributor_part_ids=sorted(contributor_parts),
            trace_contributor_area_km2=(
                self._area(set(contributors))
                + self._part_area(set(contributor_parts))),
            filled_canal_ids=sorted(filled),
            filled_part_ids=sorted(filled_parts),
            filled_canal_area_km2=(self._area(set(filled))
                                   + self._part_area(set(filled_parts))),
        )

    def start_catchments(
        self,
        flowline_id: str | int,
        id_field: str = "source_id",
    ) -> list[str]:
        """Returns the catchment(s) a flowline routes from.

        A segment's own catchment, or for a segment without one, the
        catchments of the nearest upstream segments that have one.
        """
        if id_field not in ("source_id", "segment_id"):
            raise ValueError("id_field must be 'source_id' or 'segment_id'.")

        value = str(flowline_id) if id_field == "source_id" else int(
            flowline_id
        )
        row = self.db.execute(
            f"SELECT segment_id, catchment_id FROM segments "
            f"WHERE {id_field} = ?", (value,)
        ).fetchone()

        if row is None:
            # Not a segment (for example a removed ditch): try the
            # catchment of that flowline directly.
            hit = self.db.execute(
                "SELECT catchment_id FROM catchments WHERE source_id = ?",
                (str(flowline_id),),
            ).fetchone()
            if hit is None:
                raise KeyError(f"No segment or catchment for {flowline_id}.")
            return [hit[0]]

        segment_id, catchment_id = row
        if catchment_id:
            return [catchment_id]

        container = self.db.execute(
            "SELECT container_catchment_id FROM segments WHERE segment_id = ?",
            (segment_id,),
        ).fetchone()
        container = container[0] if container else None

        starts: list[str] = []
        frontier = [segment_id]
        seen = {segment_id}
        while frontier:
            current = frontier.pop()
            for seg, cid in self.db.execute(
                "SELECT segment_id, catchment_id FROM segments "
                "WHERE to_segment_id = ?", (current,)
            ):
                if seg in seen:
                    continue
                seen.add(seg)
                if cid:
                    starts.append(cid)
                else:
                    frontier.append(seg)
        if not starts:
            # Headwater connector: route from the catchment it lies inside.
            if container:
                return [container]
            raise KeyError(f"No catchment for {flowline_id}.")
        return starts

    def watershed_catchments(self, shed: Watershed) -> gpd.GeoDataFrame:
        """Returns the watershed's polygons: catchments plus ditch parts.

        Parts have ``catchment_id`` set to their part ID, ``is_part`` = 1,
        and ``parent_catchment_id``.
        """
        catchments = self._shapes(shed.catchment_ids)
        catchments["is_part"] = 0
        catchments["parent_catchment_id"] = None
        if not shed.part_ids:
            return catchments
        info = self._parts()
        parts = self._part_shapes(shed.part_ids).rename(
            columns={"part_id": "catchment_id"})
        parts["is_part"] = 1
        parts["parent_catchment_id"] = [info[p]["parent"]
                                        for p in parts["catchment_id"]]
        return gpd.GeoDataFrame(
            pd.concat([catchments, parts], ignore_index=True),
            geometry="geometry", crs=catchments.crs,
        )

    def watershed_polygon(self, shed: Watershed) -> gpd.GeoDataFrame:
        """Returns the dissolved watershed outline from the database.

        Whole HUC12s use stored outlines when the database has them.
        """
        self._load_graph()
        whole = set(shed.whole_huc12s) if self._has_outlines() else set()
        pieces = list(self._huc_outlines(sorted(whole)).values())
        rest = [c for c in shed.catchment_ids
                if self._huc_of.get(c) not in whole]
        pieces += list(self._shapes(rest).geometry.values)
        pieces += list(self._part_shapes(shed.part_ids).geometry.values)
        outline = shapely.union_all(pieces)
        return gpd.GeoDataFrame(
            [{"flowline_id": shed.flowline_id,
              "catchments": len(shed.catchment_ids),
              "area_km2": shed.area_km2,
              "ditch_parts": len(shed.part_ids),
              "trace_contributors": len(shed.trace_contributor_ids),
              "trace_contributor_parts": len(shed.trace_contributor_part_ids),
              "trace_contributor_area_km2": shed.trace_contributor_area_km2,
              "filled_canals": len(shed.filled_canal_ids),
              "filled_parts": len(shed.filled_part_ids),
              "filled_canal_area_km2": shed.filled_canal_area_km2}],
            geometry=[outline], crs=self._crs(),
        )

    def _shapes(self, ids: list[str]) -> gpd.GeoDataFrame:
        """Reads catchment polygons for IDs from the database."""
        if not self._has_table("catchment_geometry"):
            raise ValueError(
                "The database has no catchment_geometry table; rebuild it "
                "with include_geometry=True."
            )
        frames = []
        for start in range(0, len(ids), 900):  # SQLite parameter limit
            chunk = ids[start:start + 900]
            marks = ",".join("?" * len(chunk))
            frames.append(pd.read_sql_query(
                "SELECT catchment_id, wkb FROM catchment_geometry "
                f"WHERE catchment_id IN ({marks})",
                self.db, params=chunk,
            ))
        table = (pd.concat(frames, ignore_index=True) if frames
                 else pd.DataFrame({"catchment_id": [], "wkb": []}))
        return gpd.GeoDataFrame(
            table[["catchment_id"]],
            geometry=gpd.GeoSeries.from_wkb(table["wkb"]),
            crs=self._crs(),
        )

    def write_geojson(
        self,
        shed: Watershed,
        folder: str | Path,
        file_name: str,
        dissolve: bool = True,
        fields: tuple[str, ...] = ("huc12", "routing_status",
                                   "upstream_area_km2"),
    ) -> Path:
        """Writes the watershed to a GeoJSON file in WGS84 (EPSG:4326).

        GeoJSON (RFC 7946) uses longitude/latitude, which web maps expect,
        so geometry is reprojected from the database CRS.

        Args:
            shed: Result of :meth:`watershed`.
            folder: Output folder (created if missing).
            file_name: Output file name, for example ``"watershed.geojson"``.
            dissolve: One outline feature (True) or one feature per
                catchment (False). Per-catchment output flags catchments
                added as trace contributors (``trace_contributor`` = 1) and
                by the canal fill (``filled_canal`` = 1); ditch parts have
                ``is_part`` = 1 and ``parent_catchment_id``.
            fields: Database fields added to each catchment feature when
                ``dissolve`` is False.

        Returns:
            Path of the written file.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name

        if dissolve:
            features = self.watershed_polygon(shed)
            features["method"] = shed.method
        else:
            features = self.watershed_catchments(shed)
            if fields:
                table = self.attributes(shed)
                if shed.part_ids:
                    # Parts take their parent's attributes.
                    info = self._parts()
                    parent_rows = pd.read_sql_query(
                        "SELECT * FROM catchments WHERE catchment_id IN "
                        f"({','.join('?' * len(set(info[p]['parent'] for p in shed.part_ids)))})",
                        self.db,
                        params=sorted({info[p]["parent"]
                                       for p in shed.part_ids}),
                    ).set_index("catchment_id")
                    part_rows = parent_rows.loc[
                        [info[p]["parent"] for p in shed.part_ids]
                    ].reset_index(drop=True)
                    part_rows["catchment_id"] = shed.part_ids
                    table = pd.concat([table, part_rows], ignore_index=True)
                keep = ["catchment_id"] + [f for f in fields
                                           if f in table.columns]
                features = features.merge(table[keep], on="catchment_id",
                                          how="left")
            features["trace_contributor"] = features["catchment_id"].isin(
                set(shed.trace_contributor_ids)
                | set(shed.trace_contributor_part_ids)).astype(int)
            features["filled_canal"] = features["catchment_id"].isin(
                set(shed.filled_canal_ids)
                | set(shed.filled_part_ids)).astype(int)
            features["flowline_id"] = shed.flowline_id

        features.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")
        return path

    def attributes(self, shed: Watershed) -> pd.DataFrame:
        """Returns the database rows for the watershed's catchments."""
        ids = shed.catchment_ids
        frames = []
        for start in range(0, len(ids), 900):  # SQLite parameter limit
            chunk = ids[start:start + 900]
            marks = ",".join("?" * len(chunk))
            frames.append(pd.read_sql_query(
                f"SELECT * FROM catchments WHERE catchment_id IN ({marks})",
                self.db, params=chunk,
            ))
        return pd.concat(frames, ignore_index=True) if frames else (
            pd.DataFrame()
        )

    # ------------------------------------------------------------------
    # Methods
    # ------------------------------------------------------------------

    def _add_trace_contributors(
        self,
        ids: set[str],
        parts: set[str],
    ) -> tuple[list[str], list[str]]:
        """Adds trace contributors of receivers in the watershed.

        Whole-catchment contributors are added to ``ids`` (chained when
        configured); ditch-part contributors are added to ``parts``.
        Sinks are skipped. Both sets are updated in place.

        Returns:
            Catchment IDs added and part IDs added.
        """
        receivers = self._trace_receivers()
        part_receivers = self._part_receivers if self._use_parts() else {}
        if not receivers and not part_receivers:
            return [], []

        info = self._parts()
        added: list[str] = []
        added_parts: list[str] = []
        queue = deque(c for c in ids
                      if c in receivers or c in part_receivers)
        seen: set[str] = set()
        while queue:
            receiver = queue.popleft()
            if receiver in seen:
                continue
            seen.add(receiver)
            for cid in receivers.get(receiver, ()):
                if cid in ids or cid in self._sink_ids:
                    continue
                if (self.config.trace_contributors_exclude_ditches
                        and cid in self._ditch_ids):
                    continue
                ids.add(cid)
                added.append(cid)
                if self.config.chain_trace_contributors and (
                        cid in receivers or cid in part_receivers):
                    queue.append(cid)  # chain: a contributor that receives
            for pid in part_receivers.get(receiver, ()):
                part = info.get(pid)
                if part is None or pid in parts:
                    continue
                if part["status"] in SINK_STATUSES:
                    continue
                parts.add(pid)
                added_parts.append(pid)
        return added, added_parts

    def _trace_receivers(self) -> dict[str, list[str]]:
        """Receiver catchment -> trace contributor IDs (loaded once)."""
        if hasattr(self, "_receivers"):
            return self._receivers

        columns = {r[1] for r in self.db.execute(
            "PRAGMA table_info(catchments)")}
        self._receivers: dict[str, list[str]] = {}
        self._part_receivers = {}
        sinks = ",".join("?" * len(SINK_STATUSES))
        self._sink_ids = {r[0] for r in self.db.execute(
            "SELECT catchment_id FROM catchments "
            f"WHERE routing_status IN ({sinks})", SINK_STATUSES)}
        self._ditch_ids = (
            {r[0] for r in self.db.execute(
                "SELECT catchment_id FROM catchments "
                "WHERE network_role = 'removed_artificial'")}
            if "network_role" in columns else set()
        )

        if "trace_contributor_ids" not in columns:
            print("WARNING: the database has no trace_contributor_ids; "
                  "rebuild it from a refactor run that records them. "
                  "Trace contributors are skipped.")
            return self._receivers

        for cid, text in self.db.execute(
            "SELECT catchment_id, trace_contributor_ids FROM catchments "
            "WHERE trace_contributor_ids IS NOT NULL "
            "AND trace_contributor_ids != ''"
        ):
            self._receivers[cid] = [c for c in text.split(",") if c]

        self._part_receivers: dict[str, list[str]] = {}
        if "trace_contributor_part_ids" in columns:
            for cid, text in self.db.execute(
                "SELECT catchment_id, trace_contributor_part_ids "
                "FROM catchments WHERE trace_contributor_part_ids IS NOT "
                "NULL AND trace_contributor_part_ids != ''"
            ):
                self._part_receivers[cid] = [p for p in text.split(",") if p]
        return self._receivers

    def _fill_canals(
        self,
        ids: set[str],
        whole: set[str],
        parts: set[str],
    ) -> tuple[list[str], list[str]]:
        """Adds catchments (or ditch parts) within the buffered footprint.

        ``ids`` and ``parts`` are updated in place.

        Returns:
            Catchment IDs added and part IDs added.
        """
        self._load_graph()
        use_parts = self._use_parts()
        info = self._parts()

        # Watershed members by HUC12 (all, for footprint context) and the
        # HUC12s to check (walked ones, not those taken whole).
        by_context: dict[str, list[str]] = defaultdict(list)
        for cid in ids:
            by_context[self._huc_of.get(cid)].append(cid)
        part_by_context: dict[str, list[str]] = defaultdict(list)
        for pid in parts:
            part_by_context[info[pid]["huc12"]].append(pid)
        walked = {h for h in set(by_context) | set(part_by_context)
                  if h and h not in whole}
        # Check walked HUC12s and their WBD neighbors (not taken whole): a
        # canal can be assigned to a neighboring HUC12 yet lie inside the
        # watershed.
        check = set(walked)
        for huc in walked:
            check |= self._huc_neighborhood(huc, 1)
        check -= whole

        sinks = ",".join("?" * len(SINK_STATUSES))
        canal_only = (" AND behind_artificial = 1"
                      if "behind_artificial" in self._columns("catchments")
                      else "")
        added: list[str] = []
        added_parts: list[str] = []

        for huc in sorted(h for h in check if h):
            # Canal catchments only (behind_artificial): natural catchments
            # near the edge belong to their own networks and are never
            # added by geometry.
            candidates = [r[0] for r in self.db.execute(
                "SELECT catchment_id FROM catchments WHERE huc12 = ? "
                f"AND COALESCE(routing_status, '') NOT IN ({sinks})"
                f"{canal_only}",
                [huc, *SINK_STATUSES],
            ) if r[0] not in ids]
            part_candidates: list[str] = []
            if use_parts:
                cracked = self._parts_by_parent
                part_candidates = [pid for c in candidates
                                   for pid in cracked.get(c, ())
                                   if pid not in parts]
                candidates = [c for c in candidates if c not in cracked]
            if not candidates and not part_candidates:
                continue

            # Footprint from the watershed in this HUC12 and nearby HUC12s
            # (within ``fill_context_steps`` WBD links), so a canal enclosed
            # with help from neighboring HUC12s is still caught.
            context = self._huc_neighborhood(huc,
                                             self.config.fill_context_steps)
            stored = (self._huc_outlines(sorted(context & whole))
                      if self._has_outlines() else {})
            members = self._shapes(
                [c for h in context if h not in stored
                 for c in by_context.get(h, ())])
            member_parts = self._part_shapes(
                [p for h in context for p in part_by_context.get(h, ())])
            outline = shapely.union_all(
                list(stored.values())
                + list(members.geometry.values)
                + list(member_parts.geometry.values))
            filled = shapely.union_all([
                Polygon(poly.exterior)
                for poly in getattr(outline, "geoms", [outline])])
            footprint = filled.buffer(self.config.fill_buffer_m)
            shapely.prepare(footprint)

            for shapes, key, target in (
                (self._shapes(candidates), "catchment_id", added),
                (self._part_shapes(part_candidates), "part_id", added_parts),
            ):
                if shapes.empty:
                    continue
                shapes = shapes[shapely.intersects(footprint,
                                                   shapes.geometry.values)]
                if shapes.empty:
                    continue
                if self.config.fill_min_inside >= 1.0:
                    keep = shapely.covers(footprint, shapes.geometry.values)
                else:
                    inside = shapely.area(shapely.intersection(
                        footprint, shapes.geometry.values))
                    keep = (inside / shapes.geometry.area.to_numpy()
                            >= self.config.fill_min_inside)
                target.extend(shapes.loc[keep, key])

        ids.update(added)
        parts.update(added_parts)
        return added, added_parts

    # ------------------------------------------------------------------
    # Ditch parts
    # ------------------------------------------------------------------

    def _use_parts(self) -> bool:
        """True when parts are enabled and the database has them."""
        return self.config.use_ditch_parts and bool(self._parts())

    def _parts(self) -> dict[str, dict[str, Any]]:
        """part_id -> parent, huc12, status, area (loaded once)."""
        if hasattr(self, "_part_info"):
            return self._part_info
        self._part_info: dict[str, dict[str, Any]] = {}
        self._parts_by_parent: dict[str, list[str]] = defaultdict(list)
        if not self._has_table("ditch_parts"):
            return self._part_info
        for pid, parent, huc, status, area in self.db.execute(
            "SELECT part_id, parent_catchment_id, huc12, routing_status, "
            "part_area_km2 FROM ditch_parts"
        ):
            self._part_info[pid] = {"parent": parent, "huc12": huc,
                                    "status": status, "area": area}
            self._parts_by_parent[parent].append(pid)
        return self._part_info

    def _part_area(self, part_ids: set[str]) -> float:
        """Sums ditch-part area."""
        info = self._parts()
        return float(sum(info[p]["area"] for p in part_ids if p in info))

    def _part_shapes(self, part_ids: list[str]) -> gpd.GeoDataFrame:
        """Reads ditch-part polygons from the database."""
        frames = []
        for start in range(0, len(part_ids), 900):
            chunk = part_ids[start:start + 900]
            marks = ",".join("?" * len(chunk))
            frames.append(pd.read_sql_query(
                "SELECT part_id, wkb FROM ditch_part_geometry "
                f"WHERE part_id IN ({marks})", self.db, params=chunk,
            ))
        table = (pd.concat(frames, ignore_index=True) if frames
                 else pd.DataFrame({"part_id": [], "wkb": []}))
        return gpd.GeoDataFrame(
            table[["part_id"]],
            geometry=gpd.GeoSeries.from_wkb(table["wkb"]),
            crs=self._crs(),
        )

    def _rows_for(self, column: str, ids: list[str]) -> list[tuple]:
        """Returns one column for catchment IDs (chunked IN queries)."""
        rows: list[tuple] = []
        for start in range(0, len(ids), 900):
            chunk = ids[start:start + 900]
            marks = ",".join("?" * len(chunk))
            rows.extend(self.db.execute(
                f"SELECT {column} FROM catchments "
                f"WHERE catchment_id IN ({marks})", chunk,
            ))
        return rows

    def _huc_neighborhood(self, huc: str, steps: int) -> set[str]:
        """HUC12s within ``steps`` WBD links of ``huc``, either direction."""
        found = {huc}
        frontier = {huc}
        for _ in range(steps):
            nxt: set[str] = set()
            for h in frontier:
                nxt |= self._wbd_upstream.get(h, set())
                if self._huc_to.get(h):
                    nxt.add(self._huc_to[h])
            frontier = nxt - found
            found |= frontier
        return found

    def _skip(self, catchment_id: str) -> bool:
        """True if a catchment drains through a ditch and is excluded."""
        return self.config.exclude_artificial and self._behind.get(
            catchment_id, False
        )

    def _by_interval(self, starts: list[str]) -> set[str]:
        """Upstream set from the precomputed DFS interval."""
        ids: set[str] = set(starts)
        natural_only = (" AND behind_artificial = 0"
                        if self.config.exclude_artificial else "")
        for start in starts:
            pre, post = self.db.execute(
                "SELECT dfs_pre, dfs_post FROM catchments "
                "WHERE catchment_id = ?", (start,)
            ).fetchone()
            ids.update(r[0] for r in self.db.execute(
                "SELECT catchment_id FROM catchments "
                f"WHERE dfs_pre BETWEEN ? AND ?{natural_only}", (pre, post)
            ))
        return ids

    def _by_catchment(self, starts: list[str]) -> set[str]:
        """Upstream set by walking to_catchment_id one catchment at a time."""
        ids: set[str] = set()
        queue = deque(starts)
        while queue:
            node = queue.popleft()
            if node in ids:
                continue
            ids.add(node)
            queue.extend(u for u in self._upstream[node] if not self._skip(u))
        return ids

    def _by_huc12(self, starts: list[str]) -> tuple[set[str], list[str]]:
        """Approximate upstream set that trusts HUC12 boundaries.

        One queue of catchments to walk. Taking a HUC12 whole also queues
        every catchment outside the whole HUC12s that drains into one of its
        catchments, so drainage that leaves a HUC12 through a neighbor taken
        whole and comes back is still walked.
        """
        ids: set[str] = set()
        whole: set[str] = set()
        queue: deque[str] = deque()
        homes = {self._huc_of[s] for s in starts}

        def take_hucs(first: str) -> None:
            stack = [first]
            taken: list[str] = []
            while stack:
                huc = stack.pop()
                if huc in whole:
                    continue
                whole.add(huc)
                taken.append(huc)
                ids.update(self._whole_members.get(huc, ()))
                # Never pull a starting HUC12 in through the graph (a WBD
                # link looping back); it is walked catchment by catchment.
                stack.extend(h for h in self._huc_graph_upstream.get(huc, ())
                             if h not in homes)
            # Catchments outside the whole HUC12s that drain into them.
            for huc in taken:
                for member in self._whole_members.get(huc, ()):
                    for up in self._upstream.get(member, ()):
                        if (self._huc_of.get(up) not in whole
                                and up not in ids and not self._skip(up)):
                            queue.append(up)

        for start in starts:
            home = self._huc_of[start]
            if self._main_outlet.get(home) == start and home not in whole:
                homes.discard(home)
                take_hucs(home)  # selected catchment is the outlet
                ids.add(start)
            else:
                queue.append(start)

        while queue:
            node = queue.popleft()
            if node in ids:
                continue
            ids.add(node)
            node_huc = self._huc_of[node]
            for up in self._upstream.get(node, ()):
                if self._skip(up) or up in ids:
                    continue
                up_huc = self._huc_of[up]
                if up_huc in whole:
                    continue  # its HUC12 is already in, whole
                if up_huc == node_huc:
                    queue.append(up)
                elif (up_huc not in homes
                      and self._main_outlet.get(up_huc) == up
                      and up_huc in self._huc_graph_upstream.get(node_huc, ())):
                    take_hucs(up_huc)  # reached its main outlet
                else:
                    queue.append(up)  # side crossing: walk it

        return ids, sorted(whole)

    def _by_huc12_exact(
        self,
        starts: list[str],
    ) -> tuple[set[str], list[str]]:
        """Exact upstream set using catchments locally and whole clean
        HUC12s (non-clean HUC12s are walked catchment by catchment)."""
        ids: set[str] = set()
        whole: set[str] = set()
        queue: deque[str] = deque()

        def take_huc(huc: str) -> None:
            stack = [huc]
            while stack:
                current = stack.pop()
                if current in whole:
                    continue
                whole.add(current)
                ids.update(self._whole_members.get(current, ()))
                for upstream_huc, from_catchment in self._huc_upstream[current]:
                    if self._skip(from_catchment):
                        continue
                    if self._clean.get(upstream_huc, False):
                        stack.append(upstream_huc)
                    else:
                        queue.append(from_catchment)

        for start in starts:
            huc = self._huc_of[start]
            if self._clean.get(huc) and self._outlet_of.get(huc) == start:
                take_huc(huc)  # selected catchment is a clean HUC12 outlet
            else:
                queue.append(start)

        while queue:
            node = queue.popleft()
            if node in ids:
                continue
            ids.add(node)
            node_huc = self._huc_of[node]
            for up in self._upstream[node]:
                if self._skip(up):
                    continue
                up_huc = self._huc_of[up]
                if up_huc != node_huc and self._clean.get(up_huc, False):
                    take_huc(up_huc)  # up is that HUC12's single outlet
                else:
                    queue.append(up)

        return ids, sorted(whole)

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load_graph(self) -> None:
        """Loads adjacency and HUC12 structures into memory (once)."""
        if self._graph_loaded:
            return

        columns = {r[1] for r in self.db.execute(
            "PRAGMA table_info(catchments)")}
        if self.config.exclude_artificial and "behind_artificial" not in columns:
            raise ValueError(
                "The database has no behind_artificial field; rebuild it "
                "with the current Build_Database.py."
            )
        extra = ", behind_artificial" if "behind_artificial" in columns else ""
        rows = pd.read_sql_query(
            "SELECT catchment_id, to_catchment_id, huc12, is_huc12_outlet, "
            f"upstream_area_km2, area_km2{extra} FROM catchments",
            self.db,
        )
        outlets = rows[rows["is_huc12_outlet"].astype(bool)]
        self._main_outlet = (
            outlets.sort_values("upstream_area_km2")
            .groupby("huc12")["catchment_id"].last().to_dict()
        )
        self._huc_of = dict(zip(rows["catchment_id"], rows["huc12"]))
        self._area_of = dict(zip(rows["catchment_id"], rows["area_km2"]))
        self._is_outlet = dict(zip(rows["catchment_id"],
                                   rows["is_huc12_outlet"].astype(bool)))
        self._behind = (
            dict(zip(rows["catchment_id"],
                     rows["behind_artificial"].astype(bool)))
            if extra else {}
        )
        self._upstream: dict[str, list[str]] = defaultdict(list)
        for cid, to in zip(rows["catchment_id"], rows["to_catchment_id"]):
            if isinstance(to, str) and to:
                self._upstream[to].append(cid)

        # Catchments taken when a HUC12 is taken whole.
        excluded = (self.config.exclude_artificial and extra
                    and not self.config.whole_huc12_includes_ditches)
        members = (rows[~rows["behind_artificial"].astype(bool)]
                   if excluded else rows)
        self._whole_members: dict[str, list[str]] = (
            members.groupby("huc12")["catchment_id"].apply(list).to_dict()
        )

        huc_columns = {r[1] for r in self.db.execute(
            "PRAGMA table_info(huc12)")}
        wbd = ", wbd_tohuc" if "wbd_tohuc" in huc_columns else ""
        hucs = pd.read_sql_query(
            f"SELECT huc12, clean, outlet_catchment_ids{wbd} FROM huc12",
            self.db,
        )
        self._clean = {h: bool(c) for h, c in zip(hucs["huc12"],
                                                   hucs["clean"])}
        self._outlet_of = {
            h: o for h, o, c in zip(hucs["huc12"],
                                    hucs["outlet_catchment_ids"],
                                    hucs["clean"]) if c
        }

        links = pd.read_sql_query(
            "SELECT huc12, to_huc12, from_catchment_id FROM huc12_links",
            self.db,
        )
        self._huc_upstream: dict[str, list[tuple[str, str]]] = (
            defaultdict(list)
        )
        for huc, to_huc, from_c in zip(links["huc12"], links["to_huc12"],
                                       links["from_catchment_id"]):
            self._huc_upstream[to_huc].append((huc, from_c))

        # HUC12 graph for the approximate huc12 method.
        self._huc_graph_upstream: dict[str, set[str]] = defaultdict(set)
        if self.config.huc12_graph == "wbd":
            if not wbd:
                raise ValueError(
                    "The database has no wbd_tohuc field; rebuild it, or set "
                    "huc12_graph='catchment'."
                )
            known = set(hucs["huc12"])
            for huc, to_huc in zip(hucs["huc12"], hucs["wbd_tohuc"]):
                if isinstance(to_huc, str) and to_huc in known:
                    self._huc_graph_upstream[to_huc].add(huc)
        else:
            for huc, to_huc in zip(links["huc12"], links["to_huc12"]):
                self._huc_graph_upstream[to_huc].add(huc)

        # WBD neighbors for the canal-fill footprint (catchment-derived
        # links when the database has no WBD ToHUC).
        self._wbd_upstream: dict[str, set[str]] = defaultdict(set)
        self._huc_to: dict[str, str] = {}
        pairs = (zip(hucs["huc12"], hucs["wbd_tohuc"]) if wbd
                 else zip(links["huc12"], links["to_huc12"]))
        known = set(hucs["huc12"])
        for huc, to_huc in pairs:
            if isinstance(to_huc, str) and to_huc in known and to_huc != huc:
                self._wbd_upstream[to_huc].add(huc)
                self._huc_to.setdefault(huc, to_huc)

        self._graph_loaded = True

    def _area(self, ids: set[str]) -> float:
        """Sums catchment area for a set of IDs."""
        if not ids:
            return 0.0
        if hasattr(self, "_area_of"):
            return float(sum(self._area_of.get(i, 0.0) for i in ids))
        self._area_of = dict(self.db.execute(
            "SELECT catchment_id, area_km2 FROM catchments"
        ).fetchall())
        return float(sum(self._area_of[i] for i in ids))

    def _has_outlines(self) -> bool:
        """True if the database stores per-HUC12 outlines."""
        if not hasattr(self, "_outlines_available"):
            self._outlines_available = self._has_table("huc12_outline")
            self._outline_cache: dict[str, Any] = {}
        return self._outlines_available

    def _huc_outlines(self, hucs: list[str]) -> dict[str, Any]:
        """Stored HUC12 outlines (cached after first read)."""
        if not hucs or not self._has_outlines():
            return {}
        missing = [h for h in hucs if h not in self._outline_cache]
        for chunk in _chunks(missing):
            for huc, wkb in self.db.execute(
                "SELECT huc12, wkb FROM huc12_outline WHERE huc12 IN "
                f"({','.join('?' * len(chunk))})", chunk,
            ):
                self._outline_cache[huc] = shapely.from_wkb(wkb)
        return {h: self._outline_cache[h] for h in hucs
                if h in self._outline_cache}

    def _columns(self, table: str) -> set[str]:
        """Returns a table's column names."""
        return {r[1] for r in self.db.execute(f"PRAGMA table_info({table})")}

    def _has_table(self, name: str) -> bool:
        """Returns True if the database has a table."""
        return self.db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
            (name,),
        ).fetchone() is not None

    def _crs(self) -> str:
        """Returns the geometry CRS recorded in the database metadata."""
        row = self.db.execute(
            "SELECT value FROM metadata WHERE key = 'crs'"
        ).fetchone()
        return json.loads(row[0]) if row else "EPSG:5070"


def _chunks(ids: list[str], size: int = 900):
    """Yields ID chunks under SQLite's query-parameter limit."""
    for start in range(0, len(ids), size):
        yield ids[start:start + size]


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Example: watershed above a flowline, written as GeoJSON."""
    db_dir = Path(
        r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
        r"\PRMS_Gallatin\MIHMS_routing\database"
    )
    finder = WatershedFinder(WatershedConfig(
        db_dir,
        "domain.sqlite",
        whole_huc12_includes_ditches=True,  # whole HUC12s: no canal holes
        add_trace_contributors=True,  # catchments crossed by traces
        chain_trace_contributors=False,  # contributors of contributors (don't use this, like ever)
        trace_contributors_exclude_ditches=True,  # skip ditch contributors
        fill_canals=True,       # geometry check on/off
        fill_buffer_m=100.0,     # outward buffer on the footprint
        fill_min_inside=0.45,    # share of a candidate inside the footprint
        fill_context_steps=2,   # WBD links of context for the footprint
        use_ditch_parts=True,   # cracked ditch parts instead of whole ditches
    ))

    flowline_id = "23002900056225"  # replace with a source_id from the map
    shed = finder.watershed(flowline_id)          # configured method (huc12)
    print(shed.summary())

    # Compare against the exact result:
    # print(finder.watershed(flowline_id, method="interval").summary())

    # Watershed as GeoJSON (WGS84): one dissolved outline, or set
    # dissolve=False for one feature per catchment.
    path = finder.write_geojson(shed, db_dir, "test.geojson", dissolve=False)
    print(f"Wrote {path}")

    finder.close()


if __name__ == "__main__":
    main()