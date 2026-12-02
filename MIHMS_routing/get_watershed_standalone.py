r"""Get the upstream watershed of a flowline from the domain database.

Standalone: needs only the SQLite database built by Build_Database.py and
the packages geopandas, pandas, shapely (and pyproj through geopandas). It
does not import the domain builder's utils module.

Given a flowline (``source_id`` or ``segment_id`` from model_segments), the
watershed is assembled in three steps:

    1. HUC12 walk. Walk catchments upstream through ``to_catchment_id``.
       When the walk reaches the main outlet catchment (largest upstream
       area) of an upstream HUC12 that WBD ToHUC says flows into the
       current HUC12, take that HUC12 whole, plus every HUC12 upstream of
       it. Other crossings (minor catchments, or ones draining across the
       side of a HUC12 where WBD and NHD disagree) are walked catchment by
       catchment. If the selected catchment is its HUC12's main outlet, its
       whole HUC12 is taken at once. Catchments outside the whole HUC12s
       that drain into them are still walked, so drainage that leaves a
       HUC12 through a neighbor and comes back is not lost. Approximate where WBD boundaries and
       catchment drainage disagree.

       With ``exclude_artificial`` (default), catchments whose water reaches
       the network through a ditch (``behind_artificial`` in the database)
       are left out of the catchment-by-catchment walk, and it does not
       continue upstream of them. HUC12s taken whole include every
       catchment in them, canals included (``whole_huc12_includes_ditches``,
       default on), so trusting a HUC12 boundary leaves no canal holes.
       Ditch catchments that are fully terrain cracked are the exception:
       they enter piece by piece through cracked routing (step 3), so only
       the pieces that drain into the watershed are included, wherever
       they sit.

    2. Trace contributors (``add_trace_contributors``). When the refactor
       step reconnected a natural reach across canals, it recorded the
       catchments (and cracked ditch parts) the trace passed through on the
       receiving catchment. For receivers in the watershed, those are
       added. Sinks are never added; with
       ``trace_contributors_exclude_ditches`` neither are whole ditch
       catchments (ditch parts always are). With
       ``trace_contributor_upstream="divergence"`` (default), divergence
       (braid) catchments routing into a contributor are added too,
       following only divergence catchments upstream.

    3. Cracked routing (``use_cracked_routing``). Terrain-cracked ditch
       pieces record the first non-ditch catchment their cells drain to
       (``cracked_to_catchment_id``, from the refactor step). Every piece
       whose receiver is in the watershed is added (not sinks, and not if
       its parent is already in whole). A table lookup, no geometry. It
       runs again after the canal fill, for pieces draining into catchments
       the fill added.

    4. Canal fill (``fill_canals``). For each HUC12 walked catchment by
       catchment, and its WBD neighbors not taken whole, the footprint is
       the outline of the watershed's catchments and parts in that HUC12
       and HUC12s within ``fill_context_steps`` WBD links (default 2),
       holes filled, buffered outward by
       ``fill_buffer_m`` (default 100 m). Only canal catchments are
       candidates (``behind_artificial``: ditch catchments and catchments
       whose water reaches the network through a ditch); natural catchments
       belong to their own networks and are never added by geometry. A
       non-sink candidate in that HUC12 with at least ``fill_min_inside``
       (default 0.45) of its area inside the footprint is added; with ditch
       parts in use, ditch catchments are tested part by part. By default
       only the selected flowline's HUC12 is checked (``fill_scope``), and
       pieces with cracked routing are skipped
       (``fill_respects_cracked_routing``); the terrain already placed them. One pass, so the boundary
       cannot creep outward. HUC12s taken whole are not checked.

Speed: when the database has the ``huc12_outline`` table (each HUC12's
dissolved catchment outline, from Build_Database.py), HUC12s taken whole use
their stored outline in the watershed outline and the canal-fill footprint,
so only the walked catchments are dissolved at query time. With the
``huc12_closure_outline`` table (each HUC12's dissolved upstream outline),
the whole-HUC12 part of a large watershed is a few stored polygons. Without
these tables, catchments are dissolved as before.

Ditch parts (``use_ditch_parts``): when the database has the ``ditch_parts``
table (cracked ditch catchments, one row per polygon part), steps 2 and 3
use parts instead of whole ditch catchments, and step 3 adds
them by cracked routing. Parts count in the area and
appear in the GeoJSON with their parent's ID; a part is skipped if its
parent is already in the watershed whole.

A segment without its own catchment (a short connector inside another
catchment) is resolved to the catchments of the segments directly upstream
of it, or, for a headwater connector with nothing upstream, to the
catchment it lies inside.

Typical use:

    finder = WatershedFinder(WatershedConfig(db_dir, "domain.sqlite"))
    shed = finder.watershed("23002900012345")            # by source_id
    shed = finder.watershed(812, id_field="segment_id")  # by segment_id
    print(shed.summary())
    finder.write_geojson(shed, out_dir, "watershed.geojson")  # WGS84 file
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _configure_proj() -> None:
    """Points PROJ at the conda environment's database, if present.

    Conda installs on Windows often fail to find proj.db unless PROJ_LIB
    and PROJ_DATA are set before pyproj loads. Does nothing if the conda
    PROJ folder is not found, so other environments are unaffected.
    """
    for folder in (
        Path(sys.prefix) / "Library" / "share" / "proj",  # conda, Windows
        Path(sys.prefix) / "share" / "proj",              # conda, Unix
    ):
        if (folder / "proj.db").exists():
            os.environ["PROJ_LIB"] = str(folder)
            os.environ["PROJ_DATA"] = str(folder)
            try:
                import pyproj

                pyproj.datadir.set_data_dir(str(folder))
            except ImportError:
                pass
            return


_configure_proj()

import geopandas as gpd  # noqa: E402  (after PROJ setup)
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from shapely.geometry import Polygon  # noqa: E402

# routing_status values treated as sinks: never added to a watershed by the
# trace-contributor or canal-fill steps.
SINK_STATUSES = ("sink_retained", "routed_to_sink")


# =============================================================================
# Configuration and result
# =============================================================================


class WatershedConfig:
    """Stores watershed-query settings.

    Args:
        db_dir: Folder containing the database.
        db_name: SQLite database file name.
        exclude_artificial: Leave out catchments that drain through a
            ditch during the catchment-by-catchment walk, and do not walk
            upstream of them.
        whole_huc12_includes_ditches: HUC12s taken whole include all their
            catchments, ditch drainage included. False applies
            ``exclude_artificial`` inside whole HUC12s too (leaves holes).
        use_cracked_routing: Add terrain-cracked ditch pieces whose
            cracked routing (``cracked_to_catchment_id``) drains into the
            watershed. Ignored if the database has no cracked routing.
        use_ditch_parts: Use cracked ditch parts (``ditch_parts`` table) in
            place of whole ditch catchments for trace contributors and the
            canal fill. Ignored if the database has no parts.
        add_trace_contributors: Add the catchments (and ditch parts)
            recorded as passed through by reconnection traces ending at
            receivers in the watershed, unless they are sinks.
        trace_contributor_upstream: ``divergence`` (default) also adds the
            divergence (braid) catchments that route into a trace
            contributor, following only divergence catchments upstream;
            ``none`` adds contributors alone. A full upstream walk is not
            offered: from a main-stem catchment it would pull in whole
            basins.
        trace_contributors_exclude_ditches: Skip trace contributors that are
            whole ditch catchments. Ditch parts are always added.
        fill_canals: Run the canal-fill geometry check. False skips it.
        fill_buffer_m: Outward buffer applied to the footprint.
        fill_min_inside: Share of a candidate's area that must lie within
            the footprint for it to be added (1.0 = completely within;
            default 0.45).
        fill_scope: Which HUC12s the canal fill checks: ``home`` (default,
            the selected flowline's HUC12 only, which is fast) or
            ``walked`` (every HUC12 walked catchment by catchment, plus
            their WBD neighbors not taken whole).
        fill_respects_cracked_routing: Skip ditch pieces that have cracked
            routing; the terrain trace already decided where they drain, so
            the fill only handles canal features it could not place.
        fill_context_steps: WBD links around each checked HUC12 whose
            watershed catchments form the footprint (2 catches holes
            enclosed with help from neighbors of neighbors).
    """

    def __init__(
        self,
        db_dir: str | Path,
        db_name: str = "domain.sqlite",
        exclude_artificial: bool = True,
        whole_huc12_includes_ditches: bool = True,
        use_ditch_parts: bool = True,
        use_cracked_routing: bool = True,
        add_trace_contributors: bool = True,
        trace_contributor_upstream: str = "divergence",
        trace_contributors_exclude_ditches: bool = True,
        fill_canals: bool = True,
        fill_buffer_m: float = 150.0,
        fill_min_inside: float = 0.45,
        fill_context_steps: int = 2,
        fill_scope: str = "home",
        fill_respects_cracked_routing: bool = True,
    ) -> None:
        """Initializes and validates query settings."""
        self.db_dir = Path(db_dir)
        self.db_name = str(db_name)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Database not found: {self.db_path}. Run Build_Database.py."
            )
        self.exclude_artificial = bool(exclude_artificial)
        self.whole_huc12_includes_ditches = bool(whole_huc12_includes_ditches)
        self.use_ditch_parts = bool(use_ditch_parts)
        self.use_cracked_routing = bool(use_cracked_routing)
        self.add_trace_contributors = bool(add_trace_contributors)
        self.trace_contributor_upstream = str(
            trace_contributor_upstream).lower()
        if self.trace_contributor_upstream not in ("divergence", "none"):
            raise ValueError(
                "trace_contributor_upstream must be 'divergence' or 'none'.")
        self.trace_contributors_exclude_ditches = bool(
            trace_contributors_exclude_ditches)
        self.fill_canals = bool(fill_canals)
        self.fill_buffer_m = float(fill_buffer_m)
        self.fill_min_inside = float(fill_min_inside)
        self.fill_context_steps = int(fill_context_steps)
        self.fill_scope = str(fill_scope).lower()
        if self.fill_scope not in ("home", "walked"):
            raise ValueError("fill_scope must be 'home' or 'walked'.")
        self.fill_respects_cracked_routing = bool(
            fill_respects_cracked_routing)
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
    seconds: float
    whole_huc12s: list[str] = field(default_factory=list)
    excluded_artificial: bool = True
    part_ids: list[str] = field(default_factory=list)
    part_area_km2: float = 0.0
    trace_contributor_ids: list[str] = field(default_factory=list)
    trace_contributor_part_ids: list[str] = field(default_factory=list)
    trace_contributor_area_km2: float = 0.0
    cracked_routing_part_ids: list[str] = field(default_factory=list)
    cracked_routing_area_km2: float = 0.0
    filled_canal_ids: list[str] = field(default_factory=list)
    filled_part_ids: list[str] = field(default_factory=list)
    filled_canal_area_km2: float = 0.0

    def summary(self) -> dict[str, Any]:
        """Returns a short JSON-compatible summary."""
        return {
            "flowline_id": self.flowline_id,
            "catchments": len(self.catchment_ids),
            "area_km2": round(self.area_km2, 3),
            "whole_huc12s": len(self.whole_huc12s),
            "excluded_artificial": self.excluded_artificial,
            "ditch_parts": len(self.part_ids),
            "ditch_part_area_km2": round(self.part_area_km2, 3),
            "trace_contributors": len(self.trace_contributor_ids),
            "trace_contributor_parts": len(self.trace_contributor_part_ids),
            "trace_contributor_area_km2": round(
                self.trace_contributor_area_km2, 3),
            "cracked_routing_parts": len(self.cracked_routing_part_ids),
            "cracked_routing_area_km2": round(
                self.cracked_routing_area_km2, 3),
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
        """Opens the database. Lookup tables load on first use."""
        self.config = config
        self.db = sqlite3.connect(config.db_path, check_same_thread=False)
        self._graph_loaded = False
        self._lookups_loaded = False
        self._parts_loaded = False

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
    ) -> Watershed:
        """Returns the watershed upstream of a flowline (inclusive).

        Args:
            flowline_id: The flowline's ``source_id`` or ``segment_id``.
            id_field: ``source_id`` or ``segment_id``.
        """
        t0 = time.perf_counter()
        self._load_graph()
        starts = self.start_catchments(flowline_id, id_field)

        # 1. HUC12 walk.
        ids, whole = self._walk(starts)

        # 2. Trace contributors (before the fill: they can expand the
        #    boundary a canal must lie within).
        parts: set[str] = set()
        contributors: list[str] = []
        contributor_parts: list[str] = []
        if self.config.add_trace_contributors:
            contributors, contributor_parts = self._add_trace_contributors(
                ids, parts)

        # 3. Canal fill.
        # Cracked routing: pieces draining into the watershed (after
        # contributors, which can add receivers; before the fill, so it
        # sees the expanded boundary).
        cracked = self._add_cracked_routing(ids, parts)

        filled: list[str] = []
        filled_parts: list[str] = []
        if self.config.fill_canals:
            filled, filled_parts = self._fill_canals(
                ids, set(whole), parts,
                homes={self._huc_of.get(c) for c in starts})

            # Second cracked-routing pass: the fill can add catchments that
            # are themselves cracked receivers (for example canal-fed or
            # orphan catchments); add the pieces that drain into them.
            # Terrain-based, so the boundary does not creep.
            cracked += self._add_cracked_routing(ids, parts)

        # A part is redundant if its parent is in the watershed whole.
        info = self._parts()
        parts = {p for p in parts if info[p]["parent"] not in ids}
        contributor_parts = [p for p in contributor_parts if p in parts]
        cracked = [p for p in cracked if p in parts]
        filled_parts = [p for p in filled_parts if p in parts]

        return Watershed(
            flowline_id=str(flowline_id),
            start_catchment_ids=starts,
            catchment_ids=sorted(ids),
            area_km2=self._area(ids) + self._part_area(parts),
            seconds=time.perf_counter() - t0,
            whole_huc12s=sorted(whole),
            excluded_artificial=self.config.exclude_artificial,
            part_ids=sorted(parts),
            part_area_km2=self._part_area(parts),
            trace_contributor_ids=sorted(contributors),
            trace_contributor_part_ids=sorted(contributor_parts),
            trace_contributor_area_km2=(
                self._area(set(contributors))
                + self._part_area(set(contributor_parts))),
            cracked_routing_part_ids=sorted(cracked),
            cracked_routing_area_km2=self._part_area(set(cracked)),
            filled_canal_ids=sorted(filled),
            filled_part_ids=sorted(filled_parts),
            filled_canal_area_km2=(
                self._area(set(filled)) + self._part_area(set(filled_parts))),
        )

    def start_catchments(
        self,
        flowline_id: str | int,
        id_field: str = "source_id",
    ) -> list[str]:
        """Returns the catchment(s) a flowline routes from.

        A segment's own catchment; for a segment without one, the catchments
        of the nearest upstream segments that have one; for a headwater
        connector, the catchment it lies inside.
        """
        if id_field not in ("source_id", "segment_id"):
            raise ValueError("id_field must be 'source_id' or 'segment_id'.")

        value = (str(flowline_id) if id_field == "source_id"
                 else int(flowline_id))
        row = self.db.execute(
            f"SELECT segment_id, catchment_id FROM segments "
            f"WHERE {id_field} = ?", (value,)
        ).fetchone()

        if row is None:
            # Not a segment (for example a removed ditch): use the catchment
            # of that flowline directly.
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
        """Returns the dissolved watershed outline.

        Whole HUC12s use stored outlines when the database has them.
        """
        self._load_graph()
        whole = set(shed.whole_huc12s) if self._has_outlines() else set()
        pieces = self._whole_huc_pieces(whole)
        rest = [c for c in shed.catchment_ids
                if self._huc_of.get(c) not in whole]
        pieces += list(self._shapes(rest).geometry.values)
        # Pieces draining into a whole HUC12 are already in its stored
        # outline (folded in at build time); draw only the others.
        info = self._parts()
        folded = self._outlines_fold_pieces()
        drawn = [p for p in shed.part_ids
                 if not (folded and info[p].get("to")
                         and info[p]["parent"] in self._cracked_parents
                         and self._huc_of.get(info[p]["to"]) in whole)]
        pieces += list(self._part_shapes(drawn).geometry.values)
        outline = shapely.union_all(pieces)
        return gpd.GeoDataFrame(
            [{"flowline_id": shed.flowline_id,
              "catchments": len(shed.catchment_ids),
              "area_km2": shed.area_km2,
              "ditch_parts": len(shed.part_ids),
              "trace_contributors": len(shed.trace_contributor_ids),
              "trace_contributor_parts": len(shed.trace_contributor_part_ids),
              "trace_contributor_area_km2": shed.trace_contributor_area_km2,
              "cracked_routing_parts": len(shed.cracked_routing_part_ids),
              "cracked_routing_area_km2": shed.cracked_routing_area_km2,
              "filled_canals": len(shed.filled_canal_ids),
              "filled_parts": len(shed.filled_part_ids),
              "filled_canal_area_km2": shed.filled_canal_area_km2}],
            geometry=[outline], crs=self._crs(),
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

        Args:
            shed: Result of :meth:`watershed`.
            folder: Output folder (created if missing).
            file_name: Output file name, for example ``"watershed.geojson"``.
            dissolve: One outline feature (True) or one feature per
                catchment (False). Per-catchment output flags trace
                contributors (``trace_contributor`` = 1), cracked routing
                (``cracked_routing`` = 1), and canal fills
                (``filled_canal`` = 1); ditch parts have ``is_part`` = 1
                and ``parent_catchment_id``.
            fields: Database fields added to each feature when ``dissolve``
                is False (ditch parts take their parent's values).

        Returns:
            Path of the written file.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name

        if dissolve:
            features = self.watershed_polygon(shed)
        else:
            features = self.watershed_catchments(shed)
            if fields:
                table = self._catchment_rows(shed.catchment_ids)
                if shed.part_ids:
                    info = self._parts()
                    parents = self._catchment_rows(
                        sorted({info[p]["parent"] for p in shed.part_ids})
                    ).set_index("catchment_id")
                    part_rows = parents.loc[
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
            features["cracked_routing"] = features["catchment_id"].isin(
                set(shed.cracked_routing_part_ids)).astype(int)
            features["filled_canal"] = features["catchment_id"].isin(
                set(shed.filled_canal_ids)
                | set(shed.filled_part_ids)).astype(int)
            features["flowline_id"] = shed.flowline_id

        features.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")
        return path

    def attributes(self, shed: Watershed) -> pd.DataFrame:
        """Returns the database rows for the watershed's catchments."""
        return self._catchment_rows(shed.catchment_ids)

    # ------------------------------------------------------------------
    # Step 1: HUC12 walk
    # ------------------------------------------------------------------

    def _walk(self, starts: list[str]) -> tuple[set[str], list[str]]:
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
                stack.extend(h for h in self._huc_upstream.get(huc, ())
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
                      and up_huc in self._huc_upstream.get(node_huc, ())):
                    take_hucs(up_huc)  # reached its main outlet
                else:
                    queue.append(up)  # side crossing: walk it

        return ids, sorted(whole)

    def _huc_neighborhood(self, huc: str, steps: int) -> set[str]:
        """HUC12s within ``steps`` WBD links of ``huc``, either direction."""
        found = {huc}
        frontier = {huc}
        for _ in range(steps):
            nxt: set[str] = set()
            for h in frontier:
                nxt |= self._huc_upstream.get(h, set())
                if self._huc_to.get(h):
                    nxt.add(self._huc_to[h])
            frontier = nxt - found
            found |= frontier
        return found

    def _skip(self, catchment_id: str) -> bool:
        """True if a catchment drains through a ditch and is excluded."""
        return self.config.exclude_artificial and self._behind.get(
            catchment_id, False)

    # ------------------------------------------------------------------
    # Step 2: trace contributors
    # ------------------------------------------------------------------

    def _add_trace_contributors(
        self,
        ids: set[str],
        parts: set[str],
    ) -> tuple[list[str], list[str]]:
        """Adds trace contributors of receivers in the watershed.

        ``ids`` and ``parts`` are updated in place.

        Returns:
            Catchment IDs added and part IDs added.
        """
        self._load_lookups()
        part_receivers = self._part_receivers if self._use_parts() else {}
        info = self._parts()

        added: list[str] = []
        added_parts: list[str] = []
        for receiver in sorted(ids):
            for cid in self._receivers.get(receiver, ()):
                if cid in ids or cid in self._sink_ids:
                    continue
                if (self.config.trace_contributors_exclude_ditches
                        and cid in self._ditch_ids):
                    continue
                ids.add(cid)
                added.append(cid)
            for pid in part_receivers.get(receiver, ()):
                part = info.get(pid)
                if (part is None or pid in parts
                        or part["status"] in SINK_STATUSES):
                    continue
                parts.add(pid)
                added_parts.append(pid)
        # Divergence-only walk: braid catchments routing into a contributor
        # (directly or through other braid catchments). Stops at anything
        # that is not a divergence catchment, so it cannot pull in the basin
        # above a main-stem catchment a trace happened to cross.
        if self.config.trace_contributor_upstream == "divergence" and added:
            self._load_graph()
            queue = deque(u for c in added for u in self._upstream.get(c, ()))
            while queue:
                up = queue.popleft()
                if (up in ids or up in self._sink_ids
                        or up not in self._divergence_ids or self._skip(up)):
                    continue
                ids.add(up)
                added.append(up)
                queue.extend(self._upstream.get(up, ()))
        return added, added_parts

    # ------------------------------------------------------------------
    # Step 3: canal fill
    # ------------------------------------------------------------------

    def _add_cracked_routing(
        self,
        ids: set[str],
        parts: set[str],
    ) -> list[str]:
        """Adds ditch pieces whose cracked routing drains into the watershed.

        A terrain-cracked piece records the first non-ditch catchment its
        cells drain to (``cracked_to_catchment_id``). Every piece whose
        receiver is in the watershed is added, unless its parent is already
        in the watershed whole or it is a sink. ``parts`` is updated in
        place.

        Returns:
            Part IDs added.
        """
        if not (self.config.use_cracked_routing and self._use_parts()):
            return []
        info = self._parts()
        added: list[str] = []
        for receiver in sorted(ids):
            for pid in self._parts_by_receiver.get(receiver, ()):
                part = info[pid]
                if (pid in parts or part["parent"] in ids
                        or part["status"] in SINK_STATUSES):
                    continue
                parts.add(pid)
                added.append(pid)
        return added

    def _fill_canals(
        self,
        ids: set[str],
        whole: set[str],
        parts: set[str],
        homes: set[str] | None = None,
    ) -> tuple[list[str], list[str]]:
        """Adds catchments (or ditch parts) within the buffered footprint.

        With ``fill_scope="home"`` only the selected flowline's HUC12(s)
        are checked; with ``fill_respects_cracked_routing`` ditch pieces
        that have cracked routing are not candidates.

        ``ids`` and ``parts`` are updated in place.

        Returns:
            Catchment IDs added and part IDs added.
        """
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
        if self.config.fill_scope == "home" and homes:
            check = {h for h in homes if h} - whole
        else:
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
                part_candidates = [
                    pid for c in candidates for pid in cracked.get(c, ())
                    if pid not in parts
                    and not (self.config.fill_respects_cracked_routing
                             and info[pid].get("to"))
                ]
                candidates = [c for c in candidates if c not in cracked]
            if not candidates and not part_candidates:
                continue

            # Footprint from the watershed in this HUC12 and nearby HUC12s
            # (within ``fill_context_steps`` WBD links), so a canal enclosed
            # with help from neighboring HUC12s is still caught.
            context = self._huc_neighborhood(huc,
                                             self.config.fill_context_steps)
            candidate_shapes = self._shapes(candidates)
            candidate_parts = self._part_shapes(part_candidates)
            if candidate_shapes.empty and candidate_parts.empty:
                continue

            # Holes are filled on the full shape (exact), then the filled
            # shape is clipped to a box around the candidates, padded well
            # past the buffer, before buffering (the slow step). Within the
            # padding the footprint is identical to buffering the whole
            # shape, so results do not change.
            bounds = shapely.union_all(
                list(candidate_shapes.geometry.values)
                + list(candidate_parts.geometry.values)).bounds
            pad = max(3000.0, 10.0 * self.config.fill_buffer_m)
            window = shapely.box(bounds[0] - pad, bounds[1] - pad,
                                 bounds[2] + pad, bounds[3] + pad)

            stored = (self._huc_outlines(sorted(context & whole))
                      if self._has_outlines() else {})
            members = self._shapes(
                [c for h in context if h not in stored
                 for c in by_context.get(h, ())])
            member_parts = self._part_shapes(
                [p for h in context for p in part_by_context.get(h, ())])
            pieces = (list(stored.values())
                      + list(members.geometry.values)
                      + list(member_parts.geometry.values))
            if not pieces:
                continue
            outline = shapely.union_all(pieces)
            filled = shapely.union_all([
                Polygon(poly.exterior)
                for poly in getattr(outline, "geoms", [outline])
                if poly.geom_type == "Polygon"])
            filled = filled.intersection(window)
            if filled.is_empty:
                continue
            shapely.prepare(filled)
            reach = self.config.fill_buffer_m

            for shapes, key, target in (
                (candidate_shapes, "catchment_id", added),
                (candidate_parts, "part_id", added_parts),
            ):
                if shapes.empty:
                    continue
                geoms = shapes.geometry.values
                # A candidate only meets the footprint within ``reach`` of
                # itself, so buffer just that local part of the filled shape
                # per candidate (vectorized). Exact: same result as
                # buffering the whole shape.
                near = shapely.dwithin(filled, geoms, reach)
                if not near.any():
                    continue
                shapes = shapes[near]
                geoms = shapes.geometry.values
                local = shapely.intersection(
                    filled, shapely.buffer(geoms, reach * 1.01))
                footprints = shapely.buffer(local, reach)
                inside = shapely.area(shapely.intersection(geoms, footprints))
                share = inside / shapely.area(geoms)
                threshold = (1.0 - 1e-9 if self.config.fill_min_inside >= 1.0
                             else self.config.fill_min_inside)
                target.extend(shapes.loc[share >= threshold, key])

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
        if self._parts_loaded:
            return self._part_info
        self._part_info: dict[str, dict[str, Any]] = {}
        self._parts_by_parent: dict[str, list[str]] = defaultdict(list)
        self._parts_by_receiver: dict[str, list[str]] = defaultdict(list)
        if self._has_table("ditch_parts"):
            to = ("cracked_to_catchment_id"
                  if "cracked_to_catchment_id" in self._columns("ditch_parts")
                  else "NULL")
            for pid, parent, huc, status, area, receiver in self.db.execute(
                "SELECT part_id, parent_catchment_id, huc12, routing_status, "
                f"part_area_km2, {to} FROM ditch_parts"
            ):
                self._part_info[pid] = {"parent": parent, "huc12": huc,
                                        "status": status, "area": area,
                                        "to": receiver}
                self._parts_by_parent[parent].append(pid)
                if receiver:
                    self._parts_by_receiver[receiver].append(pid)
        self._parts_loaded = True
        return self._part_info

    def _part_area(self, part_ids: set[str]) -> float:
        """Sums ditch-part area."""
        info = self._parts()
        return float(sum(info[p]["area"] for p in part_ids if p in info))

    # ------------------------------------------------------------------
    # Database reads
    # ------------------------------------------------------------------

    def _load_graph(self) -> None:
        """Loads routing and HUC12 structures into memory (once)."""
        if self._graph_loaded:
            return

        columns = self._columns("catchments")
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
        self._main_outlet = (outlets.sort_values("upstream_area_km2")
                             .groupby("huc12")["catchment_id"].last()
                             .to_dict())
        self._huc_of = dict(zip(rows["catchment_id"], rows["huc12"]))
        self._area_of = dict(zip(rows["catchment_id"], rows["area_km2"]))
        self._behind = (dict(zip(rows["catchment_id"],
                                 rows["behind_artificial"].astype(bool)))
                        if extra else {})

        self._upstream: dict[str, list[str]] = defaultdict(list)
        for cid, to in zip(rows["catchment_id"], rows["to_catchment_id"]):
            if isinstance(to, str) and to:
                self._upstream[to].append(cid)

        # Catchments taken when a HUC12 is taken whole.
        excluded = (self.config.exclude_artificial and extra
                    and not self.config.whole_huc12_includes_ditches)
        members = (rows[~rows["behind_artificial"].astype(bool)]
                   if excluded else rows)
        # Fully terrain-cracked ditches enter piece by piece (cracked
        # routing), not whole with their HUC12.
        self._cracked_parents = self._fully_cracked_parents()
        if self._cracked_parents_active():
            members = members[
                ~members["catchment_id"].isin(self._cracked_parents)]
        self._whole_members: dict[str, list[str]] = (
            members.groupby("huc12")["catchment_id"].apply(list).to_dict())

        if "wbd_tohuc" not in self._columns("huc12"):
            raise ValueError("The database has no wbd_tohuc field; rebuild "
                             "it with the current Build_Database.py.")
        hucs = pd.read_sql_query("SELECT huc12, wbd_tohuc FROM huc12",
                                 self.db)
        known = set(hucs["huc12"])
        self._huc_upstream: dict[str, set[str]] = defaultdict(set)
        self._huc_to: dict[str, str] = {}
        for huc, to_huc in zip(hucs["huc12"], hucs["wbd_tohuc"]):
            if isinstance(to_huc, str) and to_huc in known:
                self._huc_upstream[to_huc].add(huc)
                self._huc_to[huc] = to_huc

        self._graph_loaded = True

    def _load_lookups(self) -> None:
        """Loads trace-contributor, sink, and ditch lookups (once)."""
        if self._lookups_loaded:
            return
        columns = self._columns("catchments")
        sinks = ",".join("?" * len(SINK_STATUSES))
        self._sink_ids = {r[0] for r in self.db.execute(
            "SELECT catchment_id FROM catchments "
            f"WHERE routing_status IN ({sinks})", SINK_STATUSES)}
        self._divergence_ids = ({r[0] for r in self.db.execute(
            "SELECT catchment_id FROM catchments "
            "WHERE network_role = 'removed_divergence'")}
            if "network_role" in columns else set())
        self._ditch_ids = ({r[0] for r in self.db.execute(
            "SELECT catchment_id FROM catchments "
            "WHERE network_role = 'removed_artificial'")}
            if "network_role" in columns else set())

        def lists(column: str) -> dict[str, list[str]]:
            if column not in columns:
                return {}
            return {cid: [x for x in text.split(",") if x]
                    for cid, text in self.db.execute(
                        f"SELECT catchment_id, {column} FROM catchments "
                        f"WHERE {column} IS NOT NULL AND {column} != ''")}

        self._receivers = lists("trace_contributor_ids")
        self._part_receivers = lists("trace_contributor_part_ids")
        if "trace_contributor_ids" not in columns:
            print("WARNING: the database has no trace_contributor_ids; "
                  "rebuild it from a refactor run that records them. "
                  "Trace contributors are skipped.")
        self._lookups_loaded = True

    def _area(self, ids: set[str]) -> float:
        """Sums catchment area for a set of IDs."""
        return float(sum(self._area_of.get(i, 0.0) for i in ids))

    def _catchment_rows(self, ids: list[str]) -> pd.DataFrame:
        """Reads full catchment rows for IDs (chunked IN queries)."""
        frames = [pd.read_sql_query(
            f"SELECT * FROM catchments WHERE catchment_id IN "
            f"({','.join('?' * len(chunk))})", self.db, params=chunk)
            for chunk in _chunks(ids)]
        return (pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame(columns=["catchment_id"]))

    def _shapes(self, ids: list[str]) -> gpd.GeoDataFrame:
        """Reads catchment polygons for IDs."""
        if not self._has_table("catchment_geometry"):
            raise ValueError("The database has no catchment_geometry table; "
                             "rebuild it with include_geometry=True.")
        return self._read_geometry("catchment_geometry", "catchment_id", ids)

    def _part_shapes(self, part_ids: list[str]) -> gpd.GeoDataFrame:
        """Reads ditch-part polygons for IDs."""
        return self._read_geometry("ditch_part_geometry", "part_id", part_ids)

    def _read_geometry(
        self,
        table: str,
        key: str,
        ids: list[str],
    ) -> gpd.GeoDataFrame:
        """Reads WKB geometry rows for IDs into a GeoDataFrame."""
        frames = [pd.read_sql_query(
            f"SELECT {key}, wkb FROM {table} WHERE {key} IN "
            f"({','.join('?' * len(chunk))})", self.db, params=chunk)
            for chunk in _chunks(ids)]
        rows = (pd.concat(frames, ignore_index=True) if frames
                else pd.DataFrame({key: [], "wkb": []}))
        return gpd.GeoDataFrame(
            rows[[key]], geometry=gpd.GeoSeries.from_wkb(rows["wkb"]),
            crs=self._crs(),
        )

    def _whole_huc_pieces(self, whole: set[str]) -> list[Any]:
        """Outline pieces for the HUC12s taken whole.

        Uses stored upstream-closure outlines where a whole closure was
        taken: each root (a whole HUC12 whose downstream HUC12 is not
        whole) whose entire WBD upstream closure is in the whole set is one
        stored polygon. Anything else uses per-HUC12 outlines. Identical
        result, far fewer polygons to dissolve on large watersheds.
        """
        if not whole:
            return []
        if not self._has_outlines():
            return []
        if not self._has_table("huc12_closure_outline"):
            return list(self._huc_outlines(sorted(whole)).values())
        if not hasattr(self, "_closure_cache"):
            self._closure_cache: dict[str, Any] = {}
            self._closure_count = dict(self.db.execute(
                "SELECT huc12, n_hucs FROM huc12_closure_outline"
            ).fetchall())

        upstream = self._huc_upstream
        roots = [h for h in whole if self._huc_to.get(h) not in whole]
        covered: set[str] = set()
        use: list[str] = []
        for root in roots:
            seen = {root}
            stack = [root]
            while stack:
                for u in upstream.get(stack.pop(), ()):
                    if u in whole and u not in seen:
                        seen.add(u)
                        stack.append(u)
            if len(seen) == self._closure_count.get(root, -1):
                use.append(root)
                covered |= seen

        missing = [h for h in use if h not in self._closure_cache]
        for chunk in _chunks(missing):
            for huc, wkb in self.db.execute(
                "SELECT huc12, wkb FROM huc12_closure_outline WHERE huc12 IN "
                f"({','.join('?' * len(chunk))})", chunk,
            ):
                self._closure_cache[huc] = shapely.from_wkb(wkb)
        pieces = [self._closure_cache[h] for h in use]
        pieces += list(self._huc_outlines(sorted(whole - covered)).values())
        return pieces

    def _fully_cracked_parents(self) -> set[str]:
        """Ditch catchments whose every piece has terrain cracked routing.

        These enter watersheds piece by piece through cracked routing, never
        whole with their HUC12. Must match Build_Database.cracked_parents.
        """
        if not self._has_table("ditch_parts") or (
                "cracked_to_catchment_id" not in self._columns("ditch_parts")):
            return set()
        return {r[0] for r in self.db.execute(
            "SELECT parent_catchment_id FROM ditch_parts "
            "GROUP BY parent_catchment_id "
            "HAVING COUNT(*) = COUNT(cracked_to_catchment_id)")}

    def _cracked_parents_active(self) -> bool:
        """True when whole HUC12s take cracked ditches by piece."""
        return bool(self.config.use_ditch_parts
                    and self.config.use_cracked_routing
                    and self._cracked_parents)

    def _outlines_fold_pieces(self) -> bool:
        """True if stored outlines already include pieces draining in."""
        if not hasattr(self, "_fold"):
            row = self.db.execute(
                "SELECT value FROM metadata "
                "WHERE key = 'outline_pieces_folded'").fetchone()
            self._fold = bool(row and json.loads(row[0])
                              and self._has_outlines())
        return self._fold

    def _has_outlines(self) -> bool:
        """True if stored per-HUC12 outlines match this query's rules.

        Outlines built with fully cracked ditch parents left out are used
        when whole HUC12s take those ditches by piece, and outlines with
        ditches whole when they do not. Otherwise catchments are dissolved
        directly (slower, always correct).
        """
        if not hasattr(self, "_outlines_available"):
            self._load_graph()
            self._outline_cache: dict[str, Any] = {}
            available = self._has_table("huc12_outline")
            if (self.config.exclude_artificial
                    and not self.config.whole_huc12_includes_ditches):
                available = False  # outlines include canal drainage
            if available and self._cracked_parents:
                row = self.db.execute(
                    "SELECT value FROM metadata "
                    "WHERE key = 'outlines_exclude_cracked_ditches'"
                ).fetchone()
                built_without = bool(json.loads(row[0])) if row else False
                available = built_without == self._cracked_parents_active()
            self._outlines_available = available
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
            "SELECT value FROM metadata WHERE key = 'crs'").fetchone()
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
        exclude_artificial=True,         # leave out ditch drainage (walk)
        whole_huc12_includes_ditches=True,  # whole HUC12s: no canal holes
        use_ditch_parts=True,            # cracked ditch parts
        use_cracked_routing=True,        # pieces draining in by terrain
        add_trace_contributors=True,     # catchments crossed by traces
        trace_contributor_upstream="divergence",  # braid chains into them
        trace_contributors_exclude_ditches=True,  # skip whole-ditch ones
        fill_canals=True,                # canal-fill geometry check
        fill_buffer_m=150.0,              # outward buffer on the footprint
        fill_min_inside=0.45,             # share of a candidate inside
        fill_scope="home",                # check only the selected HUC12
        fill_respects_cracked_routing=False,  # trust terrain-routed pieces
    ))

    flowline_id = "23002900032471"  # replace with a source_id from the map
    shed = finder.watershed(flowline_id)
    print(json.dumps(shed.summary(), indent=2))

    # One dissolved outline (dissolve=True) or one feature per catchment.
    path = finder.write_geojson(shed, db_dir, "test.geojson", dissolve=False)
    print(f"Wrote {path}")

    finder.close()


if __name__ == "__main__":
    main()
