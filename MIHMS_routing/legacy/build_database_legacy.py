r"""LEGACY: superseded by build_database.py (MIHMS routing table).

Kept so get_watershed.py keeps working until it is rewritten for
table-lookup routing. Build the catchment-domain database used by
get_watershed.py.

Reads the final domain from the GeoPackage and writes one SQLite database
holding everything get_watershed.py needs, geometry included, so queries
never touch the GeoPackage:

    catchments
        Every column of domain_catchments (no geometry), plus:
          huc12             HUC12 containing the catchment
          is_huc12_outlet   1 if the catchment drains out of its HUC12
                            (its to_catchment_id is in another HUC12, or it
                            is the domain outlet)
          huc12_outlet_of   the HUC12 code when is_huc12_outlet, else NULL
          dfs_pre, dfs_post upstream interval: every catchment upstream of
                            X (X included) has dfs_pre between X.dfs_pre
                            and X.dfs_post
          upstream_area_km2 contributing area through catchment routing
          is_artificial     1 for ditch catchments (network_role
                            removed_artificial) and via-ditch catchments
                            (hru_routing preserved_via_ditch)
          behind_artificial 1 when the catchment or anything on its
                            downstream path is artificial: its water reaches
                            the network through a ditch. get_watershed.py
                            can exclude these.
    segments
        model_segments attributes, with catchment_id (the segment's own
        catchment; NULL for the few segments without one) and, for those,
        container_catchment_id (the catchment the segment lies inside).
    huc12
        One row per HUC12: outlet catchment(s), downstream HUC12 by
        catchment routing (``downstream_huc12``) and by WBD (``wbd_tohuc``),
        area, catchment count, and ``clean``: 1 when every catchment in the
        HUC12 drains through a single outlet catchment.
    huc12_links
        HUC12-to-HUC12 links derived from catchment routing (not WBD ToHUC),
        with the catchment that makes each crossing.
    catchment_geometry
        catchment_id and the polygon as WKB (``include_geometry``), in
        ``work_crs`` (recorded in metadata). Optionally simplified to keep
        statewide databases small.
    huc12_closure_outline
        One row per HUC12: the dissolved outline of the HUC12 and everything
        upstream of it in WBD, with ``n_hucs`` (``include_closure_outlines``).
        get_watershed draws the whole-HUC12 part of a large watershed from
        a few of these instead of dissolving many outlines per request.
    huc12_outline
        One row per HUC12: the dissolved outline of its catchments, leaving
        out fully terrain-cracked ditch catchments but including the ditch
        pieces whose cracked routing drains into the HUC12 (they enter
        watersheds piece by piece; metadata
        ``outlines_exclude_cracked_ditches``)
        (``include_geometry``). get_watershed uses it for HUC12s taken whole,
        instead of dissolving their catchments on every query. Built from
        catchments, not WBD polygons, so it fits catchment edges exactly.
    ditch_parts, ditch_part_geometry
        Pieces are read as the domain builder wrote them (consolidated by
        Route_Orphans.py); the database does not modify them.
        One row per polygon part of each ditch catchment, from the refactor
        step's ``cracked_ditches`` layer (``include_ditch_parts``). Parts
        are geometry only (routing stays on the parent); each carries its
        parent's ID, HUC12, routing status, and artificial flags, plus its
        terrain receiver (``cracked_to_catchment_id``, the "cracked
        routing") and ``crack_method`` when the refactor step terrain
        cracked it, so the
        canal fill and trace contributors in get_watershed.py can use the
        pieces instead of whole ditch catchments. Skipped with a note if the
        layer is absent.
    metadata
        Build time, sources, CRS, and counts.

Several domains (statewide build): pass ``domains``, a list of
(folder, GeoPackage name), for example one per HU4. Their catchments,
segments, HUC12s, and ditch pieces are combined into one database, and the
HUC12 fields, upstream intervals, and outlines are built across all of
them (HUC12 links come from WBD ToHUC, which crosses domain boundaries).
Catchment and piece IDs are NHDPlus IDs, unique nationally. Segment IDs
restart in every domain, so they are renumbered statewide; each segment
keeps its ``domain`` and original ``domain_segment_id`` and
``domain_to_segment_id``. No routing is changed.

The database, its QA files (``database_qa``), and optional Parquet tables
are written to ``db_dir``, which can be anywhere. The GeoPackage is only
read: the database builder never modifies the domain.

Catchment routing (to_catchment_id) forms a forest: each catchment has at
most one downstream catchment, and roots are the domain outlet and retained
sinks. The DFS interval is numbered on the reversed forest, so a watershed
is one indexed range query.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, TOML writer, column helpers).
from utils import lower_columns, write_toml

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
from tqdm import tqdm


# =============================================================================
# Configuration
# =============================================================================


class DatabaseConfig:
    """Stores database-build settings.

    Args:
        data_dir: Folder containing the GeoPackage (single domain).
        gpkg_name: GeoPackage file name (single domain).
        domains: Several domains instead, as a list of
            (folder, GeoPackage name), for example one per HU4; they are
            combined into one database. Overrides data_dir and gpkg_name.
        db_dir: Folder for the database, its QA files, and any Parquet
            tables. Created if missing. Defaults to ``data_dir``.
        db_name: SQLite database file name.
        catchment_layer: Final catchment layer (Route_Orphans.py output).
        segment_layer: Model segment layer.
        huc12_layer: HUC12 polygon layer with ``huc12``.
        work_crs: Projected CRS for areas.
        ditch_parts_layer: Refactor layer with cracked ditch parts.
        include_ditch_parts: Add ``ditch_parts`` and
            ``ditch_part_geometry`` when that layer exists.
        include_geometry: Store catchment polygons in the database so
            watershed outlines can be built from it alone.
        include_closure_outlines: Also store each HUC12's dissolved upstream
            outline (the HUC12 plus everything above it in WBD), so
            get_watershed can draw large watersheds from a few stored
            polygons. Needs ``include_geometry``.
        simplify_m: Simplification tolerance (meters) for stored polygons;
            0 keeps full detail. A few meters shrinks a statewide database
            substantially with no visible change at map scale.
        write_parquet: Also write each table as Parquet (needs pyarrow).
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        gpkg_name: str | None = None,
        domains: list[tuple[str | Path, str]] | None = None,
        db_dir: str | Path | None = None,
        db_name: str = "domain.sqlite",
        catchment_layer: str = "domain_catchments",
        segment_layer: str = "model_segments",
        huc12_layer: str = "prepared_huc12",
        work_crs: str = "EPSG:5070",
        ditch_parts_layer: str = "cracked_ditches",
        include_ditch_parts: bool = True,
        include_geometry: bool = True,
        include_closure_outlines: bool = True,
        simplify_m: float = 0.0,
        write_parquet: bool = False,
    ) -> None:
        """Initializes and validates database settings."""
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

        self.db_dir = Path(db_dir) if db_dir is not None else self.data_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_name = str(db_name)
        self.catchment_layer = str(catchment_layer)
        self.segment_layer = str(segment_layer)
        self.huc12_layer = str(huc12_layer)
        self.work_crs = str(work_crs)
        self.ditch_parts_layer = str(ditch_parts_layer)
        self.include_ditch_parts = bool(include_ditch_parts)
        self.include_geometry = bool(include_geometry)
        self.include_closure_outlines = (bool(include_closure_outlines)
                                         and self.include_geometry)
        self.simplify_m = float(simplify_m)
        self.write_parquet = bool(write_parquet)

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.data_dir / self.gpkg_name

    @property
    def db_path(self) -> Path:
        """Returns the SQLite database path."""
        return self.db_dir / self.db_name

    @property
    def qa_dir(self) -> Path:
        """Returns the database QA folder, beside the database."""
        return self.db_dir / "database_qa"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "data_dir": str(self.data_dir),
            "gpkg_name": self.gpkg_name,
            "domains": [str(p) for p in self.sources],
            "db_dir": str(self.db_dir),
            "db_name": self.db_name,
            "catchment_layer": self.catchment_layer,
            "segment_layer": self.segment_layer,
            "huc12_layer": self.huc12_layer,
            "work_crs": self.work_crs,
            "ditch_parts_layer": self.ditch_parts_layer,
            "include_ditch_parts": self.include_ditch_parts,
            "include_geometry": self.include_geometry,
            "include_closure_outlines": self.include_closure_outlines,
            "simplify_m": self.simplify_m,
            "write_parquet": self.write_parquet,
        }


def cracked_parents(parts: Any) -> set[str]:
    """Ditch catchments whose every piece has terrain cracked routing.

    get_watershed adds these piece by piece (by cracked routing) rather
    than whole, so whole-HUC12 outlines leave them out. Must match the rule
    in get_watershed.
    """
    if parts is None or len(parts) == 0 or (
            "cracked_to_catchment_id" not in parts.columns):
        return set()
    routed = parts.groupby("parent_catchment_id")[
        "cracked_to_catchment_id"].apply(lambda v: v.notna().all())
    return set(routed.index[routed].astype(str))


# =============================================================================
# Builder
# =============================================================================


class DatabaseBuilder:
    """Builds the catchment-domain SQLite database.

    Args:
        config: Database settings.
    """

    def __init__(self, config: DatabaseConfig) -> None:
        """Initializes the builder."""
        self.config = config

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Builds and writes the database.

        Returns:
            JSON-compatible QA report.
        """
        catchments, segments, hucs = self._load()

        self._assign_huc12(catchments, hucs)
        self._mark_huc12_outlets(catchments)
        self._mark_artificial(catchments)
        self._upstream_intervals(catchments)
        huc_table, links = self._huc12_tables(catchments)
        if "tohuc" in hucs.columns:
            wbd = dict(zip(hucs["huc12"], hucs["tohuc"].astype(str)))
            huc_table["wbd_tohuc"] = huc_table["huc12"].map(wbd)
        else:
            huc_table["wbd_tohuc"] = None
        segment_table = self._segment_table(segments, catchments)

        report = self._report(catchments, huc_table, links)
        report["domains"] = [str(p) for p in self.config.sources]
        report["catchments_by_domain"] = {
            str(k): int(v)
            for k, v in catchments["domain"].value_counts().items()
        }
        parts = self._ditch_parts(catchments)
        report["ditch_parts"] = int(len(parts)) if parts is not None else 0
        if parts is not None and "cracked_to_catchment_id" in parts.columns:
            routed = parts["cracked_to_catchment_id"].notna()
            report["ditch_parts_with_cracked_routing"] = int(routed.sum())
            report["ditch_part_area_with_cracked_routing_km2"] = round(
                float(parts.loc[routed, "part_area_km2"].sum()), 3)
        self._write(catchments, segment_table, huc_table, links, report,
                    parts)
        return report

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame,
                             gpd.GeoDataFrame]:
        """Reads the final catchments, segments, and HUC12 polygons."""
        cfg = self.config
        frames: dict[str, list[gpd.GeoDataFrame]] = {
            "catchments": [], "segments": [], "hucs": []}
        offset = 0
        for source in tqdm(cfg.sources, desc="Reading domains",
                           unit="domain", disable=len(cfg.sources) == 1):
            layers = {name for name, _ in pyogrio.list_layers(source)}
            for layer in (cfg.catchment_layer, cfg.segment_layer,
                          cfg.huc12_layer):
                if layer not in layers:
                    raise ValueError(f"Layer {layer!r} not found in "
                                     f"{source}.")

            def read(layer: str) -> gpd.GeoDataFrame:
                return lower_columns(
                    gpd.read_file(source, layer=layer)
                ).to_crs(cfg.work_crs)

            domain = source.parent.name
            c = read(cfg.catchment_layer)
            c["domain"] = domain
            seg = read(cfg.segment_layer)
            seg["domain"] = domain
            # Segment IDs restart in every domain: renumber statewide,
            # keeping the domain's own numbering.
            if len(cfg.sources) > 1 and "segment_id" in seg.columns:
                seg["domain_segment_id"] = seg["segment_id"]
                seg["domain_to_segment_id"] = seg.get("to_segment_id", 0)
                seg["segment_id"] = seg["segment_id"].astype("int64") + offset
                if "to_segment_id" in seg.columns:
                    to = seg["to_segment_id"].fillna(0).astype("int64")
                    seg["to_segment_id"] = to.where(to == 0, to + offset)
                offset = int(seg["segment_id"].max())
            h = read(cfg.huc12_layer)
            frames["catchments"].append(c)
            frames["segments"].append(seg)
            frames["hucs"].append(h)

        def combine(items: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
            return gpd.GeoDataFrame(pd.concat(items, ignore_index=True),
                                    geometry="geometry", crs=cfg.work_crs)

        catchments = combine(frames["catchments"])
        segments = combine(frames["segments"])
        hucs = combine(frames["hucs"])
        hucs["huc12"] = hucs["huc12"].astype(str)
        hucs = hucs.drop_duplicates("huc12").reset_index(drop=True)

        duplicated = catchments["catchment_id"].astype(str).duplicated()
        if duplicated.any():
            raise ValueError(
                f"{int(duplicated.sum())} catchments appear in more than one "
                "domain, for example "
                f"{catchments.loc[duplicated, 'catchment_id'].iloc[0]}."
            )

        for column in ("catchment_id", "to_catchment_id"):
            if column not in catchments.columns:
                raise KeyError(f"{cfg.catchment_layer} has no {column}.")

        catchments["catchment_id"] = catchments["catchment_id"].astype(str)
        catchments["to_catchment_id"] = catchments["to_catchment_id"].map(
            lambda v: str(v) if isinstance(v, str) and v else None
        )
        catchments["source_id"] = catchments["source_id"].astype(str)
        catchments["area_km2"] = catchments.geometry.area / 1e6
        hucs["huc12"] = hucs["huc12"].astype(str)

        return catchments.set_index("catchment_id", drop=False), segments, hucs

    # ------------------------------------------------------------------
    # HUC12 fields
    # ------------------------------------------------------------------

    @staticmethod
    def _assign_huc12(
        catchments: gpd.GeoDataFrame,
        hucs: gpd.GeoDataFrame,
    ) -> None:
        """Assigns each catchment the HUC12 containing its representative
        point, falling back to the nearest HUC12 at domain edges."""
        points = gpd.GeoDataFrame(
            geometry=catchments.geometry.representative_point(),
            crs=catchments.crs,
        )
        joined = gpd.sjoin(points, hucs[["huc12", "geometry"]],
                           predicate="within", how="left")
        joined = joined[~joined.index.duplicated()]
        catchments["huc12"] = joined["huc12"]

        missing = catchments["huc12"].isna()
        if missing.any():
            near = gpd.sjoin_nearest(
                points[missing], hucs[["huc12", "geometry"]], how="left"
            )
            near = near[~near.index.duplicated()]
            catchments.loc[missing, "huc12"] = near["huc12"]
        catchments["huc12_assigned_by"] = np.where(missing, "nearest",
                                                   "contains")

    @staticmethod
    def _mark_huc12_outlets(catchments: gpd.GeoDataFrame) -> None:
        """Flags catchments that drain out of their HUC12."""
        huc_of = catchments["huc12"]
        downstream_huc = catchments["to_catchment_id"].map(huc_of)
        routed = catchments["routing_status"].isin(
            ("routed", "routed_orphan")
        )
        domain_outlet = routed & catchments["to_catchment_id"].isna()

        leaves = catchments["to_catchment_id"].notna() & (
            downstream_huc != huc_of
        )
        catchments["is_huc12_outlet"] = (leaves | domain_outlet).astype(int)
        catchments["huc12_outlet_of"] = np.where(
            catchments["is_huc12_outlet"] == 1, catchments["huc12"], None
        )
        catchments["to_huc12"] = np.where(leaves, downstream_huc, None)

    @staticmethod
    def _mark_artificial(catchments: gpd.GeoDataFrame) -> None:
        """Flags ditch catchments and everything that drains through them."""
        role = catchments.get("network_role",
                              pd.Series("", index=catchments.index))
        routing = catchments.get("hru_routing",
                                 pd.Series("", index=catchments.index))
        artificial = (role == "removed_artificial") | (
            routing == "preserved_via_ditch"
        )
        catchments["is_artificial"] = artificial.astype(int)

        flag = catchments["is_artificial"].to_dict()
        to = catchments["to_catchment_id"].to_dict()
        behind: dict[str, int] = {}

        for start in catchments.index:
            path = []
            node = start
            result = 0
            while node is not None and node in flag:
                if node in behind:
                    result = behind[node]
                    break
                path.append(node)
                if flag[node]:
                    result = 1
                    break
                node = to.get(node)
            for item in path:
                behind[item] = result
            # Nodes on the path above the first artificial one inherit it;
            # nodes below it (none, since we stopped there) are unaffected.

        catchments["behind_artificial"] = catchments.index.map(behind).astype(
            int
        )

    # ------------------------------------------------------------------
    # Upstream intervals
    # ------------------------------------------------------------------

    @staticmethod
    def _upstream_intervals(catchments: gpd.GeoDataFrame) -> None:
        """Numbers the reversed catchment forest depth-first.

        For any catchment X, its upstream catchments (X included) are
        exactly those with dfs_pre in [X.dfs_pre, X.dfs_post]. Also
        accumulates upstream_area_km2.
        """
        ids = catchments.index.to_numpy()
        position = {cid: i for i, cid in enumerate(ids)}
        parent = np.array([
            position.get(t, -1) for t in catchments["to_catchment_id"]
        ])

        children: list[list[int]] = [[] for _ in ids]
        roots = []
        for child, par in enumerate(parent):
            if par >= 0:
                children[par].append(child)
            else:
                roots.append(child)

        pre = np.full(len(ids), -1, np.int64)
        post = np.full(len(ids), -1, np.int64)
        area = catchments["area_km2"].to_numpy().copy()
        upstream_area = area.copy()
        counter = 0

        for root in roots:
            stack = [(root, 0)]
            while stack:
                node, child_index = stack.pop()
                if child_index == 0:
                    pre[node] = counter
                    counter += 1
                if child_index < len(children[node]):
                    stack.append((node, child_index + 1))
                    stack.append((children[node][child_index], 0))
                else:
                    post[node] = counter - 1
                    par = parent[node]
                    if par >= 0:
                        upstream_area[par] += upstream_area[node]

        if (pre < 0).any():
            raise ValueError(
                f"{int((pre < 0).sum())} catchments are on a routing cycle; "
                "the catchment graph must be acyclic."
            )

        catchments["dfs_pre"] = pre
        catchments["dfs_post"] = post
        catchments["upstream_area_km2"] = upstream_area

    # ------------------------------------------------------------------
    # HUC12 tables
    # ------------------------------------------------------------------

    @staticmethod
    def _huc12_tables(
        catchments: gpd.GeoDataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Builds the HUC12 summary and HUC12-to-HUC12 link tables.

        A HUC12 is ``clean`` when it has exactly one outlet catchment and
        every one of its catchments drains to that outlet without leaving
        the HUC12 first. A clean HUC12 can be taken whole by the HUC12
        shortcut; any other is traversed catchment by catchment.
        """
        huc_of = catchments["huc12"].to_dict()
        to = catchments["to_catchment_id"].to_dict()

        # For each catchment, the first catchment on its path that leaves
        # its HUC12 (its exit), or None if the path ends inside (a sink).
        exit_of: dict[str, str | None] = {}

        def find_exit(cid: str) -> str | None:
            path = []
            node = cid
            huc = huc_of[cid]
            result = None
            while True:
                if node in exit_of:
                    result = exit_of[node]
                    break
                path.append(node)
                nxt = to.get(node)
                if nxt is None:
                    # Domain outlet exits; a sink does not.
                    result = node if catchments.at[
                        node, "is_huc12_outlet"] == 1 else None
                    break
                if huc_of.get(nxt) != huc:
                    result = node
                    break
                node = nxt
            for p in path:
                exit_of[p] = result
            return result

        for cid in catchments.index:
            find_exit(cid)

        catchments["huc12_exit_catchment_id"] = catchments.index.map(exit_of)

        rows = []
        for huc, group in catchments.groupby("huc12"):
            outlets = sorted(group.index[group["is_huc12_outlet"] == 1])
            exits = set(group["huc12_exit_catchment_id"])
            downstream = sorted(
                {h for h in group.loc[outlets, "to_huc12"]
                 if isinstance(h, str) and h}
            )
            clean = (
                len(outlets) == 1
                and exits == {outlets[0]}
            )
            rows.append({
                "huc12": huc,
                "n_catchments": int(len(group)),
                "area_km2": float(group["area_km2"].sum()),
                "n_outlets": len(outlets),
                "outlet_catchment_ids": ",".join(outlets),
                "downstream_huc12": ",".join(downstream),
                "n_internal_terminals": int(
                    group["huc12_exit_catchment_id"].isna().sum()
                ),
                "clean": int(clean),
            })
        huc_table = pd.DataFrame(rows)

        crossings = catchments[
            catchments["to_huc12"].map(lambda h: isinstance(h, str) and h)
            .astype(bool)
        ]
        links = pd.DataFrame({
            "huc12": crossings["huc12"].to_numpy(),
            "to_huc12": crossings["to_huc12"].to_numpy(),
            "from_catchment_id": crossings.index.to_numpy(),
            "to_catchment_id": crossings["to_catchment_id"].to_numpy(),
        })
        return huc_table, links

    def _closure_outlines(
        self,
        outlines: dict[str, Any],
        hucs: pd.DataFrame,
    ) -> pd.DataFrame:
        """Dissolved outline of each HUC12 plus everything upstream of it.

        Built upstream-first through WBD ToHUC: a HUC12's closure is the
        union of its own outline and the closures directly upstream, so no
        HUC12 is dissolved twice. Uses the same links as get_watershed
        (ToHUC within the domain, self-links dropped). If WBD contains a
        loop, closures are built per HUC12 by search instead.

        Returns:
            One row per HUC12: huc12, n_hucs (HUC12s in the closure),
            area_km2, and the outline as WKB.
        """
        import networkx as nx
        import shapely

        known = set(outlines)
        graph = nx.DiGraph()
        graph.add_nodes_from(known)
        for huc, to_huc in zip(hucs["huc12"], hucs.get("wbd_tohuc",
                                                      pd.Series(dtype=str))):
            if isinstance(to_huc, str) and to_huc in known and to_huc != huc:
                graph.add_edge(huc, to_huc)

        rows = []
        if nx.is_directed_acyclic_graph(graph):
            shape: dict[str, Any] = {}
            count: dict[str, int] = {}
            for huc in tqdm(list(nx.topological_sort(graph)),
                            desc="HUC12 closure outlines", unit="huc12"):
                parents = list(graph.predecessors(huc))
                shape[huc] = shapely.union_all(
                    [outlines[huc]] + [shape[p] for p in parents])
                count[huc] = 1 + sum(count[p] for p in parents)
            items = shape.items()
        else:
            tqdm.write("WARNING: WBD ToHUC has a loop; closure outlines are "
                       "built per HUC12 (slower).")
            shape, count = {}, {}
            for huc in tqdm(sorted(known), desc="HUC12 closure outlines",
                            unit="huc12"):
                members = nx.ancestors(graph, huc) | {huc}
                shape[huc] = shapely.union_all([outlines[h] for h in members])
                count[huc] = len(members)
            items = shape.items()

        for huc, geometry in items:
            rows.append({"huc12": huc, "n_hucs": int(count[huc]),
                         "area_km2": float(geometry.area / 1e6),
                         "wkb": geometry.wkb})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Ditch parts
    # ------------------------------------------------------------------

    def _ditch_parts(
        self,
        catchments: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame | None:
        """Reads cracked ditch parts and tags them with parent fields.

        Parts inherit the parent's HUC12, routing status, and artificial
        flags from the final catchment table, so they reflect the routing
        after Reroute and Route_Orphans.
        """
        cfg = self.config
        if not cfg.include_ditch_parts:
            return None
        frames = []
        for source in cfg.sources:
            layers = {name for name, _ in pyogrio.list_layers(source)}
            if cfg.ditch_parts_layer not in layers:
                tqdm.write(f"No {cfg.ditch_parts_layer} layer in {source}; "
                           "its ditch parts are skipped.")
                continue
            part = lower_columns(gpd.read_file(
                source, layer=cfg.ditch_parts_layer,
            )).to_crs(cfg.work_crs)
            if not part.empty:
                part["domain"] = source.parent.name
                frames.append(part)
        if not frames:
            return None
        parts = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True),
                                 geometry="geometry", crs=cfg.work_crs)

        parts["part_id"] = parts["part_id"].astype(str)
        parts["parent_catchment_id"] = parts["parent_catchment_id"].astype(
            str)
        if parts["part_id"].duplicated().any():
            raise ValueError("Duplicate part_id values in cracked ditches.")

        inherit = [c for c in ("huc12", "routing_status", "is_artificial",
                               "behind_artificial", "to_catchment_id",
                               "hru_segment") if c in catchments.columns]
        parent = pd.DataFrame(catchments[inherit])
        parent.index.name = "parent_catchment_id"
        parts = parts.drop(columns=[c for c in inherit if c in parts.columns])
        parts = parts.merge(parent.reset_index(), on="parent_catchment_id",
                            how="left")

        missing = parts["huc12"].isna().sum() if "huc12" in parts else 0
        if missing:
            tqdm.write(f"WARNING: {missing} ditch parts have no parent in "
                       f"{cfg.catchment_layer}.")
        parts["part_area_km2"] = parts.geometry.area / 1e6
        return gpd.GeoDataFrame(parts, geometry="geometry", crs=cfg.work_crs)

    # ------------------------------------------------------------------
    # Segments
    # ------------------------------------------------------------------

    @staticmethod
    def _segment_table(
        segments: gpd.GeoDataFrame,
        catchments: gpd.GeoDataFrame,
    ) -> pd.DataFrame:
        """Returns segment attributes with each segment's own catchment."""
        table = pd.DataFrame(segments.drop(columns="geometry"))
        table["source_id"] = table["source_id"].astype(str)
        own = dict(zip(catchments["source_id"], catchments["catchment_id"]))
        table["catchment_id"] = table["source_id"].map(own)

        # Segments without their own catchment (short connectors) lie
        # inside another catchment; record it as a fallback start.
        table["container_catchment_id"] = None
        missing = table["catchment_id"].isna()
        if missing.any():
            midpoints = gpd.GeoDataFrame(
                geometry=segments.loc[missing].geometry.interpolate(
                    0.5, normalized=True),
                crs=segments.crs,
            )
            hit = gpd.sjoin_nearest(
                midpoints, catchments[["catchment_id", "geometry"]].reset_index(
                    drop=True), how="left",
            )
            hit = hit[~hit.index.duplicated()]
            table.loc[missing, "container_catchment_id"] = hit[
                "catchment_id"].to_numpy()
        return table

    # ------------------------------------------------------------------
    # QA and outputs
    # ------------------------------------------------------------------

    @staticmethod
    def _report(
        catchments: gpd.GeoDataFrame,
        huc_table: pd.DataFrame,
        links: pd.DataFrame,
    ) -> dict[str, Any]:
        """Builds the database QA report."""
        clean = huc_table["clean"] == 1
        return {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "catchments": int(len(catchments)),
            "huc12s": int(len(huc_table)),
            "huc12_clean": int(clean.sum()),
            "huc12_clean_area_pct": round(
                100 * float(huc_table.loc[clean, "area_km2"].sum()
                            / huc_table["area_km2"].sum()), 2
            ),
            "huc12_outlet_catchments": int(
                catchments["is_huc12_outlet"].sum()
            ),
            "huc12_with_multiple_outlets": int(
                (huc_table["n_outlets"] > 1).sum()
            ),
            "huc12_links": int(len(links)),
            "catchments_huc12_by_nearest": int(
                (catchments["huc12_assigned_by"] == "nearest").sum()
            ),
            "forest_roots": int(catchments["to_catchment_id"].isna().sum()),
            "artificial_catchments": int(catchments["is_artificial"].sum()),
            "behind_artificial_catchments": int(
                catchments["behind_artificial"].sum()
            ),
            "behind_artificial_area_km2": round(float(
                catchments.loc[catchments["behind_artificial"] == 1,
                               "area_km2"].sum()), 3),
        }

    def _write(
        self,
        catchments: gpd.GeoDataFrame,
        segments: pd.DataFrame,
        hucs: pd.DataFrame,
        links: pd.DataFrame,
        report: dict[str, Any],
        parts: gpd.GeoDataFrame | None = None,
    ) -> None:
        """Writes SQLite (and optional Parquet) and the QA files."""
        cfg = self.config
        cfg.qa_dir.mkdir(parents=True, exist_ok=True)

        table = pd.DataFrame(catchments.drop(columns="geometry")).reset_index(
            drop=True
        )
        # SQLite has no object/bool columns: store as text/int.
        for frame in (table, segments, hucs, links):
            for column in frame.columns:
                if frame[column].dtype == bool:
                    frame[column] = frame[column].astype(int)

        if cfg.db_path.exists():
            cfg.db_path.unlink()

        with sqlite3.connect(cfg.db_path) as db:
            table.to_sql("catchments", db, index=False)
            segments.to_sql("segments", db, index=False)
            hucs.to_sql("huc12", db, index=False)
            links.to_sql("huc12_links", db, index=False)
            if cfg.include_geometry:
                shapes = catchments.geometry
                if cfg.simplify_m > 0:
                    shapes = shapes.simplify(cfg.simplify_m,
                                             preserve_topology=True)
                pd.DataFrame({
                    "catchment_id": catchments.index.to_numpy(),
                    "wkb": shapes.to_wkb().to_numpy(),
                }).to_sql("catchment_geometry", db, index=False)
                db.execute("CREATE UNIQUE INDEX ix_g_id ON "
                           "catchment_geometry(catchment_id)")

            if cfg.include_geometry:
                import shapely
                # Outlines leave out ditch catchments that are fully terrain
                # cracked: get_watershed takes those piece by piece through
                # cracked routing, so the stored outlines must not contain
                # the whole strips.
                cracked = cracked_parents(parts)
                outline_catchments = catchments[
                    ~catchments.index.isin(cracked)]
                report["outlines_exclude_cracked_ditches"] = True
                report["cracked_ditch_parents"] = int(len(cracked))
                # Pieces of cracked ditches whose receiver is in a HUC12
                # are always included when that HUC12 is whole, so they are
                # folded into its outline (sinks excluded, as in queries).
                piece_shapes: dict[str, list[Any]] = {}
                if cracked and parts is not None:
                    huc_of = catchments["huc12"].to_dict()
                    sinkish = parts.get("routing_status", pd.Series(
                        "", index=parts.index)).isin(
                        ("sink_retained", "routed_to_sink"))
                    usable = parts[parts["parent_catchment_id"].isin(cracked)
                                   & parts["cracked_to_catchment_id"].notna()
                                   & ~sinkish]
                    pgeoms = usable.geometry
                    if cfg.simplify_m > 0:
                        pgeoms = pgeoms.simplify(cfg.simplify_m,
                                                 preserve_topology=True)
                    for to, geom in zip(usable["cracked_to_catchment_id"],
                                        pgeoms.values):
                        huc = huc_of.get(str(to))
                        if huc:
                            piece_shapes.setdefault(huc, []).append(geom)
                report["outline_pieces_folded"] = int(
                    sum(len(v) for v in piece_shapes.values()))
                outline = []
                for huc, group in tqdm(outline_catchments.groupby("huc12"),
                                       desc="HUC12 outlines", unit="huc12"):
                    shape = shapely.union_all(
                        list(shapes.loc[group.index].values)
                        + piece_shapes.get(huc, []))
                    outline.append({"huc12": huc,
                                    "area_km2": float(shape.area / 1e6),
                                    "wkb": shape.wkb})
                pd.DataFrame(outline).to_sql("huc12_outline", db, index=False)
                db.execute("CREATE UNIQUE INDEX ix_ho_huc ON "
                           "huc12_outline(huc12)")

                if cfg.include_closure_outlines:
                    closures = self._closure_outlines(
                        {row["huc12"]: shapely.from_wkb(row["wkb"])
                         for row in outline}, hucs)
                    closures.to_sql("huc12_closure_outline", db,
                                    index=False)
                    db.execute("CREATE UNIQUE INDEX ix_hco_huc ON "
                               "huc12_closure_outline(huc12)")
                    report["huc12_closure_outlines"] = int(len(closures))

            if parts is not None:
                attributes = pd.DataFrame(parts.drop(columns="geometry"))
                for column in attributes.columns:
                    if attributes[column].dtype == bool:
                        attributes[column] = attributes[column].astype(int)
                attributes.to_sql("ditch_parts", db, index=False)
                shapes = parts.geometry
                if cfg.simplify_m > 0:
                    shapes = shapes.simplify(cfg.simplify_m,
                                             preserve_topology=True)
                pd.DataFrame({
                    "part_id": parts["part_id"].to_numpy(),
                    "wkb": shapes.to_wkb().to_numpy(),
                }).to_sql("ditch_part_geometry", db, index=False)
                for statement in (
                    "CREATE UNIQUE INDEX ix_dp_id ON ditch_parts(part_id)",
                    "CREATE INDEX ix_dp_parent ON "
                    "ditch_parts(parent_catchment_id)",
                    "CREATE INDEX ix_dp_huc ON ditch_parts(huc12)",
                    *(["CREATE INDEX ix_dp_to ON "
                       "ditch_parts(cracked_to_catchment_id)"]
                      if "cracked_to_catchment_id" in attributes.columns
                      else []),
                    "CREATE UNIQUE INDEX ix_dpg_id ON "
                    "ditch_part_geometry(part_id)",
                ):
                    db.execute(statement)

            pd.DataFrame(
                [{"key": k, "value": json.dumps(v)} for k, v in
                 {**report, "crs": cfg.work_crs,
                  "config": cfg.to_dict()}.items()]
            ).to_sql("metadata", db, index=False)

            for statement in (
                "CREATE UNIQUE INDEX ix_c_id ON catchments(catchment_id)",
                "CREATE INDEX ix_c_source ON catchments(source_id)",
                "CREATE INDEX ix_c_to ON catchments(to_catchment_id)",
                "CREATE INDEX ix_c_huc ON catchments(huc12)",
                "CREATE INDEX ix_c_pre ON catchments(dfs_pre)",
                "CREATE INDEX ix_c_pre_nat ON catchments(dfs_pre, "
                "behind_artificial)",
                "CREATE INDEX ix_s_source ON segments(source_id)",
                "CREATE INDEX ix_s_seg ON segments(segment_id)",
                "CREATE INDEX ix_s_to ON segments(to_segment_id)",
                "CREATE INDEX ix_c_domain ON catchments(domain)",
                "CREATE UNIQUE INDEX ix_h_huc ON huc12(huc12)",
                "CREATE INDEX ix_l_to ON huc12_links(to_huc12)",
            ):
                db.execute(statement)
        tqdm.write(f"Wrote {cfg.db_path}")

        if cfg.write_parquet:
            try:
                for name, frame in (("catchments", table),
                                    ("segments", segments),
                                    ("huc12", hucs),
                                    ("huc12_links", links)):
                    frame.to_parquet(cfg.db_dir / f"domain_{name}.parquet",
                                     index=False)
            except ImportError:
                tqdm.write("Parquet skipped: install pyarrow to enable it.")

        (cfg.qa_dir / "database_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.qa_dir / "database_config.toml")


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Builds the Gallatin catchment-domain database."""
    config = DatabaseConfig(
        # Domain GeoPackage (input).
        data_dir=Path(
            r"/PRMS_Gallatin/Domain_Builder/Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        # Database location (output). Change to wherever it should live.
        db_dir=Path(
            r"/PRMS_Gallatin/MIHMS_routing/database"
        ),
        db_name="domain.sqlite",
    )
    # Statewide alternative: one database from every HU4 domain built by
    # main_statewide.py (HU4_<code> folders with their GeoPackages).
    #
    # build_dir = Path(r"H:\Routing\MIHMS\domain")
    # config = DatabaseConfig(
    #     domains=[(folder, "nhdhr.gpkg")
    #              for folder in sorted(build_dir.glob("HU4_*"))
    #              if (folder / "nhdhr.gpkg").exists()],
    #     db_dir=Path(r"H:\Routing\MIHMS\database"),
    #     db_name="domain.sqlite",
    # )

    report = DatabaseBuilder(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()