r"""Build the catchment-domain database used by get_watershed.py.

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
    huc12_outline
        One row per HUC12: the dissolved outline of all its catchments
        (``include_geometry``). get_watershed uses it for HUC12s taken whole,
        instead of dissolving their catchments on every query. Built from
        catchments, not WBD polygons, so it fits catchment edges exactly.
    ditch_parts, ditch_part_geometry
        One row per polygon part of each ditch catchment, from the refactor
        step's ``cracked_ditches`` layer (``include_ditch_parts``). Parts
        are geometry only (routing stays on the parent); each carries its
        parent's ID, HUC12, routing status, and artificial flags, so the
        canal fill and trace contributors in get_watershed.py can use the
        pieces instead of whole ditch catchments. Skipped with a note if the
        layer is absent.
    metadata
        Build time, sources, CRS, and counts.

The database, its QA files (``database_qa``), and optional Parquet tables
are written to ``db_dir``, which can be anywhere; the GeoPackage is only
read (and, with ``update_catchment_layer``, updated in place).

The HUC12 fields are also written back to the GeoPackage catchment layer
(``update_catchment_layer``) so they show on the map.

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

# Shared helpers (PROJ setup, pyogrio writer, TOML writer, column helpers).
from utils import lower_columns, write_layer, write_toml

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
        data_dir: Folder containing the GeoPackage.
        gpkg_name: GeoPackage file name.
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
        update_catchment_layer: Write the HUC12 fields back to
            ``catchment_layer`` in the GeoPackage.
        include_geometry: Store catchment polygons in the database so
            watershed outlines can be built from it alone.
        simplify_m: Simplification tolerance (meters) for stored polygons;
            0 keeps full detail. A few meters shrinks a statewide database
            substantially with no visible change at map scale.
        write_parquet: Also write each table as Parquet (needs pyarrow).
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        db_dir: str | Path | None = None,
        db_name: str = "domain.sqlite",
        catchment_layer: str = "domain_catchments",
        segment_layer: str = "model_segments",
        huc12_layer: str = "prepared_huc12",
        work_crs: str = "EPSG:5070",
        ditch_parts_layer: str = "cracked_ditches",
        include_ditch_parts: bool = True,
        update_catchment_layer: bool = True,
        include_geometry: bool = True,
        simplify_m: float = 0.0,
        write_parquet: bool = False,
    ) -> None:
        """Initializes and validates database settings."""
        self.data_dir = Path(data_dir)
        self.gpkg_name = str(gpkg_name)
        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        self.db_dir = Path(db_dir) if db_dir is not None else self.data_dir
        self.db_dir.mkdir(parents=True, exist_ok=True)
        self.db_name = str(db_name)
        self.catchment_layer = str(catchment_layer)
        self.segment_layer = str(segment_layer)
        self.huc12_layer = str(huc12_layer)
        self.work_crs = str(work_crs)
        self.ditch_parts_layer = str(ditch_parts_layer)
        self.include_ditch_parts = bool(include_ditch_parts)
        self.update_catchment_layer = bool(update_catchment_layer)
        self.include_geometry = bool(include_geometry)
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
            "db_dir": str(self.db_dir),
            "db_name": self.db_name,
            "catchment_layer": self.catchment_layer,
            "segment_layer": self.segment_layer,
            "huc12_layer": self.huc12_layer,
            "work_crs": self.work_crs,
            "ditch_parts_layer": self.ditch_parts_layer,
            "include_ditch_parts": self.include_ditch_parts,
            "update_catchment_layer": self.update_catchment_layer,
            "include_geometry": self.include_geometry,
            "simplify_m": self.simplify_m,
            "write_parquet": self.write_parquet,
        }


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
        parts = self._ditch_parts(catchments)
        report["ditch_parts"] = int(len(parts)) if parts is not None else 0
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
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}
        for layer in (cfg.catchment_layer, cfg.segment_layer, cfg.huc12_layer):
            if layer not in layers:
                raise ValueError(f"Layer {layer!r} not found in "
                                 f"{cfg.gpkg_name}.")

        def read(layer: str) -> gpd.GeoDataFrame:
            return lower_columns(
                gpd.read_file(cfg.gpkg_path, layer=layer)
            ).to_crs(cfg.work_crs)

        catchments = read(cfg.catchment_layer)
        segments = read(cfg.segment_layer)
        hucs = read(cfg.huc12_layer)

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
            outlets = group.index[group["is_huc12_outlet"] == 1].tolist()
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

    def _write_back(self, catchments: gpd.GeoDataFrame) -> None:
        """Writes the HUC12 fields back to the GeoPackage catchment layer.

        Optional and last: the database is already complete, so a failure
        here (for example the layer open in ArcGIS Pro or QGIS) is reported
        as a warning rather than failing the build.
        """
        cfg = self.config
        problem = self._layer_conflict()
        if problem:
            tqdm.write(f"WARNING: {problem} The database is complete; the "
                       f"HUC12 fields were not written back to "
                       f"{cfg.catchment_layer}.")
            return
        try:
            layer = catchments.reset_index(drop=True)
            write_layer(gpd.GeoDataFrame(layer, crs=cfg.work_crs),
                        cfg.gpkg_path, cfg.catchment_layer)
        except Exception as error:  # noqa: BLE001 - optional step
            tqdm.write(
                f"WARNING: could not write the HUC12 fields back to "
                f"{cfg.catchment_layer} in {cfg.gpkg_name} "
                f"({type(error).__name__}). The database is complete. Most "
                "often the layer is open in ArcGIS Pro or QGIS: close it "
                "(or remove it from the map) and rerun, or set "
                "update_catchment_layer=False."
            )

    def _layer_conflict(self) -> str | None:
        """Explains a table/layer mismatch that would block the write.

        GeoPackage tables are matched case-insensitively by SQLite but
        layers case-sensitively by GDAL; a table saved under another case
        (for example by ArcGIS) blocks a replace.
        """
        cfg = self.config
        import sqlite3 as _sqlite3
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}
        with _sqlite3.connect(cfg.gpkg_path) as gpkg:
            tables = [r[0] for r in gpkg.execute(
                "SELECT name FROM sqlite_master WHERE type IN "
                "('table', 'view') AND lower(name) = lower(?)",
                (cfg.catchment_layer,))]
        for table in tables:
            if table != cfg.catchment_layer and table in layers:
                return (f"the GeoPackage has a layer named '{table}', which "
                        f"differs from '{cfg.catchment_layer}' only by case.")
            if table not in layers:
                return (f"the GeoPackage has a table '{table}' that GDAL does "
                        "not list as a layer (often left by an interrupted "
                        "write or created by another program).")
        return None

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
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}
        if cfg.ditch_parts_layer not in layers:
            tqdm.write(f"No {cfg.ditch_parts_layer} layer; ditch parts "
                       "skipped (run the refactor step with crack_ditches).")
            return None

        parts = lower_columns(gpd.read_file(
            cfg.gpkg_path, layer=cfg.ditch_parts_layer,
        )).to_crs(cfg.work_crs)
        if parts.empty:
            return None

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
        """Writes SQLite (and optional Parquet), QA, and the layer update."""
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
                outline = []
                for huc, group in tqdm(catchments.groupby("huc12"),
                                       desc="HUC12 outlines", unit="huc12"):
                    shape = shapely.union_all(shapes.loc[group.index].values)
                    outline.append({"huc12": huc,
                                    "area_km2": float(shape.area / 1e6),
                                    "wkb": shape.wkb})
                pd.DataFrame(outline).to_sql("huc12_outline", db, index=False)
                db.execute("CREATE UNIQUE INDEX ix_ho_huc ON "
                           "huc12_outline(huc12)")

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

        if cfg.update_catchment_layer:
            self._write_back(catchments)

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
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        # Database location (output). Change to wherever it should live.
        db_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\MIHMS_routing\database"
        ),
        db_name="domain.sqlite",
    )
    report = DatabaseBuilder(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
