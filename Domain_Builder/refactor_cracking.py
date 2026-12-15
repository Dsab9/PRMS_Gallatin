r"""Ditch cracking for Refactor_Flowlines.py (mixin).

A ditch catchment (the NHDPlus catchment of a removed canal, ditch, or
pipeline) is cracked into pieces that later become routing units (HRUs):

    1. WBD cracking (``crack_at_huc12``, default on): the catchment is cut
       at HUC12 boundaries (``prepared_huc12``), so every piece lies in one
       HUC12 and HUC12 routing stays whole. Thin boundary fragments join a
       touching part (``huc12_crack_min_m2``, ``huc12_crack_min_width_m``).
    2. Polygon parts: each multipart strip is split into its parts.
    3. Terrain cracking (``terrain_crack_ditches``): each part is split by
       the first non-ditch catchment its D8 cells drain to
       (``cracked_to_catchment_id``).

Every piece carries ``huc12`` (None outside every HUC12). IDs here are
working IDs; Finalize_Routing.py gives the final ``<parent>_01..99`` IDs
after Route_Orphans.py consolidates the pieces.

Split out of Refactor_Flowlines.py; ``NaturalNetworkBuilder`` inherits
:class:`DitchCrackingMixin`, which uses the builder's ``config``,
``flowlines``, ``catchments``, and ``ditch_parts``.
"""

from __future__ import annotations

from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window, from_bounds
from tqdm import tqdm

from ditch_pieces import MAX_PIECES_PER_DITCH, drop_slivers, split_by_huc12
from refactor_geometry import raster_cell_size_m
from terrain_trace import ESRI_D8_OFFSETS, INTERNAL_D8_OFFSETS
from utils import lower_columns


class DitchCrackingMixin:
    """Ditch-catchment cracking methods for ``NaturalNetworkBuilder``."""

    def _ditch_catchment_ids(self) -> set[str]:
        """Returns catchments of removed ditch flowlines (not NHD sinks)."""
        f = self.flowlines
        c = self.catchments
        ditch = c["source_id"].map(f["flow_class"]) == "artificial"
        if "source_fc" in c.columns:
            ditch &= c["source_fc"] != "sink"
        return set(c.loc[ditch, "catchment_id"].astype(str))

    def _huc12_polygons(self) -> gpd.GeoDataFrame | None:
        """Reads the HUC12 polygons used to crack ditches at WBD lines.

        Returns None (with a note) when WBD cracking is off or the layer is
        missing, so ditches are cracked as before.
        """
        cfg = self.config
        if not getattr(cfg, "crack_at_huc12", False):
            return None
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}
        if cfg.huc12_layer not in layers:
            tqdm.write(f"No {cfg.huc12_layer} layer; ditches are not cracked "
                       "at HUC12 boundaries.")
            return None
        hucs = lower_columns(gpd.read_file(
            cfg.gpkg_path, layer=cfg.huc12_layer)).to_crs(cfg.work_crs)
        hucs["huc12"] = hucs["huc12"].astype(str).str.strip()
        hucs = hucs[hucs.geometry.notna() & ~hucs.geometry.is_empty]
        return hucs.drop_duplicates("huc12").reset_index(drop=True)

    def _crack_ditches(self) -> gpd.GeoDataFrame:
        """Splits every ditch catchment into parts, at HUC12 lines first.

        With ``crack_at_huc12`` the catchment is first cut at WBD HUC12
        boundaries (``ditch_pieces.split_by_huc12``), so no part crosses
        one; then every polygon part is its own part. Each part records its
        ``huc12`` (None outside every HUC12, or with WBD cracking off).

        Parts are numbered by area, largest first, so IDs are repeatable:
        ``<catchment_id>_01``, ``_02``, ... (wider numbers past 99 parts;
        these are working IDs, the final ones come from Finalize_Routing).
        Single-part ditches get one part. Geometry only; routing attributes
        are copied from the parent when the layer is written.
        """
        cfg = self.config
        columns = ["part_id", "parent_catchment_id", "part_index",
                   "n_parts", "part_area_km2", "huc12", "geometry"]
        if not cfg.crack_ditches:
            return gpd.GeoDataFrame(columns=columns, geometry="geometry",
                                    crs=cfg.work_crs)

        hucs = self._huc12_polygons()
        if hucs is not None:
            huc_geoms = hucs.geometry.values
            huc_codes = hucs["huc12"].to_numpy()
            huc_tree = shapely.STRtree(huc_geoms)

        ditches = self._ditch_catchment_ids()
        c = self.catchments
        rows = []
        split = 0
        for cid, geometry in zip(c["catchment_id"].astype(str), c.geometry):
            if cid not in ditches or geometry is None or geometry.is_empty:
                continue
            if hucs is not None:
                parts = split_by_huc12(
                    geometry, huc_geoms, huc_codes, huc_tree,
                    cfg.huc12_crack_min_m2, cfg.huc12_crack_min_width_m)
                if len({h for _, h in parts}) > 1:
                    split += 1
            else:
                parts = [(g, None) for g in getattr(geometry, "geoms",
                                                    [geometry])]
            parts = [(g, h) for g, h in parts if g.area > 0]
            parts.sort(key=lambda p: p[0].area, reverse=True)
            width = max(2, len(str(len(parts))))
            for k, (part, huc) in enumerate(parts, start=1):
                rows.append({
                    "part_id": f"{cid}_{k:0{width}d}",
                    "parent_catchment_id": cid,
                    "part_index": k,
                    "n_parts": len(parts),
                    "part_area_km2": part.area / 1e6,
                    "huc12": huc,
                    "geometry": part,
                })

        self.huc12_cracked_ditches = split
        if hucs is not None:
            tqdm.write(f"WBD cracking: {split} ditch catchments cross a "
                       "HUC12 boundary and were cut at it")
        return gpd.GeoDataFrame(rows, columns=columns, geometry="geometry",
                                crs=cfg.work_crs)

    def _terrain_crack(
        self,
        catchments: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Splits each ditch part by the catchment its cells drain to.

        Every cell of a part is traced down the D8 raster (memoized) to the
        first catchment that is not a ditch or via-ditch catchment, skipping
        cells outside every catchment. Cells with the same receiver form a
        piece; each piece is the part clipped to those cells (edges filled
        from the nearest cell), so pieces tile the part exactly. Small
        pieces are merged into the neighbor sharing the longest boundary.

        Returns:
            One row per piece with ``cracked_to_catchment_id`` and
            ``crack_method``; parts unchanged (method ``polygon``) when there
            is no raster or terrain cracking is off.
        """
        parts = self.ditch_parts
        cfg = self.config
        parts = parts.copy()
        parts["polygon_part"] = parts.get("part_index", 1)
        parts["cracked_to_catchment_id"] = None
        parts["crack_method"] = "polygon"
        if (parts.empty or not cfg.terrain_crack_ditches
                or cfg.flow_direction_path is None):
            return parts

        from rasterio import features as rio_features
        from scipy import ndimage

        # Receivers: any catchment except ditch and via-ditch catchments.
        skip_routing = {"preserved_ditch", "preserved_via_ditch",
                        "pending_ditch", "pending_via_ditch"}
        skip = (catchments["network_role"].eq("removed_artificial")
                | catchments["hru_routing"].isin(skip_routing))
        ids = catchments["catchment_id"].astype(str).to_numpy()
        order = np.argsort(~skip.to_numpy(), kind="stable")  # skip first

        offsets = (ESRI_D8_OFFSETS if cfg.flow_direction_encoding == "esri"
                   else INTERNAL_D8_OFFSETS)

        with rasterio.open(cfg.flow_direction_path) as source:
            crs = source.crs
            cell_m = raster_cell_size_m(source)

        shapes_r = catchments.geometry.to_crs(crs).to_numpy()
        tree = shapely.STRtree(shapes_r)
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        is_skip = np.concatenate([[True], skip.to_numpy()])
        sieve_cells = int(cfg.terrain_crack_sieve_m2 / max(cell_m * cell_m,
                                                           1e-6))
        max_steps = int(cfg.dem_max_trace_m / max(cell_m, 1e-6))
        # A trace can travel up to ~1.41 x its length (diagonal steps), so
        # the pad keeps every trace inside its tile window.
        pad = max(cfg.terrain_crack_pad_m, 1.5 * cfg.dem_max_trace_m)

        parts_r = parts.geometry.to_crs(crs)
        to_work = Transformer.from_crs(crs, cfg.work_crs, always_xy=True)

        def reproject(coords: np.ndarray) -> np.ndarray:
            """Raster CRS -> work CRS for an (N, 2) coordinate array."""
            x, y = to_work.transform(coords[:, 0], coords[:, 1])
            return np.column_stack([x, y])

        # Tiles by part centroid; each tile reads only its own window.
        if cfg.terrain_crack_tile_m > 0:
            tx = (parts_r.centroid.x // cfg.terrain_crack_tile_m).astype(int)
            ty = (parts_r.centroid.y // cfg.terrain_crack_tile_m).astype(int)
            keys = list(zip(tx, ty))
        else:
            keys = [(0, 0)] * len(parts_r)
        tiles: dict[tuple[int, int], list[Any]] = {}
        for index, key in zip(parts.index, keys):
            tiles.setdefault(key, []).append(index)
        if len(tiles) > 1:
            tqdm.write(f"Terrain cracking in {len(tiles)} tiles of "
                       f"{cfg.terrain_crack_tile_m / 1000:,.0f} km")

        out_rows = []
        progress = tqdm(total=len(parts), desc="Terrain cracking ditch parts",
                        unit="part", mininterval=2.0)
        for members in tiles.values():
            bounds = shapely.total_bounds(parts_r.loc[members].values)
            with rasterio.open(cfg.flow_direction_path) as source:
                window = from_bounds(bounds[0] - pad, bounds[1] - pad,
                                     bounds[2] + pad, bounds[3] + pad,
                                     source.transform)
                window = window.round_offsets().round_lengths().intersection(
                    Window(0, 0, source.width, source.height))
                direction = source.read(1, window=window)
                transform = source.window_transform(window)
                box = shapely.box(*rasterio.windows.bounds(window,
                                                           source.transform))

            rows, cols = direction.shape
            drow = np.zeros(direction.shape, np.int8)
            dcol = np.zeros(direction.shape, np.int8)
            valid = np.zeros(direction.shape, bool)
            for code, (dr, dc) in offsets.items():
                hit = direction == code
                drow[hit], dcol[hit], valid[hit] = dr, dc, True
            del direction

            # Only catchments touching the window, in the global burn order
            # (ditch and via-ditch first, so receivers win shared edges).
            nearby = tree.query(box)
            nearby = nearby[np.argsort(rank[nearby], kind="stable")]
            label = rio_features.rasterize(
                ((shapes_r[i], int(i) + 1) for i in nearby),
                out_shape=(rows, cols), transform=transform, fill=0,
                dtype="int32",
            )
            # memo: receiver reached from a cell; dist: steps it took. A
            # stored result is reused only if the current trace still has
            # that many steps left, so results do not depend on the order
            # cells are traced (or on tiling).
            memo = np.full((rows, cols), -1, np.int32)
            dist = np.zeros((rows, cols), np.int32)

            def receiver(r: int, c: int) -> int:
                path = []
                result = 0
                finished = False
                via_memo = False
                tail = 0
                for step in range(max_steps):
                    if memo[r, c] >= 0 and step + dist[r, c] <= max_steps:
                        result = int(memo[r, c])
                        tail = int(dist[r, c])
                        finished = via_memo = True
                        break
                    path.append((r, c))
                    k = label[r, c]
                    if k and not is_skip[k]:
                        result = int(k)
                        finished = True
                        break
                    if not valid[r, c]:
                        finished = True
                        break
                    r, c = r + int(drow[r, c]), c + int(dcol[r, c])
                    if not (0 <= r < rows and 0 <= c < cols):
                        finished = True
                        break
                # A trace cut by the step limit is not memoized: a later
                # trace reaching these cells may still have steps left.
                if finished:
                    n = len(path)
                    # Steps from path[j] to the receiver: to the path's last
                    # cell (n - 1 - j), plus one more step and the stored
                    # distance when it ended on a memoized cell.
                    extra = 1 + tail if via_memo else 0
                    for j, cell in enumerate(path):
                        memo[cell] = result
                        dist[cell] = n - 1 - j + extra
                return result

            for index in members:
                part = parts.loc[index]
                progress.update(1)
                geom_r = parts_r.loc[index]
                sub = from_bounds(*geom_r.bounds, transform)
                sub = sub.round_offsets(op="floor").round_lengths(op="ceil")
                sub = Window(sub.col_off - 1, sub.row_off - 1,
                             sub.width + 2, sub.height + 2).intersection(
                    Window(0, 0, cols, rows))
                r0, c0 = int(sub.row_off), int(sub.col_off)
                h, w = int(sub.height), int(sub.width)
                sub_transform = rasterio.windows.transform(sub, transform)
                mask = rio_features.rasterize(
                    [(geom_r, 1)], out_shape=(h, w), transform=sub_transform,
                    fill=0, dtype="uint8").astype(bool)

                cells = np.argwhere(mask)
                if len(cells) == 0:
                    out_rows.append(part.to_dict())
                    continue

                recv = np.array([receiver(r0 + r, c0 + c) for r, c in cells])
                unique, counts = np.unique(recv, return_counts=True)
                top = unique[int(np.argmax(counts))]
                if (len(unique) == 1
                        or counts.max() / counts.sum()
                        >= cfg.terrain_crack_keep_purity):
                    # Mostly drains one way: keep the part whole.
                    row = part.to_dict()
                    row["cracked_to_catchment_id"] = (
                        ids[top - 1] if top > 0 else None)
                    row["crack_method"] = "terrain"
                    out_rows.append(row)
                    continue

                # Piece raster: code per receiver, edges filled from nearest.
                code = {k: i + 1 for i, k in enumerate(unique)}
                grid = np.zeros((h, w), np.int32)
                grid[cells[:, 0], cells[:, 1]] = [code[k] for k in recv]
                _, (ri, ci) = ndimage.distance_transform_edt(
                    grid == 0, return_indices=True)
                grid = grid[ri, ci]
                # Remove D8 speckle: groups of cells smaller than the sieve size
                # join their largest neighbor, so pieces are not scattered
                # islands of single cells.
                # (rasterio requires the sieve size to be smaller than the
                # grid; a window that small has nothing to sieve.)
                if 1 < sieve_cells < grid.size:
                    grid = rio_features.sieve(grid.astype(np.int32),
                                              size=sieve_cells, connectivity=8)

                pieces = []
                for k, i in code.items():
                    polys = [shapely.geometry.shape(g) for g, v in
                             rio_features.shapes(grid, mask=grid == i,
                                                 transform=sub_transform)
                             if v == i]
                    shape_r = shapely.union_all(polys)
                    shape_w = shapely.transform(shape_r, reproject)
                    piece = shape_w.intersection(part.geometry)
                    if not piece.is_empty and piece.area > 0:
                        pieces.append([k, piece])

                # Close gaps so pieces tile the part: each leftover fragment
                # joins the piece it shares the most boundary with (not the
                # largest piece, which scattered hairlines along other pieces'
                # edges). Then drop hairline fragments and merge small pieces.
                covered = shapely.union_all([p for _, p in pieces])
                rest = part.geometry.difference(covered)
                if not rest.is_empty and pieces:
                    for fragment in getattr(rest, "geoms", [rest]):
                        if fragment.is_empty:
                            continue
                        edge = fragment.buffer(0.01)
                        shared = [edge.intersection(g).area for _, g in pieces]
                        target = int(np.argmax(shared))
                        pieces[target][1] = pieces[target][1].union(fragment)
                pieces = [[k, drop_slivers(g)] for k, g in pieces]
                pieces = self._merge_small_pieces(pieces, part.geometry.area)

                for k, piece in pieces:
                    row = part.to_dict()
                    row["geometry"] = piece
                    row["cracked_to_catchment_id"] = ids[k - 1] if k > 0 else None
                    row["crack_method"] = "terrain"
                    out_rows.append(row)

        progress.close()

        pieces = gpd.GeoDataFrame(out_rows, geometry="geometry",
                                  crs=cfg.work_crs)

        # Renumber per parent by area, largest first.
        pieces["part_area_km2"] = pieces.geometry.area / 1e6
        pieces = pieces.sort_values(["parent_catchment_id", "part_area_km2"],
                                    ascending=[True, False])
        pieces["part_index"] = pieces.groupby(
            "parent_catchment_id").cumcount() + 1
        pieces["n_parts"] = pieces.groupby(
            "parent_catchment_id")["part_index"].transform("max")
        width = pieces["n_parts"].map(lambda n: max(2, len(str(n))))
        pieces["part_id"] = [
            f"{p}_{i:0{wd}d}" for p, i, wd in zip(
                pieces["parent_catchment_id"], pieces["part_index"], width)]
        many = pieces.groupby("parent_catchment_id").size()
        many = many[many > MAX_PIECES_PER_DITCH]
        if not many.empty:
            tqdm.write(
                f"WARNING: {len(many)} ditch catchments have more than "
                f"{MAX_PIECES_PER_DITCH} terrain pieces before consolidation "
                f"(largest: {many.max()}). Finalize_Routing stops if any "
                "still do after Route_Orphans merges them; consider a larger "
                "terrain_crack_min_m2.")
        return pieces.reset_index(drop=True)

    def _merge_small_pieces(
        self,
        pieces: list[list[Any]],
        part_area: float,
    ) -> list[list[Any]]:
        """Merges small pieces into a neighbor.

        A piece is small if under ``terrain_crack_min_m2`` or under
        ``terrain_crack_min_share`` of its part.

        Each small piece joins the piece it shares the longest boundary
        with (the largest piece if it touches none), keeping that piece's
        receiver.
        """
        minimum = max(self.config.terrain_crack_min_m2,
                      self.config.terrain_crack_min_share * part_area)
        pieces = sorted(pieces, key=lambda p: p[1].area, reverse=True)
        while len(pieces) > 1:
            small = [j for j, (_, g) in enumerate(pieces) if g.area < minimum]
            if not small:
                break
            j = small[-1]
            _, geometry = pieces.pop(j)
            shared = [geometry.boundary.intersection(g.boundary).length
                      for _, g in pieces]
            target = int(np.argmax(shared)) if max(shared) > 0 else 0
            pieces[target][1] = pieces[target][1].union(geometry)
        return pieces

    def _crack_counts(self) -> dict[str, int]:
        """Counts for the QA report: cracked ditches and their parts."""
        parts = getattr(self, "ditch_parts", None)
        if parts is None or parts.empty:
            return {"cracked_ditch_catchments": 0, "cracked_ditch_parts": 0,
                    "cracked_multipart_ditches": 0}
        method = parts.get("crack_method", pd.Series(dtype=str))
        return {
            "terrain_cracked_pieces": int((method == "terrain").sum()),
            "pieces_with_cracked_routing": int(
                parts.get("cracked_to_catchment_id",
                          pd.Series(dtype=str)).notna().sum()),
            "cracked_ditch_catchments": int(
                parts["parent_catchment_id"].nunique()),
            "cracked_ditch_parts": int(len(parts)),
            "cracked_multipart_ditches": int(
                parts.loc[parts["n_parts"] > 1,
                          "parent_catchment_id"].nunique()),
            "huc12_cracked_ditches": int(
                getattr(self, "huc12_cracked_ditches", 0)),
            "max_pieces_per_ditch": int(
                parts.groupby("parent_catchment_id").size().max()),
        }

    def _cracked_ditch_layer(
        self,
        catchments: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Returns ditch parts with their parent's routing attributes."""
        parts = getattr(self, "ditch_parts", None)
        if parts is None or parts.empty:
            return gpd.GeoDataFrame(geometry=[], crs=self.config.work_crs)
        inherit = [c for c in ("catchment_id", "source_id", "network_role",
                               "hru_routing", "hru_to_source_id",
                               "hru_next_source_id", "to_source_id",
                               "reaches_outlet")
                   if c in catchments.columns]
        parent = pd.DataFrame(catchments[inherit]).rename(
            columns={"catchment_id": "parent_catchment_id",
                     "source_id": "parent_source_id"})
        parent["parent_catchment_id"] = parent["parent_catchment_id"].astype(
            str)
        return gpd.GeoDataFrame(
            parts.merge(parent, on="parent_catchment_id", how="left"),
            geometry="geometry", crs=self.config.work_crs,
        )
