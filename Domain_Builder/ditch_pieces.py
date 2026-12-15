r"""Ditch-piece helpers shared by the refactor, orphan, and finalize stages.

A ditch catchment (a removed canal's NHDPlus catchment, often a multipart
strip kilometers long) is cracked into pieces: first at WBD HUC12
boundaries (``split_by_huc12``), then into polygon parts, then by terrain
(Refactor_Flowlines.py). Route_Orphans.py consolidates the pieces
(``merge_pieces``, ``despeckle_pieces``) and Finalize_Routing.py gives them
their final IDs (``renumber_pieces``) and makes them routing units (HRUs).

Final piece IDs are ``<parent catchment_id>_NN`` with NN = 01..99, numbered
by area, largest first. A ditch with more than 99 pieces means the cracking
thresholds are far too fine, and ``renumber_pieces`` stops with an error.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

# Most pieces a ditch catchment may have in the final domain.
MAX_PIECES_PER_DITCH = 99


def family_key(parts: pd.DataFrame) -> pd.Series:
    """Grouping key for sibling pieces: parent ditch, plus HUC12 if known.

    Pieces of one ditch in different HUC12s are never siblings, so merging
    and despeckling cannot join pieces across a WBD boundary.
    """
    parent = parts["parent_catchment_id"].astype(str)
    if "huc12" not in parts.columns:
        return parent
    huc = parts["huc12"].map(lambda v: str(v) if isinstance(v, str) and v
                             else "")
    return parent + "|" + huc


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

    Two passes over touching pieces of the same ditch catchment (and the
    same HUC12, when the pieces carry ``huc12``, so a merge never crosses a
    WBD boundary the ditch was cracked at):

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
    ids = parts["part_id"].astype(str).tolist()
    area = dict(zip(ids, parts.geometry.area / 1e6))
    receiver = dict(zip(ids, parts["cracked_to_catchment_id"]))

    # Touching pieces of the same parent, with shared-edge strength.
    shared: dict[str, dict[str, float]] = defaultdict(dict)
    for _, group in parts.groupby(family_key(parts)):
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
    piece (same parent ditch, and same HUC12 when pieces carry ``huc12``) it
    shares the most boundary with, taking that
    piece's receiver. Fragments touching no sibling stay where they are.
    """
    pieces = pieces.copy()
    geoms = dict(zip(pieces["part_id"], pieces.geometry))
    family: dict[str, list[str]] = {}
    for pid, key in zip(pieces["part_id"], family_key(pieces)):
        family.setdefault(key, []).append(pid)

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


def split_by_huc12(
    geometry: Any,
    huc_geoms: np.ndarray,
    huc_codes: np.ndarray,
    tree: Any,
    min_fragment_m2: float = 10000.0,
    min_fragment_width_m: float = 20.0,
) -> list[tuple[Any, str | None]]:
    """Cracks a ditch catchment at WBD HUC12 boundaries.

    The catchment is intersected with every HUC12 it overlaps, and each
    polygon part of each intersection becomes a part tagged with its HUC12.
    Area outside every HUC12 is kept as parts with no HUC12.

    WBD lines and NHD catchment edges rarely coincide exactly, so clipping
    leaves thin fragments along boundaries the ditch only touches. A
    fragment smaller than ``min_fragment_m2`` or thinner on average than
    ``min_fragment_width_m`` (2 x area / perimeter) joins the touching part
    of the same ditch it shares the most boundary with, taking that part's
    HUC12 (a fragment touching no other part stays a part of its own).

    Args:
        geometry: Ditch catchment polygon or multipolygon.
        huc_geoms: HUC12 polygons (same CRS).
        huc_codes: HUC12 codes, aligned with ``huc_geoms``.
        tree: STRtree over ``huc_geoms``.
        min_fragment_m2: Fragment area threshold.
        min_fragment_width_m: Fragment mean-width threshold.

    Returns:
        List of (polygon, huc12 or None), unsorted.
    """
    def polygons(shape: Any) -> list[Any]:
        return [g for g in getattr(shape, "geoms", [shape])
                if g.geom_type == "Polygon" and g.area > 0]

    hits = tree.query(geometry, predicate="intersects")
    if len(hits) == 0:
        return [(g, None) for g in polygons(geometry)]
    if len(hits) == 1 and huc_geoms[hits[0]].contains(geometry):
        return [(g, str(huc_codes[hits[0]])) for g in polygons(geometry)]

    # HUC12s in a fixed order (largest overlap first); area already taken
    # by an earlier HUC12 is not taken again, so overlapping or slightly
    # misaligned WBD polygons never duplicate area.
    overlap = shapely.area(shapely.intersection(geometry, huc_geoms[hits]))
    hits = [i for _, i in sorted(zip(-overlap, hits))]
    pieces: list[list[Any]] = []
    remaining = geometry
    for i in hits:
        if remaining.is_empty:
            break
        clipped = remaining.intersection(huc_geoms[i])
        pieces += [[g, str(huc_codes[i])] for g in polygons(clipped)]
        remaining = remaining.difference(huc_geoms[i])
    pieces += [[g, None] for g in polygons(remaining)]
    if len(pieces) < 2:
        return [(g, h) for g, h in pieces]

    def small(g: Any) -> bool:
        return (g.area < min_fragment_m2
                or 2.0 * g.area / max(g.length, 1e-9) < min_fragment_width_m)

    # Smallest fragments first; each joins its best touching neighbor.
    while True:
        order = sorted(range(len(pieces)), key=lambda k: pieces[k][0].area)
        moved = False
        for k in order:
            geom, _ = pieces[k]
            if not small(geom) or len(pieces) < 2:
                continue
            edge = geom.buffer(0.01)
            shared = [edge.intersection(other).area if j != k else 0.0
                      for j, (other, _) in enumerate(pieces)]
            target = int(np.argmax(shared))
            if shared[target] <= 0:
                continue  # detached: stays a part of its own
            pieces[target][0] = pieces[target][0].union(geom)
            pieces.pop(k)
            moved = True
            break
        if not moved:
            break

    out: list[tuple[Any, str | None]] = []
    for geom, huc in pieces:
        out += [(g, huc) for g in polygons(drop_slivers(geom))]
    return out


def renumber_pieces(
    pieces: gpd.GeoDataFrame,
    max_pieces: int = MAX_PIECES_PER_DITCH,
) -> tuple[gpd.GeoDataFrame, dict[str, str]]:
    """Gives pieces their final IDs: ``<parent>_01`` .. ``<parent>_99``.

    Pieces of each parent are numbered by area, largest first, so IDs are
    repeatable. ``part_index`` and ``n_parts`` are rewritten to match.

    Raises:
        ValueError: if any parent has more than ``max_pieces`` pieces (the
            cracking thresholds are too fine).

    Returns:
        The renumbered pieces and a map from old to new piece ID.
    """
    pieces = pieces.copy()
    pieces["parent_catchment_id"] = pieces["parent_catchment_id"].astype(str)
    counts = pieces.groupby("parent_catchment_id").size()
    over = counts[counts > max_pieces].sort_values(ascending=False)
    if not over.empty:
        worst = ", ".join(f"{k} ({v})" for k, v in over.head(5).items())
        raise ValueError(
            f"{len(over)} ditch catchments have more than {max_pieces} "
            f"pieces, for example {worst}. The ditch cracking is too fine: "
            "raise terrain_crack_min_m2 (Refactor_Flowlines) or "
            "min_piece_area_ha (Route_Orphans).")
    pieces["_area"] = pieces.geometry.area
    pieces = pieces.sort_values(["parent_catchment_id", "_area"],
                                ascending=[True, False], kind="stable")
    pieces["part_index"] = pieces.groupby("parent_catchment_id").cumcount() + 1
    pieces["n_parts"] = pieces.groupby(
        "parent_catchment_id")["part_index"].transform("size")
    old = pieces["part_id"].astype(str).tolist()
    pieces["part_id"] = [f"{p}_{i:02d}" for p, i in zip(
        pieces["parent_catchment_id"], pieces["part_index"])]
    mapping = dict(zip(old, pieces["part_id"]))
    pieces = pieces.drop(columns="_area").reset_index(drop=True)
    return gpd.GeoDataFrame(pieces, geometry="geometry", crs=pieces.crs), mapping
