r"""Shared D8 tracing: which catchment do a catchment's cells drain into next?

Used by Route_Orphans.py (orphan catchments) and Finalize_Routing.py (ditch
pieces without a receiver, catchments that drained into a ditch, and HUC12
boundary conflicts). Both ask the same question of the flow-direction
raster: follow every cell of a start catchment downhill until it first
enters a different catchment that may receive it, and count cells per
receiver. The receiver most cells reach is the terrain's answer.

    counts = trace_next_catchments(
        flow_direction_path, d8_offsets("esri"), geoms, starts, receivable,
        tile_size_m=100000.0, max_trace_m=20000.0)

Rules (unchanged from the original Route_Orphans tracer):

    - A cell's path is followed until it enters a catchment other than its
      own whose ``receivable`` flag is set. Non-receivable catchments and
      cells outside every catchment are passed through.
    - Each in-catchment cell is resolved once (memoized).
    - Start catchments are grouped into square tiles by centroid; each tile
      reads only its own window (members' bounds plus ``max_trace_m``), so
      memory stays bounded and results do not depend on the tile size.
    - Catchments are burned in the order given, so pass the start
      catchments last: their cells are then never hidden by a neighbor at
      shared edges.

Optional group constraint (``group`` and ``group_down``): a receiver must
also be in the start catchment's group or in that group's downstream group.
Finalize_Routing uses it with HUC12s as groups and WBD ToHUC as the
downstream group, so a catchment can only be re-routed inside its HUC12 or
into the HUC12 WBD says it drains to.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio import features
from rasterio.windows import Window, from_bounds
from tqdm import tqdm


# =============================================================================
# Constants
# =============================================================================

# Row/column offsets for north-up rasters, keyed by direction code.
ESRI_D8_OFFSETS = {
    1: (0, 1), 2: (1, 1), 4: (1, 0), 8: (1, -1),
    16: (0, -1), 32: (-1, -1), 64: (-1, 0), 128: (-1, 1),
}
# Route_Orphan_Catchments internal codes: 0 terminal, 1-8 clockwise from E.
INTERNAL_D8_OFFSETS = {
    1: (0, 1), 2: (1, 1), 3: (1, 0), 4: (1, -1),
    5: (0, -1), 6: (-1, -1), 7: (-1, 0), 8: (-1, 1),
}

# Raster codes used while tracing.
UNVISITED = -1
IN_PROGRESS = -2
UNREACHED = 0


def d8_offsets(encoding: str) -> dict[int, tuple[int, int]]:
    """Returns the offset table for ``esri`` (1-128) or ``internal`` (0-8)."""
    encoding = str(encoding).lower()
    if encoding == "esri":
        return ESRI_D8_OFFSETS
    if encoding == "internal":
        return INTERNAL_D8_OFFSETS
    raise ValueError("flow_direction_encoding: 'esri' or 'internal'.")


# =============================================================================
# Tracing
# =============================================================================


def trace_next_catchments(
    flow_direction_path: str | Path,
    offsets: dict[int, tuple[int, int]],
    geoms: Any,
    starts: np.ndarray | list[int],
    receivable: np.ndarray,
    tile_size_m: float,
    max_trace_m: float,
    group: np.ndarray | None = None,
    group_down: np.ndarray | None = None,
    label: str = "Orphan",
) -> dict[str, Any]:
    """Counts, for each start catchment, the cells reaching each receiver.

    Args:
        flow_direction_path: North-up D8 raster.
        offsets: Direction-code table (see :func:`d8_offsets`).
        geoms: GeoSeries of every catchment, in burn order (starts last).
        starts: Positions in ``geoms`` of the catchments to trace.
        receivable: Boolean array of length ``len(geoms) + 1`` (index 0 is
            "no catchment"); False catchments are passed through.
        tile_size_m: Tile size for grouping starts (0 = one window).
        max_trace_m: Window padding, so the furthest a cell can drain.
        group: Optional integer group per catchment, length
            ``len(geoms) + 1``. With it, a receiver must share the start
            catchment's group or be in ``group_down`` of the start. A start
            with a negative group is unconstrained; a receiver with a
            negative group only receives unconstrained starts.
        group_down: Downstream group per catchment (same indexing as
            ``group``; -1 = none).
        label: Name used in progress messages.

    Returns:
        Dict with ``counts`` (columns ``orphan``, ``receiver``, ``n``; both
        1-based positions in ``geoms``, receiver 0 = reached nothing),
        ``crs``, and, when a single tile was traced, the full rasters
        (``next_catchment``, ``catchment_index``, ``orphan_cells``,
        ``transform``) for an optional label raster.
    """
    starts = list(int(s) for s in starts)
    is_start = np.zeros(len(geoms) + 1, dtype=bool)
    is_start[np.asarray(starts, dtype=int) + 1] = True
    if not starts:
        return {"counts": pd.DataFrame(columns=["orphan", "receiver", "n"]),
                "crs": None}

    with rasterio.open(flow_direction_path) as src:
        if src.transform.e >= 0 or src.transform.b != 0:
            raise ValueError("Flow-direction raster must be north-up.")
        crs = src.crs
        geoms = geoms.to_crs(crs)
        start_geoms = geoms.iloc[starts]

        # Tiles by start centroid.
        if tile_size_m > 0:
            cx = start_geoms.centroid.x // tile_size_m
            cy = start_geoms.centroid.y // tile_size_m
            keys = list(zip(cx.astype(int), cy.astype(int)))
        else:
            keys = [(0, 0)] * len(start_geoms)
        groups: dict[tuple[int, int], list[int]] = {}
        for position, key in zip(starts, keys):
            groups.setdefault(key, []).append(position)
        single = len(groups) == 1
        if not single:
            tqdm.write(f"{label} tracing in {len(groups)} tiles of "
                       f"{tile_size_m / 1000:,.0f} km")

        tree = shapely.STRtree(geoms.values)
        frames = []
        full: dict[str, Any] = {}
        for members in tqdm(list(groups.values()), desc=f"{label} tiles",
                            unit="tile", disable=single):
            tile_frame, rasters = trace_tile(
                src, geoms, tree, members, offsets, receivable, is_start,
                max_trace_m, keep_rasters=single, group=group,
                group_down=group_down, label=label)
            frames.append(tile_frame)
            full = rasters

    counts = (pd.concat(frames, ignore_index=True)
              .groupby(["orphan", "receiver"], as_index=False)["n"].sum()
              if frames else
              pd.DataFrame(columns=["orphan", "receiver", "n"]))
    return {"counts": counts, "crs": crs, **full}


def trace_tile(
    src: Any,
    geoms: Any,
    tree: Any,
    members: list[int],
    offsets: dict[int, tuple[int, int]],
    receivable: np.ndarray,
    is_start: np.ndarray,
    max_trace_m: float,
    keep_rasters: bool,
    group: np.ndarray | None = None,
    group_down: np.ndarray | None = None,
    label: str = "Orphan",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Traces the cells of one tile's start catchments; returns cell counts.

    ``geoms`` must already be in the raster CRS.
    """
    pad = max_trace_m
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
    # starts still land last; values are the global index + 1.
    box = shapely.box(*rasterio.windows.bounds(window, src.transform))
    nearby = np.sort(tree.query(box))
    catchment_index = features.rasterize(
        ((geoms.values[i], int(i) + 1) for i in nearby),
        out_shape=(rows, cols), transform=transform, fill=0,
        dtype="int32",
    )

    # Start only from this tile's members (others are traced in their own
    # tile), but every catchment can still be a receiver.
    start_mask = np.zeros(len(is_start), dtype=bool)
    start_mask[np.asarray(members) + 1] = True
    starts = start_mask[catchment_index]
    next_catchment = np.full((rows, cols), UNVISITED, np.int32)
    start_rows, start_cols = np.nonzero(starts)
    constrained = group is not None

    for r0, c0 in tqdm(
        zip(start_rows, start_cols), total=len(start_rows),
        desc=f"Tracing {label.lower()} cells", unit="cell", mininterval=2.0,
        leave=keep_rasters,
    ):
        if next_catchment[r0, c0] != UNVISITED:
            continue

        own = catchment_index[r0, c0]
        if constrained:
            own_group = group[own]
            own_down = group_down[own]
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
            if here != 0 and here != own and receivable[here] and (
                    not constrained or own_group < 0
                    or group[here] == own_group
                    or (own_down >= 0 and group[here] == own_down)):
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
                "orphan_cells": is_start[catchment_index],
                "transform": transform} if keep_rasters else {})
    return frame, rasters


def ranked_candidates(
    counts: pd.DataFrame,
    ids: np.ndarray,
) -> tuple[dict[str, list[tuple[str, float]]], dict[str, dict[str, float]]]:
    """Turns tracer counts into ranked receiver candidates per start.

    Args:
        counts: ``counts`` from :func:`trace_next_catchments`.
        ids: Catchment IDs in ``geoms`` order.

    Returns:
        ``candidates``: start ID -> [(receiver ID, share), ...], best first,
        reached receivers only; and ``stats``: start ID -> ``cells`` and
        ``unreached_share``.
    """
    stats: dict[str, dict[str, float]] = {}
    candidates: dict[str, list[tuple[str, float]]] = {}
    if counts.empty:
        return candidates, stats
    counts = counts.copy()
    totals = counts.groupby("orphan")["n"].transform("sum")
    counts["share"] = counts["n"] / totals
    counts["orphan_id"] = ids[counts["orphan"].to_numpy(dtype=int) - 1]
    for orphan_id, group in counts.groupby("orphan_id"):
        stats[orphan_id] = {
            "cells": int(group["n"].sum()),
            "unreached_share": float(
                group.loc[group["receiver"] == 0, "share"].sum()),
        }
    reached = counts[counts["receiver"] > 0].copy()
    if reached.empty:
        return candidates, stats
    reached["receiver_id"] = ids[reached["receiver"].to_numpy(dtype=int) - 1]
    reached = reached.sort_values(["orphan_id", "share"],
                                  ascending=[True, False])
    candidates = {
        orphan_id: list(zip(group["receiver_id"], group["share"]))
        for orphan_id, group in reached.groupby("orphan_id")
    }
    return candidates, stats
