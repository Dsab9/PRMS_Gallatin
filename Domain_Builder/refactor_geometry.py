r"""Geometry helpers and the windowed D8 tracer for Refactor_Flowlines.py.

Split out of Refactor_Flowlines.py (no behavior change):

    downstream_part, downstream_end, tail_heading
        Flowline end and heading helpers used by the reconnection methods.
    raster_cell_size_m
        A raster's cell size in meters (geographic rasters converted).
    D8Tracer
        Downhill point traces on a windowed flow-direction raster, used by
        the ``dem_trace`` reconnection and no-downstream catchment traces.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio
import shapely
from pyproj import Transformer
from rasterio.windows import Window, from_bounds
from shapely.geometry import LineString, Point
from shapely.ops import substring

from terrain_trace import ESRI_D8_OFFSETS, INTERNAL_D8_OFFSETS


# =============================================================================
# Flowline geometry
# =============================================================================


def downstream_part(geometry: Any) -> LineString:
    """Returns the downstream-most single line of a flowline.

    NHDPlus HR network flowlines are digitized downstream (FlowDir = 1), so
    the last part's last vertex is the downstream end.
    """
    if geometry.geom_type == "MultiLineString":
        merged = shapely.line_merge(geometry)
        if merged.geom_type == "LineString":
            return merged
        return list(merged.geoms)[-1]
    return geometry


def downstream_end(geometry: Any) -> Point:
    """Returns the downstream endpoint of a flowline."""
    return Point(downstream_part(geometry).coords[-1])


def tail_heading(geometry: Any, tail_m: float) -> tuple[float, float] | None:
    """Returns the downstream unit heading over the last ``tail_m`` meters.

    A tail rather than the last vertex pair avoids noisy headings from the
    very short final segments common in NHDPlus HR.
    """
    line = downstream_part(geometry)
    length = line.length

    if length <= 0:
        return None

    tail = substring(line, max(0.0, length - tail_m), length)
    start, end = tail.coords[0], tail.coords[-1]
    dx, dy = end[0] - start[0], end[1] - start[1]
    norm = float(np.hypot(dx, dy))

    if norm == 0:
        return None

    return dx / norm, dy / norm


# =============================================================================
# D8 tracer
# =============================================================================


def raster_cell_size_m(source: Any) -> float:
    """Returns a raster's cell size in meters.

    For a geographic raster (degrees), converts at the raster's center
    latitude, so trace-length limits stay in meters.
    """
    size = float(abs(source.transform.a))
    if source.crs is not None and source.crs.is_geographic:
        latitude = (source.bounds.top + source.bounds.bottom) / 2.0
        x_m = size * 111_320.0 * np.cos(np.radians(latitude))
        y_m = float(abs(source.transform.e)) * 110_574.0
        return float((x_m + y_m) / 2.0)
    return size


class D8Tracer:
    """Traces downhill paths on a windowed D8 flow-direction raster.

    Only the window covering the requested bounds is read, so a 10 m basin
    raster does not need to fit in memory. Intended to be shared with the
    Route_Orphan_Catchments rewrite.

    Args:
        path: Flow-direction raster path.
        encoding: ``esri`` or ``internal``.
        bounds: (minx, miny, maxx, maxy) in ``work_crs`` to read.
        work_crs: CRS of the points passed to :meth:`trace`.
    """

    def __init__(
        self,
        path: Path,
        encoding: str,
        bounds: tuple[float, float, float, float],
        work_crs: str,
    ) -> None:
        """Reads the raster window and prepares coordinate transforms."""
        self.offsets = (
            ESRI_D8_OFFSETS if encoding == "esri" else INTERNAL_D8_OFFSETS
        )

        with rasterio.open(path) as source:
            if source.transform.e >= 0 or source.transform.b != 0:
                raise ValueError(
                    "Flow-direction raster must be north-up and unrotated."
                )

            self.raster_crs = source.crs
            self.to_raster = Transformer.from_crs(
                work_crs, source.crs, always_xy=True
            )
            self.to_work = Transformer.from_crs(
                source.crs, work_crs, always_xy=True
            )

            xs, ys = self.to_raster.transform(
                [bounds[0], bounds[2], bounds[0], bounds[2]],
                [bounds[1], bounds[1], bounds[3], bounds[3]],
            )
            window = from_bounds(
                min(xs), min(ys), max(xs), max(ys), source.transform
            ).round_offsets().round_lengths()
            window = window.intersection(
                Window(0, 0, source.width, source.height)
            )

            self.direction = source.read(1, window=window)
            self.transform = source.window_transform(window)
            self.cell_size = raster_cell_size_m(source)

        self.rows, self.cols = self.direction.shape

    def trace(
        self,
        x: float,
        y: float,
        max_length_m: float,
    ) -> tuple[list[tuple[float, float]], str]:
        """Traces downhill from a work-CRS point.

        Returns:
            Cell-center coordinates in work CRS, and a stop reason:
            ``max_length``, ``terminal`` (no valid direction), ``left_raster``,
            or ``loop``.
        """
        rx, ry = self.to_raster.transform(x, y)
        col, row = ~self.transform * (rx, ry)
        row, col = int(np.floor(row)), int(np.floor(col))

        cells: list[tuple[int, int]] = []
        seen: set[tuple[int, int]] = set()
        reason = "max_length"
        length = 0.0

        while length <= max_length_m:
            if not (0 <= row < self.rows and 0 <= col < self.cols):
                reason = "left_raster"
                break

            if (row, col) in seen:
                reason = "loop"
                break

            seen.add((row, col))
            cells.append((row, col))

            offset = self.offsets.get(int(self.direction[row, col]))
            if offset is None:
                reason = "terminal"
                break

            row += offset[0]
            col += offset[1]
            length += self.cell_size * (
                1.4142135623730951 if offset[0] and offset[1] else 1.0
            )

        if not cells:
            return [], reason

        rows = np.array([cell[0] for cell in cells]) + 0.5
        cols = np.array([cell[1] for cell in cells]) + 0.5
        rx, ry = self.transform * (cols, rows)
        wx, wy = self.to_work.transform(rx, ry)

        return list(zip(np.atleast_1d(wx), np.atleast_1d(wy))), reason
