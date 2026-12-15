r"""Get the upstream watershed of a unit from the MIHMS routing table.

Routing is a table lookup. Every routing unit (an NHDPlus HR catchment or a
ditch piece) has one row in the table written by build_database.py:

    NHDPlusID    the unit's ID (``<parent NHDPlusID>_NN`` for ditch pieces)
    ToCatchment  NHDPlusID of the unit it drains into (NULL at a terminal)
    Huc12ID, Huc8ID

All routing decisions (ditch pieces, canals, HUC12 integrity, domain
stitching) were made by Domain_Builder, so the watershed of a unit is simply
the unit plus everything that drains to it through ToCatchment. No methods,
contributors, or fills: one upstream walk.

On start, the finder reads the four routing fields (no geometry) and builds
an upstream index in memory. A query walks it; geometry is read only for
the units returned, by OBJECTID, when an outline, area, or GeoJSON is
asked for.

Query by NHDPlusID. A retained flowline's catchment has the flowline's
NHDPlusID, so a flowline ID from the map works directly. To start from a
location (a gage, say), :meth:`WatershedFinder.unit_at` returns the unit
containing a point.

Typical use:

    finder = WatershedFinder(WatershedConfig(db_dir, "mihms_routing.gdb"))
    shed = finder.watershed("23002900012345")
    print(shed.summary())
    outlet = finder.unit_at(-111.18, 45.89)               # lon/lat
    shed = finder.watershed(outlet)
    polygon = finder.watershed_polygon(shed)              # dissolved outline
    finder.write_geojson(shed, out_dir, "watershed.geojson")  # WGS84 file

The same finder answers any number of queries; the upstream index is built
once.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup before GeoPandas).
import utils  # noqa: F401  (imported for its side effects)

import geopandas as gpd
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from shapely.geometry import Point


# Routing-table field names (build_database.py).
ID_FIELD = "NHDPlusID"
TO_FIELD = "ToCatchment"
HUC12_FIELD = "Huc12ID"
HUC8_FIELD = "Huc8ID"


# =============================================================================
# Configuration and result
# =============================================================================


class WatershedConfig:
    """Stores watershed-query settings.

    Args:
        db_dir: Folder containing the routing database.
        db_name: File Geodatabase (``.gdb``) or GeoPackage (``.gpkg``)
            written by build_database.py.
        layer_name: Routing layer name.
        area_crs: Equal-area CRS used for areas (meters).
    """

    def __init__(
        self,
        db_dir: str | Path,
        db_name: str = "mihms_routing.gdb",
        layer_name: str = "Catchments",
        area_crs: str = "EPSG:5070",
    ) -> None:
        """Initializes and validates query settings."""
        self.db_dir = Path(db_dir)
        self.db_name = str(db_name)
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Routing database not found: {self.db_path}. Run "
                "build_database.py.")
        layers = {name for name, _ in pyogrio.list_layers(self.db_path)}
        if layer_name not in layers:
            raise ValueError(f"Layer {layer_name!r} not in {self.db_path} "
                             f"(found {sorted(layers)}).")
        self.layer_name = str(layer_name)
        self.area_crs = str(area_crs)

    @property
    def db_path(self) -> Path:
        """Returns the routing database path."""
        return self.db_dir / self.db_name


@dataclass
class Watershed:
    """Result of a watershed query."""

    outlet_id: str
    unit_ids: list[str]
    huc12s: list[str]
    huc8s: list[str]
    complete_huc12s: list[str]
    seconds: float
    area_km2: float | None = None
    ditch_piece_ids: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        """Returns a short JSON-compatible summary."""
        return {
            "outlet_id": self.outlet_id,
            "units": len(self.unit_ids),
            "ditch_pieces": len(self.ditch_piece_ids),
            "area_km2": (round(self.area_km2, 3)
                         if self.area_km2 is not None else None),
            "huc12s": len(self.huc12s),
            "complete_huc12s": len(self.complete_huc12s),
            "huc8s": self.huc8s,
            "seconds": round(self.seconds, 4),
        }


# =============================================================================
# Finder
# =============================================================================


class WatershedFinder:
    """Answers upstream-watershed queries against the routing table.

    Args:
        config: Query settings.
    """

    def __init__(self, config: WatershedConfig) -> None:
        """Reads the routing fields and builds the upstream index."""
        self.config = config
        start = time.perf_counter()
        info = pyogrio.read_info(config.db_path, layer=config.layer_name)
        fields = list(info["fields"])
        for name in (ID_FIELD, TO_FIELD, HUC12_FIELD, HUC8_FIELD):
            if name not in fields:
                raise KeyError(f"Routing layer has no {name} field "
                               f"(fields: {fields}).")
        self.crs = info["crs"]
        self.has_geometry = info["geometry_type"] is not None

        table = pyogrio.read_dataframe(
            config.db_path, layer=config.layer_name,
            columns=[ID_FIELD, TO_FIELD, HUC12_FIELD, HUC8_FIELD],
            read_geometry=False, fid_as_index=True)
        ids = table[ID_FIELD].astype(str)
        if ids.duplicated().any():
            raise ValueError(f"Duplicate {ID_FIELD} values in the routing "
                             "table.")
        # A list, not Series.map: pandas would turn None back into NaN.
        to = [v.strip() if isinstance(v, str) and v.strip() else None
              for v in table[TO_FIELD]]

        self.fid = dict(zip(ids, table.index.astype(int)))
        self.to = dict(zip(ids, to))
        self.huc12 = {u: h if isinstance(h, str) else None
                      for u, h in zip(ids, table[HUC12_FIELD])}
        self.huc8 = {u: h if isinstance(h, str) else None
                     for u, h in zip(ids, table[HUC8_FIELD])}
        self.upstream: dict[str, list[str]] = defaultdict(list)
        dangling = 0
        for unit, down in self.to.items():
            if down is None:
                continue
            if down not in self.fid:
                dangling += 1
                continue
            self.upstream[down].append(unit)
        self.huc12_size = Counter(self.huc12.values())
        self._area: dict[str, float] = {}
        self.load_seconds = time.perf_counter() - start
        if dangling:
            print(f"WARNING: {dangling} {TO_FIELD} values are not in the "
                  "table; those links are ignored.")

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def watershed(self, outlet_id: str | int, area: bool = True) -> Watershed:
        """Returns every unit draining to ``outlet_id`` (itself included).

        Args:
            outlet_id: NHDPlusID of the outlet unit.
            area: Also compute the watershed area (reads the units'
                geometry, cached across queries).

        Raises:
            KeyError: if ``outlet_id`` is not in the routing table.
        """
        start = time.perf_counter()
        outlet = str(outlet_id).strip()
        if outlet not in self.fid:
            raise KeyError(f"{ID_FIELD} {outlet} is not in the routing "
                           "table.")
        units = self.upstream_ids(outlet)
        counts = Counter(self.huc12.get(u) for u in units)
        huc12s = sorted(h for h in counts if isinstance(h, str))
        complete = [h for h in huc12s if counts[h] == self.huc12_size[h]]
        huc8s = sorted({self.huc8.get(u) for u in units
                        if isinstance(self.huc8.get(u), str)})
        shed = Watershed(
            outlet_id=outlet,
            unit_ids=units,
            huc12s=huc12s,
            huc8s=huc8s,
            complete_huc12s=complete,
            seconds=0.0,
            ditch_piece_ids=[u for u in units if "_" in u],
        )
        if area and self.has_geometry:
            shed.area_km2 = self.area_km2(units)
        shed.seconds = time.perf_counter() - start
        return shed

    def upstream_ids(self, outlet_id: str) -> list[str]:
        """Unit IDs draining to ``outlet_id``, outlet first, breadth first."""
        seen = {outlet_id}
        order = [outlet_id]
        queue = deque([outlet_id])
        while queue:
            for up in self.upstream.get(queue.popleft(), ()):
                if up not in seen:
                    seen.add(up)
                    order.append(up)
                    queue.append(up)
        return order

    def downstream_ids(self, unit_id: str) -> list[str]:
        """Units from ``unit_id`` down to its terminal, in order."""
        path = []
        node: str | None = str(unit_id)
        seen = set()
        while node is not None and node not in seen and node in self.fid:
            path.append(node)
            seen.add(node)
            node = self.to.get(node)
        return path

    def unit_at(self, x: float, y: float, crs: str = "EPSG:4326") -> str:
        """NHDPlusID of the unit containing a point.

        Args:
            x, y: Coordinates (longitude, latitude for EPSG:4326).
            crs: CRS of the coordinates.

        Raises:
            ValueError: if no unit contains the point.
        """
        if not self.has_geometry:
            raise ValueError("The routing layer has no geometry.")
        px, py = Transformer.from_crs(crs, self.crs, always_xy=True
                                      ).transform(x, y)
        point = Point(px, py)
        hits = pyogrio.read_dataframe(
            self.config.db_path, layer=self.config.layer_name,
            columns=[ID_FIELD], bbox=(px, py, px, py))
        hits = hits[hits.geometry.intersects(point)]
        if hits.empty:
            raise ValueError(f"No unit contains ({x}, {y}).")
        # On a shared edge, take the unit draining furthest (most upstream
        # units), which is the one a pour point on a channel means.
        ids = hits[ID_FIELD].astype(str).tolist()
        return max(ids, key=lambda u: len(self.upstream_ids(u)))

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------

    def units(self, ids: list[str]) -> gpd.GeoDataFrame:
        """Reads the routing rows (geometry included) for ``ids``."""
        if not self.has_geometry:
            raise ValueError("The routing layer has no geometry.")
        fids = np.array(sorted(self.fid[u] for u in ids), dtype=np.int64)
        gdf = pyogrio.read_dataframe(
            self.config.db_path, layer=self.config.layer_name, fids=fids)
        gdf[ID_FIELD] = gdf[ID_FIELD].astype(str)
        return gdf

    def area_km2(self, ids: list[str]) -> float:
        """Total area of ``ids`` in km2 (cached per unit)."""
        missing = [u for u in ids if u not in self._area]
        if missing:
            gdf = self.units(missing).to_crs(self.config.area_crs)
            self._area.update(zip(gdf[ID_FIELD], gdf.geometry.area / 1e6))
        return float(sum(self._area.get(u, 0.0) for u in ids))

    def watershed_units(self, shed: Watershed) -> gpd.GeoDataFrame:
        """One feature per unit, in the database CRS."""
        gdf = self.units(shed.unit_ids)
        gdf["is_ditch_piece"] = gdf[ID_FIELD].str.contains(
            "_", regex=False).astype(int)
        gdf["is_outlet"] = (gdf[ID_FIELD] == shed.outlet_id).astype(int)
        return gdf

    def watershed_polygon(self, shed: Watershed) -> gpd.GeoDataFrame:
        """The dissolved watershed outline, in the database CRS."""
        gdf = self.units(shed.unit_ids)
        outline = shapely.union_all(shapely.make_valid(gdf.geometry.values))
        return gpd.GeoDataFrame(
            [{"outlet_id": shed.outlet_id,
              "units": len(shed.unit_ids),
              "ditch_pieces": len(shed.ditch_piece_ids),
              "area_km2": shed.area_km2,
              "huc12s": len(shed.huc12s),
              "complete_huc12s": len(shed.complete_huc12s),
              "huc8s": ",".join(shed.huc8s)}],
            geometry=[outline], crs=self.crs)

    def write_geojson(
        self,
        shed: Watershed,
        folder: str | Path,
        file_name: str,
        dissolve: bool = True,
    ) -> Path:
        """Writes the watershed to a GeoJSON file in WGS84 (EPSG:4326).

        Args:
            shed: Result of :meth:`watershed`.
            folder: Output folder (created if missing).
            file_name: Output file name, for example ``"watershed.geojson"``.
            dissolve: One outline feature (True) or one feature per unit
                (False, with the routing fields, ``is_ditch_piece``, and
                ``is_outlet``).

        Returns:
            Path of the written file.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / file_name
        features = (self.watershed_polygon(shed) if dissolve
                    else self.watershed_units(shed))
        # view_geojson.py marks the pour point from flowline_id.
        features["flowline_id"] = shed.outlet_id
        features.to_crs("EPSG:4326").to_file(path, driver="GeoJSON")
        return path

    def attributes(self, shed: Watershed) -> pd.DataFrame:
        """Routing fields of the watershed's units (no geometry)."""
        return pd.DataFrame({
            ID_FIELD: shed.unit_ids,
            TO_FIELD: [self.to.get(u) for u in shed.unit_ids],
            HUC12_FIELD: [self.huc12.get(u) for u in shed.unit_ids],
            HUC8_FIELD: [self.huc8.get(u) for u in shed.unit_ids],
        })


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Example: watershed above a unit, written as GeoJSON."""
    db_dir = Path(
        r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
        r"\PRMS_Gallatin\MIHMS_routing\database"
    )
    finder = WatershedFinder(WatershedConfig(db_dir, "mihms_routing.gdb"))
    print(f"Upstream index built in {finder.load_seconds:.2f} s")

    outlet_id = "23002900056225"  # replace with an NHDPlusID from the map
    # Or from a location (lon, lat):
    # outlet_id = finder.unit_at(-111.18, 45.89)
    shed = finder.watershed(outlet_id)
    print(shed.summary())

    # Watershed as GeoJSON (WGS84): one dissolved outline, or set
    # dissolve=False for one feature per unit.
    path = finder.write_geojson(shed, db_dir, "test.geojson", dissolve=False)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()