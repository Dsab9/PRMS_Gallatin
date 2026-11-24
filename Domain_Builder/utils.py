import pandas as pd
import geopandas as gpd
from pathlib import Path
import pyogrio
import shapely
from typing import Any

# NHDPlus HR uses -9998 for missing slope and elevation values.
NHD_MISSING_VALUE = -9998.0


def lower_columns(gdf: pd.DataFrame) -> pd.DataFrame:
    """Returns a copy with lowercase non-geometry column names."""
    output = gdf.copy()
    geometry_name = (
        output.geometry.name
        if isinstance(output, gpd.GeoDataFrame)
        else None
    )
    output.columns = [
        column if column == geometry_name else str(column).lower()
        for column in output.columns
    ]
    return output


def clean_nhd_values(series: pd.Series) -> pd.Series:
    """Replaces the NHDPlus -9998 missing-value sentinel with NaN."""
    values = pd.to_numeric(series, errors="coerce")
    return values.mask(values <= NHD_MISSING_VALUE + 0.5)


def to_id_string(series: pd.Series) -> pd.Series:
    """Converts float or integer NHDPlusID values to integer strings."""
    numeric = pd.to_numeric(series, errors="coerce")
    if numeric.isna().any():
        raise ValueError(
            f"{int(numeric.isna().sum())} NHDPlusID values are null."
        )
    return numeric.round().astype("int64").astype(str)


def write_layer(
    gdf: gpd.GeoDataFrame,
    gpkg_path: Path,
    layer_name: str,
) -> None:
    """Writes or replaces one GeoPackage layer, including empty layers.

    Empty layers are written rather than skipped so a stale layer from a
    previous run is never left behind.
    """
    gpkg_path.parent.mkdir(parents=True, exist_ok=True)

    geometry_type = None
    if gdf.empty:
        geometry_type = "Unknown"

    pyogrio.write_dataframe(
        gdf,
        gpkg_path,
        layer=layer_name,
        driver="GPKG",
        geometry_type=geometry_type,
        overwrite=True,
    )


def write_toml(data: dict[str, Any], path: Path) -> None:
    """Writes a flat or one-level nested dictionary as TOML.

    Supports str, bool, int, float, lists of those, and one level of nested
    tables, which covers the configuration snapshot.
    """

    def value_text(value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if isinstance(value, (int, float)):
            return repr(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(value_text(item) for item in value) + "]"
        text = str(value).replace("\\", "\\\\").replace('"', '\\"')
        return f'"{text}"'

    scalars = {k: v for k, v in data.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in data.items() if isinstance(v, dict)}

    lines = [f"{key} = {value_text(value)}" for key, value in scalars.items()]

    for table_name, table in tables.items():
        lines.append("")
        lines.append(f"[{table_name}]")
        lines.extend(
            f"{key} = {value_text(value)}" for key, value in table.items()
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def polygonal_part(geometry: Any) -> Any:
    """Returns only the polygon parts of a clip result.

    Clipping a polygon to a footprint can return a GeometryCollection with
    stray boundary lines or points; those are dropped.
    """
    if geometry is None or geometry.is_empty:
        return geometry

    if geometry.geom_type in ("Polygon", "MultiPolygon"):
        return geometry

    parts = [
        part
        for part in getattr(geometry, "geoms", [])
        if part.geom_type in ("Polygon", "MultiPolygon")
    ]
    return shapely.union_all(parts) if parts else shapely.Polygon()