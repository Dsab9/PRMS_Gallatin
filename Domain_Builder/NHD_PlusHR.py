r"""Prepare NHDPlus HR source layers for source-agnostic PRMS routing.

Source data come from the USGS HU4 staged NHDPlus HR File Geodatabases
(one archive per 4-digit hydrologic unit, ~150-750 MB each). The archive is
downloaded once, cached, and read locally. This replaces per-HUC12 web-service
requests, which routinely timed out on catchment polygons.

Everything needed is in the HU4 archive, no other web service is used:

    WBDHU12              HUC12 polygons and ToHUC links (upstream trace)
    NHDFlowline          flowline geometry, FType/FCode, FlowDir
    NHDPlusFlowlineVAA   HydroSeq/DnHydroSeq and other value-added attributes
    NHDPlusCatchment     catchments (flowline and sink catchments)
    NHDWaterbody         waterbodies
    NHDPlusSink          sink points
    HYDRO_NET_Junctions  network junctions (used by Repair_Flowline_Topology)

Workflow:

    1. Resolve, download, and extract each HU4 archive (cached).
    2. Define the domain: HUC12s upstream of an outlet HUC12 (WBD ToHUC),
       a watershed polygon such as a gage-delineated basin, or every HUC12
       in the listed HU4s (whole_hu4, for building a region HU4 by HU4).
    3. Keep catchments whose centroid (or representative point) lies in the
       domain. The union of those catchments is the footprint used for
       everything else: flowlines are selected against it (never clipped),
       and waterbodies are clipped to it.
    4. Join VAA fields and resolve downstream links from DnHydroSeq,
       recording why a link is missing instead of silently nulling it.
    5. Write standardized prepared layers, a QA report, and a TOML snapshot.

Prepared layers written to the output GeoPackage (all in ``work_crs``):

    prepared_flowlines
        source_id, to_source_id, dn_status, plus NHD/VAA attributes.
    prepared_catchments
        catchment_id, source_id, source_fc (flowline | sink).
    prepared_waterbodies
        waterbody_id, ftype, fcode.
    prepared_domain
        Single polygon: the catchment footprint, with domain areas.
    prepared_huc12
        huc12, tohuc, is_outlet_huc12. In polygon mode, the HUC12s whose
        reference point falls in the watershed (context only). In whole_hu4
        mode, every HUC12 of the HU4s; is_outlet_huc12 = 1 for each HUC12
        that drains out of them (an HU4 can have several).
    prepared_sinks, prepared_junctions
        Optional supporting points.

``dn_status`` values on prepared_flowlines:

    linked            to_source_id is a flowline inside the domain
    terminal          DnHydroSeq == 0 (network end or sink)
    outside_domain    downstream flowline exists but lies outside the domain
    outside_source    downstream flowline is not in any loaded HU4 archive
    not_in_network    flowline has no VAA record (InNetwork = 0)

Local or Arc Pro-edited data:
    Set ``source_name`` to read a single local GDB/GPKG with the NHDPlus HR
    schema instead of downloading archives. To replace one layer (for
    example, Arc Pro-edited catchments), pass ``layer_overrides``. A flowline
    layer that already carries hydroseq/dnhydroseq fields is used as-is and
    the VAA join is skipped.
"""

from __future__ import annotations

import json
import os
import re
import sys
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

# ---------------------------------------------------------------------------
# PROJ configuration
# ---------------------------------------------------------------------------
# Must run before importing pyproj, GeoPandas, or Pyogrio. Overrides the
# system PostGIS PROJ path with the conda environment PROJ database.

_PROJ_DIR = Path(sys.prefix) / "Library" / "share" / "proj"

if not (_PROJ_DIR / "proj.db").exists():
    raise FileNotFoundError(
        f"Conda PROJ database was not found: {_PROJ_DIR / 'proj.db'}"
    )

os.environ["PROJ_LIB"] = str(_PROJ_DIR)
os.environ["PROJ_DATA"] = str(_PROJ_DIR)

import pyproj

pyproj.datadir.set_data_dir(str(_PROJ_DIR))

import networkx as nx
import numpy as np
import requests
from tqdm import tqdm
from utils import *

# HU4 GDB flowlines are measured (M) geometries; M values are not needed.
warnings.filterwarnings(
    "ignore",
    message=r"Measured \(M\) geometry types are not supported",
)


# =============================================================================
# Constants
# =============================================================================

TNM_PRODUCTS_URL = "https://tnmaccess.nationalmap.gov/api/v1/products"
TNM_DATASET = (
    "National Hydrography Dataset Plus High Resolution (NHDPlus HR)"
)
STAGED_GDB_URL = (
    "https://prd-tnm.s3.amazonaws.com/StagedProducts/Hydrography/"
    "NHDPlusHR/VPU/Current/GDB/NHDPLUS_H_{hu4}_HU4_GDB.zip"
)

# NHDPlus HR uses -9998 for missing slope and elevation values.
NHD_MISSING_VALUE = -9998.0

DEFAULT_LAYER_MAP = {
    "flowline": "NHDFlowline",
    "vaa": "NHDPlusFlowlineVAA",
    "catchment": "NHDPlusCatchment",
    "waterbody": "NHDWaterbody",
    "huc12": "WBDHU12",
    "sink": "NHDPlusSink",
    "junction": "HYDRO_NET_Junctions",
}

CATCHMENT_SOURCE_FC = {
    "nhdplusburnlineevent": "flowline",
    "nhdplussink": "sink",
}

VAA_FIELDS = (
    "nhdplusid",
    "vpuid",
    "hydroseq",
    "dnhydroseq",
    "dnminorhyd",
    "levelpathi",
    "terminalpa",
    "startflag",
    "terminalfl",
    "divergence",
    "streamorde",
    "areasqkm",
    "totdasqkm",
    "slope",
    "minelevsmo",
    "maxelevsmo",
)


# =============================================================================
# Configuration
# =============================================================================


class NHDPlusHRConfig:
    """Stores NHDPlus HR source-preparation settings.

    The domain is defined one of three ways (exactly one is required):

        outlet_huc12   all HUC12s upstream of this HUC12 (WBD ToHUC trace)
        domain_layer   a watershed polygon, for example a gage-delineated
                       basin: ``(folder, file_name, layer_name)``
        whole_hu4      every HUC12 in ``hu4_codes``, for building a region
                       HU4 by HU4 (the domain can drain out in several
                       places)

    Args:
        output_dir: Folder receiving the prepared GeoPackage and QA products.
        gpkg_name: Prepared GeoPackage file name.
        source_dir: Folder holding downloaded/extracted HU4 archives, or the
            local datasource named by ``source_name``.
        outlet_huc12: Most-downstream HUC12 of a HUC12-traced domain.
        domain_layer: Watershed polygon datasource as
            ``(folder, file_name, layer_name)``. ``layer_name`` may be None
            for single-layer files such as shapefiles.
        whole_hu4: Use every HUC12 of the HU4s in ``hu4_codes`` as the
            domain (``extra_huc12`` and ``exclude_huc12`` still apply).
        domain_query: Optional pandas query selecting domain_layer features,
            for example ``"huc8 == '10020008'"``.
        point_method: ``centroid`` or ``representative_point``; the point
            used to decide whether a catchment is inside the domain.
        source_name: Optional local GDB/GPKG file name in ``source_dir``.
            When set, no archives are downloaded and ``hu4_codes`` is ignored.
        hu4_codes: HU4 archives to load. Defaults to the outlet's HU4;
            required with ``domain_layer`` or ``whole_hu4`` unless
            ``source_name`` is set.
        extra_huc12: HUC12s added to the domain (HUC12 and whole_hu4 modes).
        exclude_huc12: HUC12s removed from the domain (HUC12 and whole_hu4
            modes).
        work_crs: Projected CRS for all prepared layers.
        layer_map: Overrides for logical-to-physical layer names.
        layer_overrides: Logical layer replaced from another datasource, as
            ``{"catchment": (folder, file_name, layer_name)}``.
        include_waterbodies: Write prepared_waterbodies.
        include_sinks: Write prepared_sinks.
        include_junctions: Write prepared_junctions.
        overwrite_download: Re-download archives even if cached.
    """

    VALID_POINT_METHODS = ("centroid", "representative_point")

    def __init__(
        self,
        output_dir: str | Path,
        gpkg_name: str,
        source_dir: str | Path,
        outlet_huc12: str | None = None,
        domain_layer: tuple[str | Path, str, str | None] | None = None,
        whole_hu4: bool = False,
        domain_query: str | None = None,
        point_method: str = "centroid",
        source_name: str | None = None,
        hu4_codes: list[str] | tuple[str, ...] | None = None,
        extra_huc12: list[str] | tuple[str, ...] | None = None,
        exclude_huc12: list[str] | tuple[str, ...] | None = None,
        work_crs: str = "EPSG:5070",
        layer_map: dict[str, str] | None = None,
        layer_overrides: dict[str, tuple[str | Path, str, str]] | None = None,
        include_waterbodies: bool = True,
        include_sinks: bool = True,
        include_junctions: bool = True,
        overwrite_download: bool = False,
    ) -> None:
        """Initializes and validates NHDPlus HR preparation settings."""
        chosen = sum([outlet_huc12 is not None, domain_layer is not None,
                      bool(whole_hu4)])
        if chosen != 1:
            raise ValueError(
                "Set exactly one of outlet_huc12, domain_layer, or "
                "whole_hu4."
            )
        self.whole_hu4 = bool(whole_hu4)
        if self.whole_hu4 and not hu4_codes:
            raise ValueError("whole_hu4 needs hu4_codes.")

        self.outlet_huc12 = (
            self._huc12(outlet_huc12, "outlet_huc12")
            if outlet_huc12 is not None
            else None
        )

        self.domain_layer: tuple[Path, str, str | None] | None = None
        if domain_layer is not None:
            folder, file_name, layer = domain_layer
            self.domain_layer = (
                Path(folder),
                str(file_name),
                str(layer) if layer is not None else None,
            )

        self.domain_query = (
            str(domain_query) if domain_query else None
        )

        self.point_method = str(point_method).strip().lower()
        if self.point_method not in self.VALID_POINT_METHODS:
            raise ValueError(
                f"point_method must be one of {self.VALID_POINT_METHODS}."
            )

        self.output_dir = Path(output_dir)
        self.gpkg_name = str(gpkg_name)
        self.source_dir = Path(source_dir)
        self.source_name = (
            str(source_name) if source_name is not None else None
        )

        if hu4_codes:
            default_hu4: tuple[str, ...] = tuple(hu4_codes)
        elif self.outlet_huc12 is not None:
            default_hu4 = (self.outlet_huc12[:4],)
        elif source_name is not None:
            default_hu4 = ()
        else:
            raise ValueError(
                "hu4_codes is required with domain_layer or whole_hu4 "
                "unless source_name points to a local datasource."
            )

        self.hu4_codes = tuple(
            dict.fromkeys(str(code).strip() for code in default_hu4)
        )

        for code in self.hu4_codes:
            if not re.fullmatch(r"\d{4}", code):
                raise ValueError(f"Invalid HU4 code: {code!r}")

        self.extra_huc12 = tuple(
            self._huc12(value, "extra_huc12") for value in extra_huc12 or ()
        )
        self.exclude_huc12 = tuple(
            self._huc12(value, "exclude_huc12")
            for value in exclude_huc12 or ()
        )

        if self.outlet_huc12 is not None and (
            self.outlet_huc12 in self.exclude_huc12
        ):
            raise ValueError("outlet_huc12 cannot be excluded.")

        self.work_crs = str(work_crs)

        self.layer_map = DEFAULT_LAYER_MAP.copy()
        for key, value in (layer_map or {}).items():
            key = str(key).lower()
            if key not in DEFAULT_LAYER_MAP:
                raise ValueError(
                    f"Unknown layer_map key {key!r}. "
                    f"Valid keys: {sorted(DEFAULT_LAYER_MAP)}"
                )
            self.layer_map[key] = str(value)

        self.layer_overrides: dict[str, tuple[Path, str, str]] = {}
        for key, (folder, file_name, layer) in (layer_overrides or {}).items():
            key = str(key).lower()
            if key not in DEFAULT_LAYER_MAP:
                raise ValueError(f"Unknown layer_overrides key {key!r}.")
            self.layer_overrides[key] = (
                Path(folder),
                str(file_name),
                str(layer),
            )

        self.include_waterbodies = bool(include_waterbodies)
        self.include_sinks = bool(include_sinks)
        self.include_junctions = bool(include_junctions)
        self.overwrite_download = bool(overwrite_download)

    @staticmethod
    def _huc12(value: Any, name: str) -> str:
        """Validates and returns a 12-digit HUC code string."""
        text = str(value).strip()
        if not re.fullmatch(r"\d{12}", text):
            raise ValueError(f"{name} must be a 12-digit HUC code: {text!r}")
        return text

    @property
    def domain_type(self) -> str:
        """Returns ``huc12_trace``, ``whole_hu4``, or ``polygon``."""
        if self.outlet_huc12 is not None:
            return "huc12_trace"
        if self.whole_hu4:
            return "whole_hu4"
        return "polygon"

    @property
    def gpkg_path(self) -> Path:
        """Returns the prepared GeoPackage path."""
        return self.output_dir / self.gpkg_name

    @property
    def qa_dir(self) -> Path:
        """Returns the QA-output folder shared with Reroute.py."""
        return self.output_dir / "domain_qa"

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "output_dir": str(self.output_dir),
            "outlet_huc12": self.outlet_huc12 or "",
            "domain_layer": (
                [
                    str(self.domain_layer[0]),
                    self.domain_layer[1],
                    self.domain_layer[2] or "",
                ]
                if self.domain_layer is not None
                else []
            ),
            "whole_hu4": self.whole_hu4,
            "domain_query": self.domain_query or "",
            "point_method": self.point_method,
            "gpkg_name": self.gpkg_name,
            "source_dir": str(self.source_dir),
            "source_name": self.source_name or "",
            "hu4_codes": list(self.hu4_codes),
            "extra_huc12": list(self.extra_huc12),
            "exclude_huc12": list(self.exclude_huc12),
            "work_crs": self.work_crs,
            "include_waterbodies": self.include_waterbodies,
            "include_sinks": self.include_sinks,
            "include_junctions": self.include_junctions,
            "overwrite_download": self.overwrite_download,
            "layer_map": dict(self.layer_map),
            "layer_overrides": {
                key: [str(folder), file_name, layer]
                for key, (folder, file_name, layer)
                in self.layer_overrides.items()
            },
        }


# =============================================================================
# HU4 archive resolution and download
# =============================================================================


class HU4Archive:
    """Resolves, downloads, and extracts one HU4 NHDPlus HR File GDB.

    Args:
        hu4: 4-digit hydrologic unit code.
        cache_dir: Folder for the downloaded zip and extracted GDB.
    """

    def __init__(self, hu4: str, cache_dir: Path) -> None:
        """Initializes the archive handler."""
        self.hu4 = hu4
        self.cache_dir = cache_dir
        self.url: str | None = None

    def gdb_path(self, overwrite: bool = False) -> Path:
        """Returns the extracted GDB path, downloading it if needed.

        Args:
            overwrite: Re-download and re-extract even if cached.

        Returns:
            Path to the extracted ``.gdb`` folder.
        """
        existing = self._find_extracted_gdb()
        if existing is not None and not overwrite:
            return existing

        zip_path = self._download(overwrite=overwrite)
        return self._extract(zip_path)

    def resolve_url(self) -> str:
        """Finds the current FileGDB download URL with TNM Access.

        Staged file names sometimes carry publication dates, so the TNM
        Access API is queried first. The undated staged URL is a fallback.

        Returns:
            Download URL for the HU4 FileGDB zip.
        """
        if self.url is not None:
            return self.url

        params = {
            "datasets": TNM_DATASET,
            "polyType": "huc4",
            "polyCode": self.hu4,
            "max": 50,
        }

        try:
            response = requests.get(
                TNM_PRODUCTS_URL,
                params=params,
                timeout=60,
            )
            response.raise_for_status()
            items = response.json().get("items", [])
        except (requests.RequestException, ValueError) as error:
            tqdm.write(
                f"TNM Access lookup failed for HU4 {self.hu4} "
                f"({type(error).__name__}); using staged URL pattern."
            )
            items = []

        # The polygon query also returns neighboring HU4s; keep only this one.
        pattern = re.compile(
            rf"NHDPLUS_H_{self.hu4}_HU4(_\d{{8}})?_GDB\.zip$",
            re.IGNORECASE,
        )

        matches = [
            item["downloadURL"]
            for item in items
            if pattern.search(str(item.get("downloadURL", "")))
        ]

        self.url = (
            sorted(matches)[-1]
            if matches
            else STAGED_GDB_URL.format(hu4=self.hu4)
        )

        return self.url

    def _find_extracted_gdb(self) -> Path | None:
        """Returns a cached extracted GDB for this HU4, if present."""
        if not self.cache_dir.exists():
            return None

        candidates = sorted(
            path
            for path in self.cache_dir.glob(f"NHDPLUS_H_{self.hu4}_HU4*.gdb")
            if path.is_dir()
        )
        return candidates[-1] if candidates else None

    def _download(self, overwrite: bool) -> Path:
        """Streams the archive to a ``.part`` file, then renames it."""
        url = self.resolve_url()
        zip_path = self.cache_dir / Path(url).name

        if zip_path.exists() and not overwrite:
            return zip_path

        self.cache_dir.mkdir(parents=True, exist_ok=True)
        part_path = zip_path.with_suffix(zip_path.suffix + ".part")

        tqdm.write(f"Downloading HU4 {self.hu4}: {url}")

        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))

            with (
                part_path.open("wb") as file,
                tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    desc=f"HU4 {self.hu4}",
                ) as progress,
            ):
                for block in response.iter_content(chunk_size=1 << 20):
                    file.write(block)
                    progress.update(len(block))

        if total and part_path.stat().st_size != total:
            raise RuntimeError(
                f"Incomplete download for HU4 {self.hu4}: "
                f"{part_path.stat().st_size:,} of {total:,} bytes."
            )

        part_path.replace(zip_path)
        return zip_path

    def _extract(self, zip_path: Path) -> Path:
        """Extracts the archive and returns the contained GDB folder."""
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(self.cache_dir)

        gdb = self._find_extracted_gdb()
        if gdb is None:
            raise FileNotFoundError(
                f"No NHDPLUS_H_{self.hu4}_HU4*.gdb found after extracting "
                f"{zip_path.name}."
            )
        return gdb


# =============================================================================
# Source preparation
# =============================================================================


class NHDPlusHRPreparer:
    """Builds standardized prepared layers from NHDPlus HR source data.

    Args:
        config: NHDPlus HR preparation settings.
    """

    def __init__(self, config: NHDPlusHRConfig) -> None:
        """Initializes the preparer."""
        self.config = config
        self.sources: list[Path] = []
        self.source_urls: dict[str, str] = {}
        self.external_inflows = pd.DataFrame()
        self.footprint: Any = None
        self.domain_area_km2 = float("nan")
        self.flowline_selection: dict[str, int] = {}
        self.null_id_sinks: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> dict[str, Any]:
        """Prepares all layers and writes outputs.

        Returns:
            JSON-compatible QA report.
        """
        self.sources = self._resolve_sources()

        # 1. Domain polygon: HUC12 upstream trace, a watershed polygon, or
        #    every HUC12 of the listed HU4s.
        domain, huc12s = self._build_domain()
        source_bbox = tuple(
            gpd.GeoSeries([domain], crs=self.config.work_crs)
            .to_crs(self._source_crs("catchment"))
            .total_bounds
        )

        # 2. Catchments by reference point. Their union becomes the
        #    authoritative footprint for every other layer, so flowlines and
        #    waterbodies follow catchment edges, not the domain polygon.
        catchments = self._prepare_catchments(domain, source_bbox)
        footprint = shapely.union_all(catchments.geometry.values)
        shapely.prepare(footprint)
        self.footprint = footprint

        flowlines = self._prepare_flowlines(
            footprint,
            source_bbox,
            catchments,
        )

        layers: dict[str, gpd.GeoDataFrame] = {
            "prepared_domain": gpd.GeoDataFrame(
                {
                    "domain_type": [self.config.domain_type],
                    "domain_area_km2": [shapely.area(domain) / 1e6],
                    "catchment_area_km2": [shapely.area(footprint) / 1e6],
                },
                geometry=[footprint],
                crs=self.config.work_crs,
            ),
            "prepared_huc12": huc12s,
            "prepared_catchments": catchments,
            "prepared_flowlines": flowlines,
        }

        if self.config.include_waterbodies:
            layers["prepared_waterbodies"] = self._prepare_waterbodies(
                footprint,
                source_bbox,
            )

        if self.config.include_sinks:
            layers["prepared_sinks"] = self._prepare_points(
                "sink",
                footprint,
                source_bbox,
                keep=("nhdplusid", "purpcode", "sourcefc"),
            )

        if self.config.include_junctions:
            layers["prepared_junctions"] = self._prepare_points(
                "junction",
                footprint,
                source_bbox,
                keep=(),
            )

        self.domain_area_km2 = shapely.area(domain) / 1e6

        report = self._make_report(layers)

        for layer_name, gdf in tqdm(
            layers.items(),
            desc="Writing prepared layers",
            unit="layer",
        ):
            write_layer(gdf, self.config.gpkg_path, layer_name)

        self._write_report_and_snapshot(report)

        return report

    # ------------------------------------------------------------------
    # Source access
    # ------------------------------------------------------------------

    def _resolve_sources(self) -> list[Path]:
        """Returns local datasource paths, downloading archives if needed."""
        if self.config.source_name is not None:
            path = self.config.source_dir / self.config.source_name
            if not path.exists():
                raise FileNotFoundError(f"Local source not found: {path}")
            return [path]

        paths: list[Path] = []
        for hu4 in self.config.hu4_codes:
            archive = HU4Archive(hu4, self.config.source_dir)
            paths.append(
                archive.gdb_path(overwrite=self.config.overwrite_download)
            )
            if archive.url is not None:
                self.source_urls[hu4] = archive.url
        return paths

    def _layer_sources(self, logical: str) -> list[tuple[Path, str]]:
        """Returns (datasource, layer) pairs for one logical layer."""
        if logical in self.config.layer_overrides:
            folder, file_name, layer = self.config.layer_overrides[logical]
            return [(folder / file_name, layer)]

        layer = self.config.layer_map[logical]
        return [(source, layer) for source in self.sources]

    def _source_crs(self, logical: str) -> Any:
        """Returns the CRS of the first datasource for a logical layer."""
        source, layer = self._layer_sources(logical)[0]
        return pyogrio.read_info(source, layer=layer)["crs"]

    def _read(
        self,
        logical: str,
        bbox: tuple[float, float, float, float] | None = None,
        columns: list[str] | None = None,
        read_geometry: bool = True,
        required: bool = True,
    ) -> pd.DataFrame:
        """Reads one logical layer from every datasource and concatenates.

        Args:
            logical: Logical layer key from DEFAULT_LAYER_MAP.
            bbox: Optional bounding box in the source-layer CRS.
            columns: Optional source columns to read (case-insensitive).
            read_geometry: Read geometry, or attributes only.
            required: Raise if the layer is absent; otherwise return empty.

        Returns:
            Lowercase-column frame. Spatial reads return a GeoDataFrame in
            ``work_crs`` with 2D geometry.
        """
        frames: list[pd.DataFrame] = []

        for source, layer in self._layer_sources(logical):
            available = {name for name, _ in pyogrio.list_layers(source)}

            if layer not in available:
                if required:
                    raise ValueError(
                        f"Layer {layer!r} ({logical}) not found in "
                        f"{source.name}."
                    )
                continue

            source_columns = None
            if columns is not None:
                fields = pyogrio.read_info(source, layer=layer)["fields"]
                by_lower = {str(field).lower(): field for field in fields}
                source_columns = [
                    by_lower[column]
                    for column in columns
                    if column in by_lower
                ]

            frame = pyogrio.read_dataframe(
                source,
                layer=layer,
                columns=source_columns,
                bbox=bbox if read_geometry else None,
                read_geometry=read_geometry,
                use_arrow=False,
            )
            frames.append(lower_columns(frame))

        if not frames:
            if read_geometry:
                return gpd.GeoDataFrame(geometry=[], crs=self.config.work_crs)
            return pd.DataFrame()

        output = pd.concat(frames, ignore_index=True)

        if not read_geometry:
            return output

        output = gpd.GeoDataFrame(
            output,
            geometry=frames[0].geometry.name,
            crs=frames[0].crs,
        )
        output = output[
            output.geometry.notna() & ~output.geometry.is_empty
        ].copy()
        output.geometry = shapely.force_2d(output.geometry.values)

        return output.to_crs(self.config.work_crs)

    def _in_domain(
        self,
        gdf: gpd.GeoDataFrame,
        domain: Any,
    ) -> pd.Series:
        """Flags features whose reference point lies in the domain.

        Uses ``config.point_method``: the centroid, or the representative
        point (always inside the feature, useful for crescent shapes).
        """
        if gdf.empty:
            return pd.Series(dtype=bool)

        points = (
            gdf.geometry.centroid
            if self.config.point_method == "centroid"
            else gdf.geometry.representative_point()
        )
        shapely.prepare(domain)
        return pd.Series(
            shapely.contains(domain, points.values),
            index=gdf.index,
        )

    # ------------------------------------------------------------------
    # Domain
    # ------------------------------------------------------------------

    def _build_domain(self) -> tuple[Any, gpd.GeoDataFrame]:
        """Returns the domain polygon and the HUC12s describing it.

        HUC12 mode returns the traced HUC12s and whole_hu4 mode every HUC12
        of the HU4s. Polygon mode returns the HUC12s whose reference point
        falls in the watershed, for context only; the watershed polygon
        itself defines the domain.
        """
        hucs = self._read("huc12", columns=["huc12", "tohuc", "name"])
        hucs["huc12"] = hucs["huc12"].astype(str).str.strip()
        hucs["tohuc"] = hucs["tohuc"].astype(str).str.strip()
        hucs = hucs.drop_duplicates("huc12").reset_index(drop=True)

        if self.config.outlet_huc12 is not None:
            traced = self._trace_huc12(hucs)
            return shapely.union_all(traced.geometry.values), traced

        if self.config.whole_hu4:
            whole = self._whole_hu4(hucs)
            return shapely.union_all(whole.geometry.values), whole

        domain = self._read_domain_polygon()
        inside = hucs[self._in_domain(hucs, domain)].copy()
        inside["is_outlet_huc12"] = 0

        tqdm.write(
            f"Domain: watershed polygon "
            f"({shapely.area(domain) / 1e6:,.1f} km2, "
            f"{len(inside)} HUC12 reference points inside)."
        )

        return domain, inside[
            ["huc12", "tohuc", "name", "is_outlet_huc12", "geometry"]
        ].reset_index(drop=True)

    def _whole_hu4(self, hucs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Returns every HUC12 of the HU4s in ``hu4_codes``.

        ``extra_huc12`` are added and ``exclude_huc12`` removed. HUC12s whose
        ToHUC leads outside the selection are flagged ``is_outlet_huc12``;
        an HU4 can have several (rivers leaving separately, border
        crossings, closed basins).
        """
        codes = set(self.config.hu4_codes)

        missing_extra = set(self.config.extra_huc12) - set(hucs["huc12"])
        if missing_extra:
            raise ValueError(
                f"extra_huc12 not found in WBDHU12: {sorted(missing_extra)}"
            )

        keep = hucs["huc12"].str[:4].isin(codes) | hucs["huc12"].isin(
            self.config.extra_huc12
        )
        keep &= ~hucs["huc12"].isin(self.config.exclude_huc12)
        output = hucs[keep].copy()

        if output.empty:
            raise ValueError(
                f"No HUC12s for HU4 {sorted(codes)} in WBDHU12."
            )

        inside = set(output["huc12"])
        output["is_outlet_huc12"] = (
            ~output["tohuc"].isin(inside)
        ).astype(int)

        tqdm.write(
            f"Domain: whole HU4 {sorted(codes)} ({len(output)} HUC12s, "
            f"{int(output['is_outlet_huc12'].sum())} draining out of it)."
        )

        return output[
            ["huc12", "tohuc", "name", "is_outlet_huc12", "geometry"]
        ].reset_index(drop=True)

    def _read_domain_polygon(self) -> Any:
        """Reads, filters, repairs, and dissolves the watershed polygon."""
        folder, file_name, layer = self.config.domain_layer
        path = folder / file_name

        if not path.exists():
            raise FileNotFoundError(f"Domain datasource not found: {path}")

        watershed = lower_columns(
            gpd.read_file(path, layer=layer) if layer else gpd.read_file(path)
        )

        if watershed.crs is None:
            raise ValueError(f"Domain layer has no CRS: {path}")

        if self.config.domain_query:
            watershed = watershed.query(self.config.domain_query)

        watershed = watershed[
            watershed.geometry.notna() & ~watershed.geometry.is_empty
        ]

        if watershed.empty:
            raise ValueError("Domain layer has no usable polygons.")

        geometry = shapely.union_all(
            shapely.make_valid(
                shapely.force_2d(
                    watershed.to_crs(self.config.work_crs).geometry.values
                )
            )
        )

        shapely.prepare(geometry)
        return geometry

    def _trace_huc12(self, hucs: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """Traces HUC12s upstream of the outlet with WBD ToHUC links."""
        if self.config.outlet_huc12 not in set(hucs["huc12"]):
            raise ValueError(
                f"Outlet HUC12 {self.config.outlet_huc12} not found in "
                f"WBDHU12 for HU4 {list(self.config.hu4_codes)}."
            )

        graph = nx.DiGraph()
        graph.add_nodes_from(hucs["huc12"])
        graph.add_edges_from(zip(hucs["huc12"], hucs["tohuc"]))

        upstream = (
            nx.ancestors(graph, self.config.outlet_huc12)
            | {self.config.outlet_huc12}
        )
        domain_codes = (
            upstream | set(self.config.extra_huc12)
        ) - set(self.config.exclude_huc12)

        missing_extra = set(self.config.extra_huc12) - set(hucs["huc12"])
        if missing_extra:
            raise ValueError(
                f"extra_huc12 not found in WBDHU12: {sorted(missing_extra)}"
            )

        output = hucs[hucs["huc12"].isin(domain_codes)].copy()
        output["is_outlet_huc12"] = (
            output["huc12"] == self.config.outlet_huc12
        ).astype(int)

        tqdm.write(
            f"Domain: {len(output)} HUC12s upstream of "
            f"{self.config.outlet_huc12}."
        )

        return output[
            ["huc12", "tohuc", "name", "is_outlet_huc12", "geometry"]
        ].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Catchments
    # ------------------------------------------------------------------

    def _prepare_catchments(
        self,
        domain: Any,
        source_bbox: tuple[float, float, float, float],
    ) -> gpd.GeoDataFrame:
        """Selects domain catchments and labels flowline vs. sink sources."""
        catchments = self._read(
            "catchment",
            bbox=source_bbox,
            columns=["nhdplusid", "sourcefc", "areasqkm"],
        )

        if "nhdplusid" not in catchments.columns:
            raise KeyError("Catchment layer requires an NHDPlusID field.")

        # Catchments without an NHDPlusID (a USGS data glitch) are split
        # into their parts before the domain test, so each part is kept or
        # dropped on its own reference point.
        catchments = self._null_id_catchments(catchments)

        catchments = catchments[self._in_domain(catchments, domain)].copy()
        self.null_id_sinks = [
            entry for entry in self.null_id_sinks
            if entry["catchment_id"] in set(catchments["synthetic_id"])
        ]

        if catchments.empty:
            raise ValueError(
                "No catchment reference points fall inside the domain. "
                "Check the domain polygon and HU4 sources."
            )

        synthetic = catchments["synthetic_id"].notna()
        catchments["source_id"] = catchments["synthetic_id"]
        if (~synthetic).any():
            catchments.loc[~synthetic, "source_id"] = to_id_string(
                catchments.loc[~synthetic, "nhdplusid"])
        catchments["catchment_id"] = catchments["source_id"]

        if catchments["catchment_id"].duplicated().any():
            raise ValueError(
                "Duplicate catchment NHDPlusID values in the domain."
            )

        if "sourcefc" in catchments.columns:
            catchments["source_fc"] = (
                catchments["sourcefc"]
                .astype(str)
                .str.lower()
                .map(CATCHMENT_SOURCE_FC)
                .fillna("other")
            )
        else:
            catchments["source_fc"] = "unknown"

        catchments["nhd_area_km2"] = (
            catchments["areasqkm"]
            if "areasqkm" in catchments.columns
            else np.nan
        )
        catchments["source_type"] = "nhdplus_hr"

        return catchments[
            [
                "catchment_id",
                "source_id",
                "source_fc",
                "source_type",
                "nhd_area_km2",
                "geometry",
            ]
        ].reset_index(drop=True)

    def _null_id_catchments(
        self,
        catchments: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Splits catchments without an NHDPlusID into sink catchments.

        Each part of such a record (they can be multipolygons whose parts
        lie far apart) becomes its own sink catchment with a synthetic ID,
        ``X<hu4>_<n>``, but only if no NHD flowline crosses it: a catchment
        without flowlines can only be a sink. A part that a flowline crosses
        stops the run, so it is inspected rather than guessed at. Route_
        Orphans later keeps each new sink or routes it to a neighbor, as for
        any NHD sink.
        """
        catchments = catchments.copy()
        catchments["synthetic_id"] = None
        self.null_id_sinks = []
        missing = pd.to_numeric(catchments["nhdplusid"],
                                errors="coerce").isna()
        if not missing.any():
            return catchments

        prefix = "X" + "-".join(self.config.hu4_codes or ("local",))
        parts = catchments[missing].explode(index_parts=False)
        flow_crs = self._source_crs("flowline")
        rows = []
        for n, part in enumerate(parts.itertuples(), start=1):
            geom = part.geometry
            bounds = tuple(gpd.GeoSeries([geom], crs=catchments.crs)
                           .to_crs(flow_crs).total_bounds)
            nearby = self._read("flowline", bbox=bounds,
                                columns=["nhdplusid"])
            crossing = (nearby[shapely.intersects(geom,
                                                  nearby.geometry.values)]
                        if not nearby.empty else nearby)
            centroid = gpd.GeoSeries([geom.centroid], crs=catchments.crs
                                     ).to_crs("EPSG:4326").iloc[0]
            where = (f"{geom.area / 1e6:,.3f} km2 at lon {centroid.x:.4f}, "
                     f"lat {centroid.y:.4f}")
            if not crossing.empty:
                raise ValueError(
                    f"A catchment without an NHDPlusID ({where}) is crossed "
                    f"by {len(crossing)} flowline(s), for example "
                    f"{to_id_string(crossing['nhdplusid']).iloc[0]}; it is "
                    "not a sink. Inspect it (NHDPlusCatchment, NHDPlusID IS "
                    "NULL) and fix or remove it."
                )
            synthetic_id = f"{prefix}_{n:02d}"
            rows.append({"geometry": geom, "synthetic_id": synthetic_id,
                         "sourcefc": "NHDPlusSink",
                         "areasqkm": geom.area / 1e6})
            self.null_id_sinks.append({
                "catchment_id": synthetic_id,
                "area_km2": round(geom.area / 1e6, 4),
                "lon": round(centroid.x, 5), "lat": round(centroid.y, 5),
            })
            tqdm.write(f"Catchment without NHDPlusID: part {n} ({where}) "
                       f"has no flowlines; kept as sink {synthetic_id}.")

        new = gpd.GeoDataFrame(rows, geometry="geometry", crs=catchments.crs)
        return gpd.GeoDataFrame(
            pd.concat([catchments[~missing], new], ignore_index=True),
            geometry="geometry", crs=catchments.crs)

    # ------------------------------------------------------------------
    # Flowlines
    # ------------------------------------------------------------------

    def _prepare_flowlines(
        self,
        footprint: Any,
        source_bbox: tuple[float, float, float, float],
        catchments: gpd.GeoDataFrame,
    ) -> gpd.GeoDataFrame:
        """Selects footprint flowlines, joins VAA, and resolves links.

        Selection rule (geometry is never clipped, so lengths and slopes
        stay intact):

            owns a kept catchment          keep
            owns an excluded catchment     drop, even if it touches the
                                           footprint (boundary reaches and
                                           the reach below the outlet)
            owns no catchment              keep if it intersects the
                                           footprint (connectors, pipelines,
                                           ditches without catchments)
        """
        flowlines = self._read("flowline", bbox=source_bbox)

        if "nhdplusid" not in flowlines.columns:
            raise KeyError("Flowline layer requires an NHDPlusID field.")

        flowlines["source_id"] = to_id_string(flowlines["nhdplusid"])

        kept_catchments = set(catchments["source_id"])
        all_catchments = self._all_catchment_ids()

        owns_kept = flowlines["source_id"].isin(kept_catchments)
        owns_any = flowlines["source_id"].isin(all_catchments)
        touches = pd.Series(
            shapely.intersects(footprint, flowlines.geometry.values),
            index=flowlines.index,
        )
        no_catchment_kept = ~owns_any & touches

        self.flowline_selection = {
            "kept_with_catchment": int(owns_kept.sum()),
            "kept_without_catchment": int(no_catchment_kept.sum()),
            "dropped_touching_with_excluded_catchment": int(
                (touches & owns_any & ~owns_kept).sum()
            ),
        }

        flowlines = flowlines[owns_kept | no_catchment_kept].copy()

        if flowlines["source_id"].duplicated().any():
            raise ValueError("Duplicate flowline NHDPlusID values in domain.")

        vaa = self._read_vaa(flowlines)
        flowlines = flowlines.drop(
            columns=[c for c in VAA_FIELDS if c in flowlines.columns
                     and c not in ("nhdplusid", "vpuid")],
        )
        flowlines = flowlines.merge(
            vaa.drop(columns=["nhdplusid", "vpuid"], errors="ignore"),
            on="source_id",
            how="left",
            validate="one_to_one",
        )

        flowlines = self._resolve_downstream(flowlines, vaa)
        self.external_inflows = self._find_external_inflows(
            vaa,
            set(flowlines["source_id"]),
        )

        rename = {
            "gnis_name": "source_name",
            "totdasqkm": "drainage_area_km2",
            "areasqkm": "incremental_area_km2",
            "streamorde": "stream_order",
            "levelpathi": "level_path_id",
            "terminalpa": "terminal_path_id",
            "startflag": "start_flag",
            "terminalfl": "terminal_flag",
            "flowdir": "flow_dir",
            "innetwork": "in_network",
        }
        flowlines = flowlines.rename(columns=rename)

        flowlines["slope"] = clean_nhd_values(flowlines.get("slope"))

        # VAA smoothed elevations are in centimeters.
        for source, target in (
            ("minelevsmo", "min_elev_m"),
            ("maxelevsmo", "max_elev_m"),
        ):
            flowlines[target] = (
                clean_nhd_values(flowlines[source]) / 100.0
                if source in flowlines.columns
                else np.nan
            )

        flowlines["source_type"] = "nhdplus_hr"
        flowlines["has_catchment"] = (
            flowlines["source_id"].isin(kept_catchments).astype(int)
        )

        keep = [
            "source_id",
            "to_source_id",
            "dn_status",
            "dn_source_id",
            "source_type",
            "source_name",
            "ftype",
            "fcode",
            "flow_dir",
            "in_network",
            "has_catchment",
            "hydroseq",
            "dnhydroseq",
            "dnminorhyd",
            "level_path_id",
            "terminal_path_id",
            "start_flag",
            "terminal_flag",
            "divergence",
            "stream_order",
            "incremental_area_km2",
            "drainage_area_km2",
            "slope",
            "min_elev_m",
            "max_elev_m",
            "vpuid",
            "geometry",
        ]

        return flowlines[
            [column for column in keep if column in flowlines.columns]
        ].reset_index(drop=True)

    def _all_catchment_ids(self) -> set[str]:
        """Returns every catchment NHDPlusID in the sources (no geometry).

        Read attribute-only so a flowline whose catchment lies just outside
        the read bounding box is not mistaken for one with no catchment.
        """
        table = self._read(
            "catchment",
            columns=["nhdplusid"],
            read_geometry=False,
        )
        # A catchment without an NHDPlusID owns no flowline (see
        # _null_id_catchments); skip it here.
        ids = pd.to_numeric(table["nhdplusid"], errors="coerce").dropna()
        return set(to_id_string(ids))

    def _read_vaa(self, flowlines: gpd.GeoDataFrame) -> pd.DataFrame:
        """Returns VAA rows keyed by source_id for the whole source.

        The whole HU4 table is kept (not just the domain) so downstream
        links can be classified as outside_domain versus outside_source.
        If the flowline layer already carries VAA fields (for example an
        older merged web-service layer), those are used instead.
        """
        if {"hydroseq", "dnhydroseq"}.issubset(flowlines.columns):
            vaa = flowlines[
                [c for c in VAA_FIELDS if c in flowlines.columns]
                + ["source_id"]
            ].copy()
            vaa = pd.DataFrame(vaa.drop(columns="geometry", errors="ignore"))
        else:
            vaa = self._read(
                "vaa",
                columns=list(VAA_FIELDS),
                read_geometry=False,
            )
            vaa["source_id"] = to_id_string(vaa["nhdplusid"])

        if vaa["source_id"].duplicated().any():
            raise ValueError("Duplicate NHDPlusID values in VAA records.")

        if "vpuid" not in vaa.columns:
            vaa["vpuid"] = "unknown"

        vaa["vpuid"] = vaa["vpuid"].astype(str)

        for field in ("hydroseq", "dnhydroseq", "dnminorhyd"):
            if field in vaa.columns:
                vaa[field] = (
                    pd.to_numeric(vaa[field], errors="coerce")
                    .round()
                    .astype("Int64")
                )

        keys = vaa[["vpuid", "hydroseq"]].dropna()
        duplicated = keys.duplicated(keep=False)
        if duplicated.any():
            raise ValueError(
                f"{int(duplicated.sum())} VAA rows share a (VPUID, HydroSeq) "
                "key; downstream links would be ambiguous."
            )

        return vaa

    @staticmethod
    def _resolve_downstream(
        flowlines: gpd.GeoDataFrame,
        vaa: pd.DataFrame,
    ) -> gpd.GeoDataFrame:
        """Maps DnHydroSeq to a downstream source_id and classifies links.

        HydroSeq is only unique within a VPU, so links resolve on the
        (VPUID, HydroSeq) key. A DnHydroSeq not found within the same VPU
        is classified as outside_source (for example the Gallatin outlet,
        which drains into HU4 1003).
        """
        output = flowlines.copy()

        lookup = {
            (vpu, int(seq)): source_id
            for vpu, seq, source_id in zip(
                vaa["vpuid"],
                vaa["hydroseq"],
                vaa["source_id"],
            )
            if pd.notna(seq)
        }

        domain_ids = set(output["source_id"])
        vpu = (
            output["vpuid"].astype(str)
            if "vpuid" in output.columns
            else pd.Series("unknown", index=output.index)
        )

        dn_ids: list[str | None] = []
        status: list[str] = []

        for vpu_id, has_vaa, dn in zip(
            vpu,
            output["hydroseq"].notna(),
            output["dnhydroseq"],
        ):
            if not has_vaa:
                dn_ids.append(None)
                status.append("not_in_network")
                continue

            if pd.isna(dn) or int(dn) == 0:
                dn_ids.append(None)
                status.append("terminal")
                continue

            target = lookup.get((vpu_id, int(dn)))

            if target is None:
                dn_ids.append(None)
                status.append("outside_source")
            elif target in domain_ids:
                dn_ids.append(target)
                status.append("linked")
            else:
                dn_ids.append(target)
                status.append("outside_domain")

        output["dn_source_id"] = dn_ids
        output["dn_status"] = status
        output["to_source_id"] = np.where(
            output["dn_status"] == "linked",
            output["dn_source_id"],
            None,
        )

        return output

    @staticmethod
    def _find_external_inflows(
        vaa: pd.DataFrame,
        domain_ids: set[str],
    ) -> pd.DataFrame:
        """Finds flowlines outside the domain whose DnHydroSeq enters it.

        These are usually canals crossing a basin divide. In the Gallatin,
        Dell Ditch and Sloan Ditch carry Madison/Jefferson drainage area into
        the lower Gallatin, so TotDASqKm there is far larger than the
        Gallatin's own area. Reroute.py should not trust TotDASqKm
        downstream of these entry points for outlet or area checks.
        """
        lookup = {
            (vpu, int(seq)): source_id
            for vpu, seq, source_id in zip(
                vaa["vpuid"],
                vaa["hydroseq"],
                vaa["source_id"],
            )
            if pd.notna(seq)
        }

        outside = vaa[~vaa["source_id"].isin(domain_ids)].copy()
        outside["receiving_source_id"] = [
            lookup.get((vpu, int(dn))) if pd.notna(dn) and int(dn) else None
            for vpu, dn in zip(outside["vpuid"], outside["dnhydroseq"])
        ]

        inflows = outside[
            outside["receiving_source_id"].isin(domain_ids)
        ].copy()

        columns = [
            column
            for column in (
                "source_id",
                "receiving_source_id",
                "totdasqkm",
                "divergence",
            )
            if column in inflows.columns
        ]

        return inflows[columns].reset_index(drop=True)

    # ------------------------------------------------------------------
    # Waterbodies and points
    # ------------------------------------------------------------------

    def _prepare_waterbodies(
        self,
        footprint: Any,
        source_bbox: tuple[float, float, float, float],
    ) -> gpd.GeoDataFrame:
        """Selects domain waterbodies and keeps type fields.

        NHD FType: 390 LakePond, 436 Reservoir, 466 SwampMarsh, 378 Ice Mass.
        SwampMarsh is often the majority of waterbody features; Reroute.py
        should decide which types count toward waterbody fractions.
        """
        waterbodies = self._read(
            "waterbody",
            bbox=source_bbox,
            columns=["nhdplusid", "permanent_identifier", "gnis_name",
                     "ftype", "fcode", "areasqkm"],
            required=False,
        )

        if waterbodies.empty:
            return waterbodies

        # Clip to the catchment footprint so waterbody fractions are exact.
        # Original areas are kept for reference.
        waterbodies = waterbodies[
            shapely.intersects(footprint, waterbodies.geometry.values)
        ].copy()
        waterbodies["source_area_km2"] = waterbodies.geometry.area / 1e6
        waterbodies.geometry = shapely.intersection(
            waterbodies.geometry.values,
            footprint,
        )
        waterbodies = waterbodies[
            ~waterbodies.geometry.is_empty
            & waterbodies.geometry.geom_type.isin(
                ("Polygon", "MultiPolygon", "GeometryCollection")
            )
        ].copy()
        waterbodies.geometry = waterbodies.geometry.apply(polygonal_part)
        waterbodies = waterbodies[waterbodies.geometry.area > 0].copy()
        waterbodies["clipped"] = (
            waterbodies.geometry.area / 1e6
            < waterbodies["source_area_km2"] * 0.999
        ).astype(int)

        if "nhdplusid" in waterbodies.columns:
            waterbodies["waterbody_id"] = to_id_string(
                waterbodies["nhdplusid"]
            )
        else:
            waterbodies["waterbody_id"] = (
                waterbodies["permanent_identifier"].astype(str)
            )

        waterbodies = waterbodies.rename(columns={"gnis_name": "source_name"})
        waterbodies["source_type"] = "nhdplus_hr"

        keep = ["waterbody_id", "source_name", "ftype", "fcode",
                "source_area_km2", "clipped", "source_type", "geometry"]

        return waterbodies[
            [column for column in keep if column in waterbodies.columns]
        ].reset_index(drop=True)

    def _prepare_points(
        self,
        logical: str,
        footprint: Any,
        source_bbox: tuple[float, float, float, float],
        keep: tuple[str, ...],
    ) -> gpd.GeoDataFrame:
        """Selects optional point layers (sinks, junctions) in the domain."""
        points = self._read(logical, bbox=source_bbox, required=False)

        if points.empty:
            return points

        # covers, not contains: outlet junctions sit on the boundary.
        points = points[
            shapely.covers(footprint, points.geometry.values)
        ].copy()

        if "nhdplusid" in points.columns:
            points["nhdplusid"] = to_id_string(points["nhdplusid"])

        columns = [column for column in keep if column in points.columns]

        return points[columns + ["geometry"]].reset_index(drop=True)

    # ------------------------------------------------------------------
    # QA and outputs
    # ------------------------------------------------------------------

    def _make_report(
        self,
        layers: dict[str, gpd.GeoDataFrame],
    ) -> dict[str, Any]:
        """Builds a JSON-compatible preparation QA report."""
        flowlines = layers["prepared_flowlines"]
        catchments = layers["prepared_catchments"]
        huc12s = layers["prepared_huc12"]

        domain_area = float(self.domain_area_km2)
        catchment_area = float(catchments.geometry.area.sum()) / 1e6

        flowline_ids = set(flowlines["source_id"])

        flowline_catchments = catchments["source_fc"] == "flowline"
        orphan_flowline_catchments = int(
            (
                flowline_catchments
                & ~catchments["source_id"].isin(flowline_ids)
            ).sum()
        )

        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "domain_type": self.config.domain_type,
            "outlet_huc12": self.config.outlet_huc12,
            "domain_layer": self.config.to_dict()["domain_layer"],
            "whole_hu4": self.config.whole_hu4,
            "point_method": self.config.point_method,
            "hu4_codes": list(self.config.hu4_codes),
            "sources": [str(path) for path in self.sources],
            "source_urls": self.source_urls,
            "layer_counts": {
                name: int(len(gdf)) for name, gdf in layers.items()
            },
            "domain_area_km2": round(domain_area, 3),
            "catchment_area_km2": round(catchment_area, 3),
            "catchment_area_difference_pct": (
                round(
                    100.0 * (catchment_area - domain_area) / domain_area,
                    3,
                )
                if domain_area
                else None
            ),
            "huc12_reference_count": int(len(huc12s)),
            "outlet_huc12_count": int(
                huc12s["is_outlet_huc12"].sum()
                if "is_outlet_huc12" in huc12s.columns
                else 0
            ),
            "flowline_selection": self.flowline_selection,
            "catchment_source_fc_counts": {
                str(k): int(v)
                for k, v in catchments["source_fc"].value_counts().items()
            },
            "flowline_dn_status_counts": {
                str(k): int(v)
                for k, v in flowlines["dn_status"].value_counts().items()
            },
            "flowlines_without_catchment": int(
                (flowlines["has_catchment"] == 0).sum()
            ),
            "flowline_catchments_missing_flowline": orphan_flowline_catchments,
            "null_id_catchments_as_sinks": self.null_id_sinks,
        }

        if "ftype" in flowlines.columns:
            report["flowline_ftype_counts"] = {
                str(k): int(v)
                for k, v in flowlines["ftype"].value_counts().items()
            }

        leaving = flowlines[
            flowlines["dn_status"].isin(("outside_domain", "outside_source"))
        ]
        report["flowlines_leaving_domain"] = leaving["source_id"].tolist()

        report["external_inflow_count"] = int(len(self.external_inflows))
        # Max, not sum: parallel canals often carry the same upstream area.
        report["external_inflow_max_drainage_area_km2"] = (
            round(float(self.external_inflows["totdasqkm"].max()), 3)
            if "totdasqkm" in self.external_inflows.columns
            else None
        )

        return report

    def _write_report_and_snapshot(self, report: dict[str, Any]) -> None:
        """Writes the QA JSON and a TOML snapshot of the configuration."""
        self.config.qa_dir.mkdir(parents=True, exist_ok=True)

        (self.config.qa_dir / "prepared_domain_qa.json").write_text(
            json.dumps(report, indent=2),
            encoding="utf-8",
        )

        self.external_inflows.to_csv(
            self.config.qa_dir / "external_inflows.csv",
            index=False,
        )

        snapshot = self.config.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        snapshot["source_urls"] = report["source_urls"]
        snapshot["sources"] = report["sources"]

        write_toml(
            snapshot,
            self.config.output_dir / "prepared_domain_config.toml",
        )


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Prepares the full Gallatin domain from the HU4 1002 archive."""
    # config = NHDPlusHRConfig(
    #     outlet_huc12="100200081401",  # Logan HUC12
    #     output_dir=Path(
    #         r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
    #         r"\PRMS_Gallatin\Domain_Builder\Logan"
    #     ),
    #     gpkg_name="nhdhr.gpkg",
    #     source_dir=Path(
    #         r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
    #         r"\PRMS_Gallatin\Domain_Builder\Logan\Source_Data"
    #     ),
    # )

    # Whole-HU4 alternative (one HU4 per domain, for a statewide build):

    config = NHDPlusHRConfig(
        whole_hu4=True,
        hu4_codes=("1002",),
        output_dir=r"C:\Users\CND367\Documents\PRMS\MIHMS_gdb",
        gpkg_name="nhdhr.gpkg",
        source_dir=r"C:\Users\CND367\Documents\Python_Scripts\PRMS\PRMS_Gallatin\Domain_Builder\cache",
    )

    # Watershed-polygon alternative:
    #
    # config = NHDPlusHRConfig(
    #     output_dir=..., gpkg_name="nhdhr.gpkg", source_dir=...,
    #     domain_layer=(
    #         r"C:\...\Domain_Builder\HUC8", "nhdhr.gpkg", "gallatin_logan"
    #     ),
    #     hu4_codes=("1002",),
    #     point_method="centroid",
    # )

    report = NHDPlusHRPreparer(config).run()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()