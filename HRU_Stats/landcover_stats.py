"""Calculate PRMS land-cover parameters for every HRU from LANDFIRE.

Appends one row per HRU to the HRU stats parquet (through
``utils.StatsAppender``), keyed by ``catchment_id``.

Inputs
    LANDFIRE EVC   Existing Vegetation Cover: lifeform and percent cover
    LANDFIRE EVT   Existing Vegetation Type, with its attribute table
    NLCD Fractional Impervious Surface (optional; LANDFIRE has no equivalent)

PRMS parameters appended:

    cov_type           dominant vegetation: 0 bare, 1 grasses, 2 shrubs,
                       3 deciduous trees, 4 coniferous trees
    covden_sum         summer vegetation cover density (0-1)
    covden_win         winter vegetation cover density (0-1)
    snow_intcp         winter snow interception storage capacity (inches)
    srain_intcp        summer rain interception storage capacity (inches)
    wrain_intcp        winter rain interception storage capacity (inches)
    hru_percent_imperv impervious fraction of the HRU (0-1)

How the values are made:

    * Each cell gets a PRMS cover type and a percent cover (see
      ``landfire.py``). Open water is left out.
    * cov_type is the type covering the most land cells.
    * covden_sum is the cover of the dominant lifeform averaged over all land
      cells, so cells without it count as zero. For tree types that is the
      share of the HRU under tree canopy, conifer and deciduous together.
    * covden_win is covden_sum times a per-type winter factor.
    * Interception capacities come from ``vegetation_defaults`` by cov_type.
    * hru_percent_imperv is the mean of the NLCD impervious raster, or, if
      there is none, a typical value for each LANDFIRE developed class.

Param_Builder/parameter_settings.toml is applied after this and has the last
word on anything it names. The interception and winter values below are the
same National Hydrologic Model (NHM) medians used there.

QA columns (prefixed ``land_cover_`` in the parquet): dominant_evt_code and
_name, tree/shrub/herb cover over the HRU (percent), imperv_mean_pct, cell
counts, frac_* shares, frac_evt_evc_mismatch, and qa_flag.

Optional output: if ``output_dir`` is set, a
``hru_land_cover_stats_summary.json`` QA summary is written there.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))

from landfire import (  # noqa: E402
    CLASS_COVER,
    CLASS_IMPERVIOUS,
    COV_BARE,
    COV_CONIFER,
    COV_DECIDUOUS,
    COV_GRASS,
    COV_SHRUB,
    EXCLUDED,
    INVALID,
    classify_cells,
    find_landfire_raster,
    load_evt_table,
    tree_types,
)
from utils import (  # noqa: E402
    StatsAppender,
    check_hru_keys,
    load_hrus,
    read_hru_values,
)

GROUP_NAME = "land_cover"

PARAMETER_COLUMNS = (
    "cov_type",
    "covden_sum",
    "covden_win",
    "snow_intcp",
    "srain_intcp",
    "wrain_intcp",
    "hru_percent_imperv",
)

TREES = (COV_DECIDUOUS, COV_CONIFER)

# Keyed by cov_type. Interception (inches) and the grass and shrub winter
# factors are NHM medians; see Param_Builder/parameter_settings.toml. The
# tree winter factors are starting choices.
DEFAULT_VEGETATION_PARAMETERS: dict[int, dict[str, float]] = {
    COV_BARE: {
        "covden_win_factor": 1.0,
        "snow_intcp": 0.002,
        "srain_intcp": 0.001,
        "wrain_intcp": 0.001,
    },
    COV_GRASS: {
        "covden_win_factor": 0.07,
        "snow_intcp": 0.025,
        "srain_intcp": 0.023,
        "wrain_intcp": 0.023,
    },
    COV_SHRUB: {
        "covden_win_factor": 0.20,
        "snow_intcp": 0.037,
        "srain_intcp": 0.035,
        "wrain_intcp": 0.035,
    },
    COV_DECIDUOUS: {
        "covden_win_factor": 0.5,
        "snow_intcp": 0.078,
        "srain_intcp": 0.047,
        "wrain_intcp": 0.047,
    },
    COV_CONIFER: {
        "covden_win_factor": 1.0,
        "snow_intcp": 0.078,
        "srain_intcp": 0.047,
        "wrain_intcp": 0.047,
    },
}


class LandCoverConfig:
    """Stores land-cover statistics settings.

    Args:
        hru_gpkg_path: Datasource containing the HRU polygon layer.
        parquet_path: HRU stats parquet created by ``HruParquetBuilder``.
        landfire_dir: Folder holding the unzipped LANDFIRE EVT and EVC
            downloads (subfolders are searched).
        year: LANDFIRE version year, used to pick the files.
        hru_layer: HRU polygon layer name.
        impervious_path: NLCD Fractional Impervious raster, or None to
            estimate imperviousness from LANDFIRE's developed classes.
        evt_path: Optional explicit EVT raster.
        evc_path: Optional explicit EVC raster.
        evt_table_path: Optional explicit EVT attribute table (CSV).
        mixed_tree_type: cov_type (3 or 4) for mixed evergreen-deciduous
            forest that is not riparian, and for trees without a tree EVT.
        vegetation_defaults: Winter factor and interception per cov_type.
        min_cells_warn: HRUs with fewer valid cells are flagged.
        water_fraction_warn: Open-water fraction at or above which an HRU is
            flagged as mostly water.
        strict: Raise if any HRU has no valid land-cover cells.
        output_dir: Optional folder for the QA summary JSON.
    """

    def __init__(
        self,
        hru_gpkg_path: Path,
        parquet_path: Path,
        landfire_dir: Path,
        year: int = 2025,
        hru_layer: str = "prms_hrus",
        impervious_path: Path | None = None,
        evt_path: Path | None = None,
        evc_path: Path | None = None,
        evt_table_path: Path | None = None,
        mixed_tree_type: int = COV_CONIFER,
        vegetation_defaults: dict[int, dict[str, float]] | None = None,
        min_cells_warn: int = 4,
        water_fraction_warn: float = 0.5,
        strict: bool = True,
        output_dir: Path | None = None,
    ) -> None:
        """Initializes and validates settings."""
        self.hru_gpkg_path = Path(hru_gpkg_path)
        self.parquet_path = Path(parquet_path)
        self.landfire_dir = Path(landfire_dir)
        self.year = int(year)
        self.hru_layer = str(hru_layer)
        self.impervious_path = (
            Path(impervious_path) if impervious_path else None)
        self.evt_path = Path(evt_path) if evt_path else None
        self.evc_path = Path(evc_path) if evc_path else None
        self.evt_table_path = evt_table_path
        self.mixed_tree_type = int(mixed_tree_type)
        self.vegetation_defaults = {
            int(k): dict(v)
            for k, v in (
                vegetation_defaults or DEFAULT_VEGETATION_PARAMETERS
            ).items()
        }
        self.min_cells_warn = int(min_cells_warn)
        self.water_fraction_warn = float(water_fraction_warn)
        self.strict = bool(strict)
        self.output_dir = Path(output_dir) if output_dir else None

        if self.mixed_tree_type not in TREES:
            raise ValueError("mixed_tree_type must be 3 or 4.")

        missing = set(range(5)) - set(self.vegetation_defaults)
        if missing:
            raise ValueError(
                f"vegetation_defaults is missing cov_type {sorted(missing)}.")


class HruLandCoverStats:
    """Computes PRMS land-cover parameters for every HRU."""

    def __init__(self, config: LandCoverConfig) -> None:
        """Initializes the calculator."""
        self.config = config

    def resolve_rasters(self) -> dict[str, Path]:
        """Locates the input rasters."""
        cfg = self.config
        paths = {
            "evt": cfg.evt_path
            or find_landfire_raster(cfg.landfire_dir, cfg.year, "EVT"),
            "evc": cfg.evc_path
            or find_landfire_raster(cfg.landfire_dir, cfg.year, "EVC"),
        }
        if cfg.impervious_path:
            paths["impervious"] = cfg.impervious_path

        for label, path in paths.items():
            if not path.exists():
                raise FileNotFoundError(f"{label} raster missing: {path}")
        return paths

    def run(self) -> pd.DataFrame:
        """Computes land-cover parameters and appends them to the parquet.

        Returns:
            The land-cover table that was appended (before prefixing).

        Raises:
            FileNotFoundError: If a raster cannot be found.
            ValueError: If the rasters do not line up or hold unknown codes,
                an HRU has no valid land cover (strict mode), or the HRU
                layer no longer matches the parquet.
        """
        cfg = self.config
        rasters = self.resolve_rasters()
        evt_table, table_name = load_evt_table(
            cfg.landfire_dir, cfg.year, cfg.evt_table_path)

        for label, path in rasters.items():
            tqdm.write(f"{label}: {path.name}")
        if "impervious" not in rasters:
            tqdm.write("impervious: estimated from LANDFIRE developed classes")

        hrus = load_hrus(cfg.hru_gpkg_path, cfg.hru_layer)
        check_hru_keys(hrus)

        table = self.calculate(hrus, rasters, evt_table)

        StatsAppender(cfg.parquet_path, GROUP_NAME).append(
            table=table,
            parameter_columns=PARAMETER_COLUMNS,
            inputs={
                "source": f"LANDFIRE {cfg.year}",
                **{label: path.name for label, path in rasters.items()},
                "evt_table": table_name,
                "impervious_source": (
                    "raster" if "impervious" in rasters
                    else f"class values {CLASS_IMPERVIOUS}"),
                "mixed_tree_type": str(cfg.mixed_tree_type),
                "class_cover_pct": json.dumps(CLASS_COVER),
                "vegetation_defaults": json.dumps(cfg.vegetation_defaults),
            },
            hrus=hrus,
        )

        self._write_summary(table, rasters, hrus)
        return table

    def calculate(
        self,
        hrus: Any,
        rasters: dict[str, Path],
        evt_table: pd.DataFrame,
    ) -> pd.DataFrame:
        """Calculates land-cover parameters for each HRU polygon."""
        leaf = tree_types(evt_table, self.config.mixed_tree_type)
        known_evt = evt_table.index.to_numpy()
        names = evt_table["EVT_NAME"].to_dict()
        unknown: dict[str, set[int]] = {"EVT": set(), "EVC": set()}
        records: list[dict[str, Any]] = []

        sources = {k: rasterio.open(path) for k, path in rasters.items()}
        try:
            for label, source in sources.items():
                if source.crs is None or not source.crs.is_projected:
                    raise ValueError(
                        f"{label} raster must be in a projected CRS.")
            self._check_grids(sources["evt"], sources["evc"])

            projected = {
                label: hrus.to_crs(source.crs).geometry
                for label, source in sources.items()
            }
            # One projection for both, so their cells pair up exactly.
            projected["evt"] = projected["evc"]

            for i in tqdm(range(len(hrus)), desc="HRU land cover", unit="HRU"):
                values, flags = {}, []
                for label, source in sources.items():
                    values[label], flag = read_hru_values(
                        source, projected[label].iloc[i])
                    if flag != "ok":
                        flags.append(f"{label}:{flag}")

                evt, evc = values["evt"], values["evc"]
                if evt.size != evc.size:
                    raise ValueError(
                        f"hru_id {hrus['hru_id'].iloc[i]} reaches past the "
                        "edge of the EVT or EVC raster.")

                cov, cover, mismatch = classify_cells(
                    evt, evc, leaf, self.config.mixed_tree_type)

                odd = (cov == INVALID) & (evc > 0)
                unknown["EVC"].update(evc[odd].astype(int).tolist())
                odd = (evt > 0) & ~np.isin(evt, known_evt)
                unknown["EVT"].update(evt[odd].astype(int).tolist())

                record = {
                    "hru_id": int(hrus["hru_id"].iloc[i]),
                    "catchment_id": str(hrus["catchment_id"].iloc[i]),
                    **self._summarize(
                        evt, evc, cov, cover, mismatch,
                        values.get("impervious"), names, flags),
                }
                records.append(record)
        finally:
            for source in sources.values():
                source.close()

        for product, codes in unknown.items():
            if codes:
                raise ValueError(
                    f"{product} codes {sorted(codes)[:20]} are not in the "
                    f"LANDFIRE {self.config.year} tables. Check that the "
                    "raster and the year match, and that EVT and EVC are "
                    "not swapped.")

        table = pd.DataFrame(records)
        missing = table[table["n_lc_cells"] == 0]
        if not missing.empty and self.config.strict:
            raise ValueError(
                f"{len(missing):,} HRU(s) have no valid land-cover cells, "
                f"e.g. hru_id {missing['hru_id'].head(10).tolist()}. They "
                "may lie outside the LANDFIRE raster. Set strict=False to "
                "continue.")

        return table.sort_values("hru_id").reset_index(drop=True)

    @staticmethod
    def _check_grids(evt: Any, evc: Any) -> None:
        """Raises unless EVT and EVC cells coincide."""
        a, b = evt.transform, evc.transform
        columns, rows = (b.c - a.c) / a.a, (b.f - a.f) / a.e
        if (
            evt.crs != evc.crs
            or not np.allclose((a.a, a.e), (b.a, b.e))
            or abs(columns - round(columns)) > 0.01
            or abs(rows - round(rows)) > 0.01
        ):
            raise ValueError(
                "EVT and EVC are not on the same grid. Use both as "
                "downloaded, without reprojecting or resampling.")

    def _summarize(
        self,
        evt: np.ndarray,
        evc: np.ndarray,
        cov: np.ndarray,
        cover: np.ndarray,
        mismatch: np.ndarray,
        impervious: np.ndarray | None,
        names: dict[int, str],
        flags: list[str],
    ) -> dict[str, Any]:
        """Turns one HRU's cells into parameters and QA values."""
        valid = cov != INVALID
        land = cov >= 0
        n_valid, n_land = int(valid.sum()), int(land.sum())

        def share(cells: np.ndarray) -> float:
            return float(cells.sum() / n_valid) if n_valid else np.nan

        def mean_cover(types: tuple[int, ...]) -> float:
            cells = np.isin(cov, types)
            return float(cover[cells].sum() / n_land) if n_land else 0.0

        if n_land:
            cov_type = int(np.bincount(cov[land], minlength=5).argmax())
        else:
            cov_type = COV_BARE
            flags.append("no_land_cells")

        densities = {
            "tree": mean_cover(TREES),
            "shrub": mean_cover((COV_SHRUB,)),
            "herb": mean_cover((COV_GRASS,)),
        }
        lifeform = {
            COV_GRASS: "herb", COV_SHRUB: "shrub",
            COV_DECIDUOUS: "tree", COV_CONIFER: "tree"}.get(cov_type)
        covden_sum = densities[lifeform] if lifeform else 0.0
        defaults = self.config.vegetation_defaults[cov_type]

        if impervious is None:
            paved = sum(
                value * (evc == code).sum()
                for code, value in CLASS_IMPERVIOUS.items())
            imperv, n_imperv = (paved / n_valid if n_valid else 0.0), n_valid
        else:
            # Codes above 100 are nodata.
            cells = impervious[(impervious >= 0) & (impervious <= 100)]
            n_imperv = int(cells.size)
            imperv = float(cells.mean() / 100.0) if n_imperv else 0.0
            if not n_imperv:
                flags.append("impervious_missing")

        water = share(cov == EXCLUDED)
        if n_valid == 0:
            flags.append("no_valid_land_cover")
        elif n_valid < self.config.min_cells_warn:
            flags.append("few_cells")
        if water >= self.config.water_fraction_warn:
            flags.append("mostly_water")
        if share(mismatch) > 0.25:
            flags.append("evt_evc_mismatch")

        codes, counts = np.unique(evt[valid & (evt > 0)], return_counts=True)
        dominant = int(codes[counts.argmax()]) if codes.size else None

        return {
            "cov_type": cov_type,
            "covden_sum": covden_sum,
            "covden_win": covden_sum * defaults["covden_win_factor"],
            "snow_intcp": float(defaults["snow_intcp"]),
            "srain_intcp": float(defaults["srain_intcp"]),
            "wrain_intcp": float(defaults["wrain_intcp"]),
            "hru_percent_imperv": float(imperv),
            "dominant_evt_code": dominant,
            "dominant_evt_name": names.get(dominant),
            "tree_cover_pct": densities["tree"] * 100.0,
            "shrub_cover_pct": densities["shrub"] * 100.0,
            "herb_cover_pct": densities["herb"] * 100.0,
            "imperv_mean_pct": float(imperv) * 100.0,
            "n_lc_cells": n_valid,
            "n_land_cells": n_land,
            "n_imperv_cells": n_imperv,
            "frac_water": water,
            "frac_bare": share(cov == COV_BARE),
            "frac_grass": share(cov == COV_GRASS),
            "frac_shrub": share(cov == COV_SHRUB),
            "frac_deciduous": share(cov == COV_DECIDUOUS),
            "frac_conifer": share(cov == COV_CONIFER),
            "frac_developed": share((evc >= 13) & (evc <= 25)),
            "frac_evt_evc_mismatch": share(mismatch),
            "qa_flag": ";".join(dict.fromkeys(flags)) or "ok",
        }

    def _write_summary(
        self, table: pd.DataFrame, rasters: dict[str, Path], hrus: Any
    ) -> None:
        """Prints a QA summary and optionally writes it as JSON."""
        area = hrus.set_index("hru_id").geometry.area.reindex(table["hru_id"])
        percent = (
            area.groupby(table["cov_type"].to_numpy()).sum()
            / area.sum() * 100.0)
        summary = {
            "source": f"LANDFIRE {self.config.year}",
            "rasters": {k: v.name for k, v in rasters.items()},
            "n_hrus": int(len(table)),
            "cov_type_counts": {
                str(k): int(v)
                for k, v in table["cov_type"].value_counts(
                    sort=False).sort_index().items()},
            "cov_type_area_pct": {
                str(k): round(float(v), 1) for k, v in percent.items()},
            "mean_covden_sum_by_cov_type": {
                str(k): round(float(v), 3)
                for k, v in table.groupby(
                    "cov_type")["covden_sum"].mean().items()},
            "hru_percent_imperv_area_mean": float(
                np.average(table["hru_percent_imperv"], weights=area)),
            "qa_flag_counts": {
                str(k): int(v)
                for k, v in table["qa_flag"].value_counts().items()},
        }

        tqdm.write(
            f"Land cover: {summary['n_hrus']:,} HRUs. "
            f"cov_type area (%): {summary['cov_type_area_pct']}. "
            f"Mean covden_sum: {summary['mean_covden_sum_by_cov_type']}. "
            f"QA flags: {summary['qa_flag_counts']}")

        if self.config.output_dir is None:
            return
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        (
            self.config.output_dir / "hru_land_cover_stats_summary.json"
        ).write_text(json.dumps(summary, indent=2), encoding="utf-8")