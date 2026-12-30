"""Run the HRU_Stats workflow.

Steps (switch any of them off in RUN):

    1. create_parquet  copy the HRU feature class attributes to a parquet
    2. terrain         hru_elev, hru_slope, hru_aspect
    3. land_cover      cov_type, covden_*, interception, imperviousness
    4. merge_soils     merge the state gSSURGO databases, clipped to the HRUs
    5. soils           soil_moist_max, soil_rechr_max_frac, soil_type; uses
                       the land_cover results, so rerun it after land_cover
    6. join_layer      join the parquet back onto the HRU polygons

Run ``build_domain_tables.py`` first: it writes the ``prms_hrus`` layer read
here, and its settings hold the domain paths.

Each stats module receives ``parquet_path`` in its config and appends its
results to that parquet through ``utils.StatsAppender``.

Keep ``create_parquet`` off when rerunning a single stats module: creating
the parquet again discards everything appended so far.
"""

from __future__ import annotations

from pathlib import Path

from build_domain_tables import DOMAIN_DIR, OUTPUT_DIR as TABLES_DIR
from utils import HruLayerJoiner, HruParquetBuilder

# Source rasters and soils (DEM, LANDFIRE, gSSURGO).
DOMAIN = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal\HRU_Stats")
Rasters = Path(r"C:\Users\CND367\Documents\PRMS\rasters")

# Unzip the LANDFIRE EVT and EVC downloads in this folder; subfolders are fine.
LANDFIRE_DIR = DOMAIN / "LANDFIRE"
LANDFIRE_YEAR = 2025

# LANDFIRE has no impervious layer, so that still comes from NLCD. None
# estimates it from LANDFIRE's developed classes instead.
IMPERVIOUS_DIR: Path | None = DOMAIN / "NLCD"
IMPERVIOUS_YEAR = 2025

# State gSSURGO databases, in priority order: where two have data for the
# same cell, the first one is used. Add or remove states here.
GSSURGO_GDBS = (
    DOMAIN / "gSSURGO" / "gSSURGO_MT.gdb",
    DOMAIN / "gSSURGO" / "gSSURGO_WY.gdb",
)
GSSURGO_MERGED_DIR = DOMAIN / "gSSURGO" / "merged"

# How deep soil_moist_max reaches: "vegetation" uses a root depth for each
# cover type, "field" uses gSSURGO rootznaws whatever the vegetation.
SOIL_STORAGE_METHOD = "vegetation"

# Root depth in inches: 0 bare, 1 grass, 2 shrub, 3 deciduous, 4 conifer.
ROOT_DEPTH_IN = {0: 10.0, 1: 18.0, 2: 18.0, 3: 28.0, 4: 36.0}

HRU_GPKG = TABLES_DIR / "prms_domain.gpkg"
HRU_LAYER = "prms_hrus"

STATS_DIR = DOMAIN_DIR / "HRU_Stats"
PARQUET_PATH = STATS_DIR / "hru_stats.parquet"

OUTPUT_LAYER = "model_hrus_prms"

RUN = {
    "create_parquet": True,
    "terrain": True,
    "land_cover": True,
    "merge_soils": True,  # only needed again if the HRUs or databases change
    "soils": True,
    "join_layer": True,
}


def run_terrain() -> None:
    """Appends terrain statistics to the parquet."""
    from terrain_stats import HruTerrainStats, TerrainStatsConfig

    HruTerrainStats(
        TerrainStatsConfig(
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            parquet_path=PARQUET_PATH,
            # Raw 10 m DEM in meters, the one Domain_Builder uses.
            dem_path=Rasters / "Gallatin_10mDEM.tif",
            elevation_scale_to_m=1,
            elev_units=1,
        )
    ).run()


def run_land_cover() -> None:
    """Appends land-cover statistics to the parquet."""
    from landcover_stats import HruLandCoverStats, LandCoverConfig

    impervious_path = None
    if IMPERVIOUS_DIR is not None:
        found = [
            p for p in IMPERVIOUS_DIR.iterdir()
            if p.suffix.lower() in (".tif", ".tiff")
            and str(IMPERVIOUS_YEAR) in p.name
            and ("fctimp" in p.name.lower()
                 or "fractional" in p.name.lower())]
        if len(found) != 1:
            raise FileNotFoundError(
                f"Expected one {IMPERVIOUS_YEAR} Fractional Impervious raster "
                f"in {IMPERVIOUS_DIR}, found {[p.name for p in found]}.")
        impervious_path = found[0]

    HruLandCoverStats(
        LandCoverConfig(
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            parquet_path=PARQUET_PATH,
            landfire_dir=LANDFIRE_DIR,
            year=LANDFIRE_YEAR,
            impervious_path=impervious_path,
        )
    ).run()


def run_merge_soils() -> None:
    """Merges the state gSSURGO databases into one clipped input set."""
    from gssurgo_merge import GssurgoMergeConfig, GssurgoMerger

    GssurgoMerger(
        GssurgoMergeConfig(
            gdb_paths=GSSURGO_GDBS,
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            output_dir=GSSURGO_MERGED_DIR,
        )
    ).run()


def run_soils() -> None:
    """Appends soil statistics to the parquet."""
    from soils_stats import HruSoilStats, SoilsConfig

    HruSoilStats(
        SoilsConfig(
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            parquet_path=PARQUET_PATH,
            gssurgo_merged_dir=GSSURGO_MERGED_DIR,
            storage_method=SOIL_STORAGE_METHOD,
            root_depth_in=ROOT_DEPTH_IN,
        )
    ).run()


def main() -> None:
    """Runs the enabled steps in order."""
    if RUN["create_parquet"]:
        HruParquetBuilder(
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            parquet_path=PARQUET_PATH,
        ).create(overwrite=True)

    if RUN["terrain"]:
        run_terrain()

    if RUN["land_cover"]:
        run_land_cover()

    if RUN["merge_soils"]:
        run_merge_soils()

    if RUN["soils"]:
        run_soils()

    if RUN["join_layer"]:
        HruLayerJoiner(
            parquet_path=PARQUET_PATH,
            hru_gpkg_path=HRU_GPKG,
            hru_layer=HRU_LAYER,
            # Own file: build_domain_tables.py replaces prms_domain.gpkg.
            output_gpkg_path=STATS_DIR / "hru_parameters.gpkg",
            output_layer=OUTPUT_LAYER,
            csv_path=STATS_DIR / "hru_parameters.csv",
        ).run()


if __name__ == "__main__":
    main()