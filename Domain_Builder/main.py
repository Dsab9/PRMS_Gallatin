r"""Run the full domain-builder workflow from one place.

Stages, in order:

    1. prepare   NHD_PlusHR.py          HU4 archive -> prepared_* layers
    2. refactor  Refactor_Flowlines.py  natural network + catchment routing
    3. reroute   Reroute.py             segments, catchments, HRUs
    4. orphans   Route_Orphans.py       route remaining orphan catchments
    5. finalize  Finalize_Routing.py    ditch pieces as HRUs, HUC12
                                        integrity, one routing tree
    6. plots     Plotting.py            QA maps

The routing database (MIHMS_routing/build_database.py) is built separately
from the finalized domain_catchments, where ditch pieces are already routing
units.

Edit the settings section below, set the stage switches, and run:

    python main.py

Each stage reads the previous stage's layers from the same GeoPackage, so
stages can be rerun on their own (for example, only orphans and plots after
changing the sink buffer). Each module still writes its own QA report and
TOML snapshot; this script also writes ``domain_qa/main_run.toml`` with the
stages run, their timings, and the headline QA numbers.
"""

from __future__ import annotations

import importlib
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

# Shared helpers first: configures the conda PROJ directory before any
# GIS library is imported by the stage modules.
from utils import write_toml


# =============================================================================
# Settings
# =============================================================================

# ---------------------------------------------------------------------------
# Stage switches
# ---------------------------------------------------------------------------

RUN_PREPARE = True
RUN_REFACTOR = True
RUN_REROUTE = True
RUN_ORPHANS = True
RUN_FINALIZE = True
RUN_PLOTS = True

# Stop at the first failed stage (True), or report it and continue (False).
STOP_ON_ERROR = True

# ---------------------------------------------------------------------------
# Paths (folder and file name kept separate)
# ---------------------------------------------------------------------------

# Working folder and GeoPackage shared by every stage.
DATA_DIR = Path(r"C:\Users\CND367\Documents\PRMS\Upper_Gal")
GPKG_NAME = "upper_gal_domain.gpkg"

# Folder holding (or receiving) the NHDPlus HR HU4 archive(s).
SOURCE_DIR = Path(r"C:\Users\CND367\Documents\PRMS\shapefiles\NHDPlus_HR_UG")
HU4_CODES = ("1002",)

# Rasters. The flow direction should come from a DEM that is not burned
# with NHD lines; the sink test needs the raw (unfilled) DEM.
RASTER_DIR = Path(r"C:\Users\CND367\Documents\PRMS\rasters")
FLOW_DIRECTION_NAME = "Gallatin_10m_flowdir.tif"
FLOW_DIRECTION_ENCODING = "esri"
RAW_DEM_NAME = "Gallatin_10mDEM.tif"


# ---------------------------------------------------------------------------
# Domain: set exactly one of DOMAIN_LAYER or OUTLET_HUC12
# ---------------------------------------------------------------------------

# Watershed polygon as (folder, file_name, layer_name).
DOMAIN_LAYER: tuple[Path, str, str] | None = None
DOMAIN_QUERY: str | None = None

# Or: every HUC12 upstream of this outlet HUC12.
#   Upper Gallatin (USGS 06043500 near Gallatin Gateway): 100200080507
#   Logan gage:                                           100200081401
#   Whole Gallatin:                                       100200081403
OUTLET_HUC12: str | None = "100200080507"

# Outlet flowline (NHDPlusID). 23002900012900 is the Gallatin River reach
# holding USGS 06043500. Setting it gives the PRMS domain exactly one outlet
# and stops the refactor stage if that reach is missing. None treats every
# natural network end above the module's size limit as an outlet. Change or
# clear this whenever the domain changes.
OUTLET_SOURCE_ID: str | None = "23002900012900"

POINT_METHOD = "centroid"

# ---------------------------------------------------------------------------
# Refactor flowlines
# ---------------------------------------------------------------------------

REMOVE_ARTIFICIAL = True
REMOVE_CANAL_FED = True
DROP_DIVERGENCE_BRANCHES = True
CONNECT_MAPPED_SINKS = True
PRESERVE_DITCH_ROUTING = True
TRACE_NO_DOWNSTREAM = True
RECONNECT_METHODS = ("passthrough", "dem_trace", "extension")
DEM_MAX_TRACE_M = 10000.0
FORCE_NATURAL_IDS: tuple[str, ...] = ()
FORCE_ARTIFICIAL_IDS: tuple[str, ...] = ()

# ---------------------------------------------------------------------------
# Reroute
# ---------------------------------------------------------------------------

ADD_REPAIR_LENGTH = True
EXTEND_SEGMENT_GEOMETRY = True
WATERBODY_FTYPES = (390, 436)  # LakePond, Reservoir

# ---------------------------------------------------------------------------
# Route orphans
# ---------------------------------------------------------------------------

SINK_ELEVATION_BUFFER_M: float | None = 1.0
WRITE_LABEL_RASTER = True

# Ditch piece consolidation (after orphan routing, using the final routing).
CONSOLIDATE_DITCH_PIECES = True
MERGE_EQUIVALENT_PIECES = 3     # receivers within this many catchments
MIN_PIECE_AREA_HA = 10.0        # then merge pieces smaller than this

# ---------------------------------------------------------------------------
# Finalize routing
# ---------------------------------------------------------------------------

# Ditch pieces become HRUs (<parent>_01.._99); False keeps ditches whole.
PIECES_AS_HRUS = True
# Re-route units that leave their HUC12 anywhere but its WBD ToHUC.
ENFORCE_HUC12 = True
# Include retained-flowline catchments (their segments keep the NHD path
# and are flagged segment_huc12_conflict); False only flags them.
ENFORCE_ON_OWN_FLOWLINE = True

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

# Which maps to draw.
PLOT_NETWORK = True            # natural/removed flowlines and reconnections
PLOT_ROUTING_STATUS = True     # model catchments by routing status
PLOT_CATCHMENT_ROUTING = True  # catchment-to-catchment arrows

PLOT_INTERACTIVE = True   # True opens popups with pan/zoom and click info
PLOT_SAVE = True
PLOT_DPI = 400

# Module names, in case files are renamed. The first name that imports is
# used for each stage.
MODULE_NAMES = {
    "prepare": ("NHD_PlusHR",),
    "refactor": ("Refactor_Flowlines", "Repair_Flowline_Topology"),
    "reroute": ("Reroute", "Routing"),
    "orphans": ("Route_Orphans",),
    "finalize": ("Finalize_Routing",),
    "plots": ("Plotting",),
}


# =============================================================================
# Stages
# =============================================================================


def load_module(stage: str) -> ModuleType:
    """Imports the first available module for a stage."""
    errors = []
    for name in MODULE_NAMES[stage]:
        try:
            return importlib.import_module(name)
        except ModuleNotFoundError as error:
            if error.name != name:
                raise  # a dependency is missing, not the module itself
            errors.append(name)
    raise ModuleNotFoundError(
        f"No module found for stage {stage!r}; tried {errors}."
    )


def raster(name: str) -> tuple[Path, str]:
    """Returns a raster as (folder, file_name)."""
    return (RASTER_DIR, name)


def run_prepare() -> dict[str, Any]:
    """Stage 1: prepare NHDPlus HR source layers."""
    module = load_module("prepare")
    config = module.NHDPlusHRConfig(
        output_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        source_dir=SOURCE_DIR,
        outlet_huc12=OUTLET_HUC12,
        domain_layer=DOMAIN_LAYER,
        domain_query=DOMAIN_QUERY,
        point_method=POINT_METHOD,
        hu4_codes=HU4_CODES,
    )
    return module.NHDPlusHRPreparer(config).run()


def run_refactor() -> dict[str, Any]:
    """Stage 2: build the natural network and catchment routing."""
    module = load_module("refactor")
    config = module.NaturalNetworkConfig(
        data_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        flow_direction=raster(FLOW_DIRECTION_NAME),
        flow_direction_encoding=FLOW_DIRECTION_ENCODING,
        methods=RECONNECT_METHODS,
        remove_artificial=REMOVE_ARTIFICIAL,
        remove_canal_fed=REMOVE_CANAL_FED,
        drop_divergence_branches=DROP_DIVERGENCE_BRANCHES,
        connect_mapped_sinks=CONNECT_MAPPED_SINKS,
        preserve_ditch_routing=PRESERVE_DITCH_ROUTING,
        trace_no_downstream=TRACE_NO_DOWNSTREAM,
        dem_max_trace_m=DEM_MAX_TRACE_M,
        force_natural_ids=FORCE_NATURAL_IDS,
        force_artificial_ids=FORCE_ARTIFICIAL_IDS,
        outlet_source_id=OUTLET_SOURCE_ID,
    )
    return module.NaturalNetworkBuilder(config).run()


def run_reroute() -> dict[str, Any]:
    """Stage 3: number segments and build catchments and HRUs."""
    module = load_module("reroute")
    config = module.RoutingConfig(
        data_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        add_repair_length=ADD_REPAIR_LENGTH,
        extend_segment_geometry=EXTEND_SEGMENT_GEOMETRY,
        waterbody_ftypes=WATERBODY_FTYPES,
    )
    return module.DendriticRouter(config).build()


def run_orphans() -> dict[str, Any]:
    """Stage 4: route orphan catchments into the network."""
    module = load_module("orphans")
    config = module.OrphanConfig(
        data_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        flow_direction=raster(FLOW_DIRECTION_NAME),
        flow_direction_encoding=FLOW_DIRECTION_ENCODING,
        dem=raster(RAW_DEM_NAME) if SINK_ELEVATION_BUFFER_M is not None
        else None,
        sink_elevation_buffer_m=SINK_ELEVATION_BUFFER_M,
        write_label_raster=WRITE_LABEL_RASTER,
        consolidate_ditch_pieces=CONSOLIDATE_DITCH_PIECES,
        merge_equivalent_pieces=MERGE_EQUIVALENT_PIECES,
        min_piece_area_ha=MIN_PIECE_AREA_HA,
    )
    return module.OrphanRouter(config).run()


def run_finalize() -> dict[str, Any]:
    """Stage 5: finalize routing into one catchment tree."""
    module = load_module("finalize")
    config = module.FinalizeConfig(
        data_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        flow_direction=raster(FLOW_DIRECTION_NAME),
        flow_direction_encoding=FLOW_DIRECTION_ENCODING,
        pieces_as_hrus=PIECES_AS_HRUS,
        enforce_huc12=ENFORCE_HUC12,
        enforce_on_own_flowline=ENFORCE_ON_OWN_FLOWLINE,
    )
    return module.RoutingFinalizer(config).run()


def run_plots() -> dict[str, Any]:
    """Stage 6: draw the QA maps."""
    module = load_module("plots")
    config = module.PlotConfig(
        data_dir=DATA_DIR,
        gpkg_name=GPKG_NAME,
        interactive=PLOT_INTERACTIVE,
        save=PLOT_SAVE,
        dpi=PLOT_DPI,
    )
    plotter = module.DomainPlotter(config)

    outputs: dict[str, Any] = {}
    for name, enabled, method in (
        ("network_map", PLOT_NETWORK, plotter.plot_network),
        ("routing_status_map", PLOT_ROUTING_STATUS,
         plotter.plot_routing_status),
        ("catchment_routing_map", PLOT_CATCHMENT_ROUTING,
         plotter.plot_catchment_routing),
    ):
        if enabled:
            path = method()
            if path is not None:
                outputs[name] = str(path)

    # Opens the popup windows in interactive mode; no-op otherwise.
    plotter.show()
    return outputs


# Headline QA numbers pulled from each stage's report for the summary.
HEADLINES = {
    "prepare": ("layer_counts", "catchment_area_difference_pct",
                "flowline_dn_status_counts"),
    "refactor": ("is_dag", "n_outlets", "natural_network_status_counts",
                 "hru_routing_counts",
                 "natural_area_not_reaching_outlet_km2"),
    "reroute": ("n_segments", "n_hrus", "routed_area_pct",
                "catchment_graph_is_dag", "segment_order_upstream_first"),
    "orphans": ("final_status_counts", "routed_area_pct",
                "catchment_graph_is_dag", "routed_not_reaching_outlet"),
    "finalize": ("ditch_pieces_as_hrus", "huc12_conflicts",
                 "huc12_conflicts_unresolved", "final_status_counts",
                 "catchment_graph_is_dag", "routed_not_reaching_outlet"),
    "plots": (),
}


# =============================================================================
# Runner
# =============================================================================


def check_settings() -> None:
    """Fails early on settings that would stop a stage partway through."""
    if (DOMAIN_LAYER is None) == (OUTLET_HUC12 is None):
        raise ValueError("Set exactly one of DOMAIN_LAYER or OUTLET_HUC12.")

    needs_flow = RUN_REFACTOR or RUN_ORPHANS or RUN_FINALIZE
    if needs_flow and not (RASTER_DIR / FLOW_DIRECTION_NAME).exists():
        raise FileNotFoundError(
            f"Flow-direction raster not found: "
            f"{RASTER_DIR / FLOW_DIRECTION_NAME}"
        )
    if (RUN_ORPHANS and SINK_ELEVATION_BUFFER_M is not None
            and not (RASTER_DIR / RAW_DEM_NAME).exists()):
        raise FileNotFoundError(
            f"Raw DEM not found: {RASTER_DIR / RAW_DEM_NAME} "
            "(or set SINK_ELEVATION_BUFFER_M = None)."
        )
    if not RUN_PREPARE and not (DATA_DIR / GPKG_NAME).exists():
        raise FileNotFoundError(
            f"{DATA_DIR / GPKG_NAME} does not exist; enable RUN_PREPARE."
        )


def main() -> None:
    """Runs the enabled stages in order and writes a run summary."""
    stages: list[tuple[str, bool, Callable[[], dict[str, Any]]]] = [
        ("prepare", RUN_PREPARE, run_prepare),
        ("refactor", RUN_REFACTOR, run_refactor),
        ("reroute", RUN_REROUTE, run_reroute),
        ("orphans", RUN_ORPHANS, run_orphans),
        ("finalize", RUN_FINALIZE, run_finalize),
        ("plots", RUN_PLOTS, run_plots),
    ]

    check_settings()
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    started = datetime.now(timezone.utc)
    summary: dict[str, Any] = {
        "started_utc": started.isoformat(),
        "data_dir": str(DATA_DIR),
        "gpkg_name": GPKG_NAME,
    }
    timings: dict[str, float] = {}
    status: dict[str, str] = {}

    print("=" * 78)
    print("DOMAIN BUILDER")
    print("=" * 78)
    print(f"GeoPackage: {DATA_DIR / GPKG_NAME}")

    for name, enabled, function in stages:
        if not enabled:
            status[name] = "skipped"
            continue

        print("\n" + "-" * 78)
        print(f"STAGE: {name}")
        print("-" * 78)
        t0 = time.perf_counter()

        try:
            report = function()
        except Exception as error:  # noqa: BLE001 - report, then decide
            timings[name] = round(time.perf_counter() - t0, 1)
            status[name] = f"failed: {type(error).__name__}: {error}"
            print(f"\nStage {name} FAILED after {timings[name]} s: {error}")
            if STOP_ON_ERROR:
                write_summary(summary, timings, status)
                raise
            continue

        timings[name] = round(time.perf_counter() - t0, 1)
        status[name] = "ok"
        print(f"\nStage {name} finished in {timings[name]} s")

        for key in HEADLINES[name]:
            if key in report:
                print(f"  {key}: {report[key]}")
                summary[f"{name}_{key}"] = report[key]

    write_summary(summary, timings, status)

    print("\n" + "=" * 78)
    print("DOMAIN BUILD COMPLETE")
    for name, state in status.items():
        seconds = f" ({timings[name]} s)" if name in timings else ""
        print(f"  {name:<10} {state}{seconds}")
    print("=" * 78)


def write_summary(
    summary: dict[str, Any],
    timings: dict[str, float],
    status: dict[str, str],
) -> None:
    """Writes the run summary as TOML (scalars and flat tables only)."""
    flat: dict[str, Any] = {
        key: value for key, value in summary.items()
        if isinstance(value, (str, int, float, bool))
    }
    flat["finished_utc"] = datetime.now(timezone.utc).isoformat()
    flat["stage_status"] = status
    flat["stage_seconds"] = timings
    flat["settings"] = {
        "run_prepare": RUN_PREPARE, "run_refactor": RUN_REFACTOR,
        "run_reroute": RUN_REROUTE, "run_orphans": RUN_ORPHANS,
        "run_finalize": RUN_FINALIZE, "run_plots": RUN_PLOTS,
        "pieces_as_hrus": PIECES_AS_HRUS,
        "enforce_huc12": ENFORCE_HUC12,
        "enforce_on_own_flowline": ENFORCE_ON_OWN_FLOWLINE,
        "plot_network": PLOT_NETWORK,
        "plot_routing_status": PLOT_ROUTING_STATUS,
        "plot_catchment_routing": PLOT_CATCHMENT_ROUTING,
        "domain": (str(DOMAIN_LAYER[2]) if DOMAIN_LAYER
                   else f"huc12:{OUTLET_HUC12}"),
        "outlet_source_id": OUTLET_SOURCE_ID or "",
        "flow_direction": str(RASTER_DIR / FLOW_DIRECTION_NAME),
        "raw_dem": str(RASTER_DIR / RAW_DEM_NAME),
        "remove_artificial": REMOVE_ARTIFICIAL,
        "remove_canal_fed": REMOVE_CANAL_FED,
        "connect_mapped_sinks": CONNECT_MAPPED_SINKS,
        "preserve_ditch_routing": PRESERVE_DITCH_ROUTING,
        "trace_no_downstream": TRACE_NO_DOWNSTREAM,
        "sink_elevation_buffer_m": (
            SINK_ELEVATION_BUFFER_M if SINK_ELEVATION_BUFFER_M is not None
            else -1.0
        ),
    }

    path = DATA_DIR / "domain_qa" / "main_run.toml"
    write_toml(flat, path)
    print(f"\nRun summary: {path}")


if __name__ == "__main__":
    main()