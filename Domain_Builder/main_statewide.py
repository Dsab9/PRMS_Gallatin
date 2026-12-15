r"""Run the domain-builder workflow for a list of HU4s (statewide build).

Each HU4 is built as its own domain, in its own folder and GeoPackage:

    BUILD_DIR\HU4_<code>\nhdhr.gpkg

Stages per HU4, in order:

    1. prepare   NHD_PlusHR.py          whole HU4 -> prepared_* layers
    2. refactor  Refactor_Flowlines.py  natural network, every outlet
    3. reroute   Reroute.py             segments, catchments, HRUs
    4. orphans   Route_Orphans.py       orphan routing, ditch pieces
    5. finalize  Finalize_Routing.py    ditch pieces as HRUs, HUC12
                                        integrity, one routing tree
    6. plots     Plotting.py            QA maps (optional)

All HU4s share one statewide flow-direction raster and raw DEM. The raster
steps (terrain cracking, orphan tracing) work in tiles, so memory stays
bounded for any HU4 size.

The SQLite database is built separately afterwards from the finished HU4
GeoPackages (their finalized domain_catchments; ditch pieces are routing
units there, so set include_ditch_parts=False in build_database.py).

Failure handling: a failed stage stops that HU4 (later stages depend on it)
and the run continues with the next HU4. The traceback is saved in the
HU4's folder. With ``RESUME = True``, HU4s whose enabled stages all
finished in an earlier run are skipped, so a rerun picks up where it left
off.

Outputs:

    BUILD_DIR\HU4_<code>\domain_qa\main_run.toml   per-HU4 run summary
    BUILD_DIR\HU4_<code>\domain_qa\error.txt       traceback, if it failed
    BUILD_DIR\statewide_run.toml                   every HU4's status
    BUILD_DIR\statewide_run.json                   same, with headlines

    python main_statewide.py
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

# Shared helpers first: configures the conda PROJ directory before any
# GIS library is imported by the stage modules.
from utils import write_toml

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # older Python: pip install tomli
    import tomli as tomllib


# =============================================================================
# Settings
# =============================================================================

# ---------------------------------------------------------------------------
# HU4s and stage switches
# ---------------------------------------------------------------------------

HU4_CODES = (
    "0904", "1002", "1003", "1004", "1005", "1006", "1007",
    "1008", "1009", "1010", "1011", "1012", "1701",
)

RUN_PREPARE = True
RUN_REFACTOR = True
RUN_REROUTE = True
RUN_ORPHANS = True
RUN_FINALIZE = True
RUN_PLOTS = False   # QA maps per HU4 (slow at 300 dpi on large HU4s)

# Skip HU4s whose enabled stages all finished in an earlier run.
RESUME = True

# Stop the whole run at the first failure (True), or skip that HU4 and
# continue with the next (False).
STOP_ON_ERROR = False

# Build each HU4 in its own Python process. A crash inside compiled code
# (GDAL, GEOS; Windows exit codes such as 0xC0000005) then only stops that
# HU4, and every HU4 starts with fresh memory.
RUN_IN_SUBPROCESS = True

# ---------------------------------------------------------------------------
# Paths (folder and file name kept separate)
# ---------------------------------------------------------------------------

# One subfolder per HU4 (HU4_<code>) is created here.
BUILD_DIR = Path(r"C:\Users\CND367\Documents\PRMS\MIHMS_build")
GPKG_NAME = "nhdhr.gpkg"

# Folder holding the NHDPlus HR HU4 archives (HUC4_downloader.py cache).
SOURCE_DIR = Path(r"C:\Users\CND367\Documents\PRMS\shapefiles\MIHMS")

# Statewide rasters. Flow direction from a DEM not burned with NHD lines
# (reproject the raw DEM, then breach and fill, then D8); the sink test
# needs the raw (unfilled) DEM, in the same CRS.
RASTER_DIR = Path(r"C:\Users\CND367\Documents\PRMS\rasters")
FLOW_DIRECTION_NAME = "Montana_10m_flowdir.tif"
FLOW_DIRECTION_ENCODING = "esri"
RAW_DEM_NAME = "Montana_10m_dem.tif"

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

# Every natural network end is an outlet; networks smaller than this are
# left for Route_Orphans (routed to a neighbor or kept as sinks).
OUTLET_MODE = "all"
MIN_OUTLET_AREA_KM2 = 5.0

# Terrain cracking works in square tiles of this size (memory per tile
# about 1-2 GB at 10 m).
TERRAIN_CRACK_TILE_M = 100000.0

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
# The label raster needs one window per HU4, so it is only written for HU4s
# small enough to fit in one tile; leave off for a statewide run.
WRITE_LABEL_RASTER = False
ORPHAN_TILE_M = 100000.0

# Ditch piece consolidation (after orphan routing, using the final routing).
CONSOLIDATE_DITCH_PIECES = True
MERGE_EQUIVALENT_PIECES = 3     # receivers within this many catchments
MIN_PIECE_AREA_HA = 10.0        # then merge pieces smaller than this

# ---------------------------------------------------------------------------
# Finalize routing
# ---------------------------------------------------------------------------

PIECES_AS_HRUS = True           # ditch pieces become HRUs (<parent>_01..99)
ENFORCE_HUC12 = True            # no lateral exits out of a HUC12
ENFORCE_ON_OWN_FLOWLINE = True  # include retained-flowline catchments
FINALIZE_TILE_M = 100000.0

# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

PLOT_NETWORK = True
PLOT_ROUTING_STATUS = True
PLOT_CATCHMENT_ROUTING = False  # arrows are unreadable at HU4 scale
PLOT_INTERACTIVE = False
PLOT_SAVE = True
PLOT_DPI = 300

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

STAGES = ("prepare", "refactor", "reroute", "orphans", "finalize", "plots")
ENABLED = {"prepare": RUN_PREPARE, "refactor": RUN_REFACTOR,
           "reroute": RUN_REROUTE, "orphans": RUN_ORPHANS,
           "finalize": RUN_FINALIZE, "plots": RUN_PLOTS}

# Headline QA numbers pulled from each stage's report for the summaries.
HEADLINES = {
    "prepare": ("huc12_reference_count", "outlet_huc12_count",
                "catchment_area_km2", "flowline_dn_status_counts"),
    "refactor": ("is_dag", "n_outlets", "natural_network_status_counts",
                 "hru_routing_counts"),
    "reroute": ("n_segments", "n_outlets", "outlet_segments", "n_hrus",
                "routed_area_pct", "segment_order_upstream_first"),
    "orphans": ("final_status_counts", "routed_area_pct",
                "catchment_graph_is_dag", "ditch_pieces_fine",
                "ditch_pieces_merged"),
    "finalize": ("ditch_pieces_as_hrus", "huc12_conflicts",
                 "huc12_conflicts_unresolved", "final_status_counts",
                 "catchment_graph_is_dag", "routed_not_reaching_outlet"),
    "plots": (),
}


# =============================================================================
# Stages (one HU4)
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


def hu4_dir(code: str) -> Path:
    """Returns the build folder for one HU4."""
    return BUILD_DIR / f"HU4_{code}"


def run_prepare(code: str) -> dict[str, Any]:
    """Stage 1: prepare the whole HU4 from its cached archive."""
    module = load_module("prepare")
    config = module.NHDPlusHRConfig(
        output_dir=hu4_dir(code),
        gpkg_name=GPKG_NAME,
        source_dir=SOURCE_DIR,
        whole_hu4=True,
        hu4_codes=(code,),
        point_method=POINT_METHOD,
    )
    return module.NHDPlusHRPreparer(config).run()


def run_refactor(code: str) -> dict[str, Any]:
    """Stage 2: build the natural network and catchment routing."""
    module = load_module("refactor")
    config = module.NaturalNetworkConfig(
        data_dir=hu4_dir(code),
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
        outlet_mode=OUTLET_MODE,
        min_outlet_area_km2=MIN_OUTLET_AREA_KM2,
        terrain_crack_tile_m=TERRAIN_CRACK_TILE_M,
    )
    return module.NaturalNetworkBuilder(config).run()


def run_reroute(code: str) -> dict[str, Any]:
    """Stage 3: number segments and build catchments and HRUs."""
    module = load_module("reroute")
    config = module.RoutingConfig(
        data_dir=hu4_dir(code),
        gpkg_name=GPKG_NAME,
        add_repair_length=ADD_REPAIR_LENGTH,
        extend_segment_geometry=EXTEND_SEGMENT_GEOMETRY,
        waterbody_ftypes=WATERBODY_FTYPES,
    )
    return module.DendriticRouter(config).build()


def run_orphans(code: str) -> dict[str, Any]:
    """Stage 4: route orphan catchments and consolidate ditch pieces."""
    module = load_module("orphans")
    config = module.OrphanConfig(
        data_dir=hu4_dir(code),
        gpkg_name=GPKG_NAME,
        flow_direction=raster(FLOW_DIRECTION_NAME),
        flow_direction_encoding=FLOW_DIRECTION_ENCODING,
        dem=raster(RAW_DEM_NAME) if SINK_ELEVATION_BUFFER_M is not None
        else None,
        sink_elevation_buffer_m=SINK_ELEVATION_BUFFER_M,
        write_label_raster=WRITE_LABEL_RASTER,
        tile_size_m=ORPHAN_TILE_M,
        consolidate_ditch_pieces=CONSOLIDATE_DITCH_PIECES,
        merge_equivalent_pieces=MERGE_EQUIVALENT_PIECES,
        min_piece_area_ha=MIN_PIECE_AREA_HA,
    )
    return module.OrphanRouter(config).run()


def run_finalize(code: str) -> dict[str, Any]:
    """Stage 5: finalize routing into one catchment tree."""
    module = load_module("finalize")
    config = module.FinalizeConfig(
        data_dir=hu4_dir(code),
        gpkg_name=GPKG_NAME,
        flow_direction=raster(FLOW_DIRECTION_NAME),
        flow_direction_encoding=FLOW_DIRECTION_ENCODING,
        pieces_as_hrus=PIECES_AS_HRUS,
        enforce_huc12=ENFORCE_HUC12,
        enforce_on_own_flowline=ENFORCE_ON_OWN_FLOWLINE,
        tile_size_m=FINALIZE_TILE_M,
    )
    return module.RoutingFinalizer(config).run()


def run_plots(code: str) -> dict[str, Any]:
    """Stage 6: draw the QA maps."""
    module = load_module("plots")
    config = module.PlotConfig(
        data_dir=hu4_dir(code),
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

    plotter.show()
    return outputs


RUNNERS: dict[str, Callable[[str], dict[str, Any]]] = {
    "prepare": run_prepare,
    "refactor": run_refactor,
    "reroute": run_reroute,
    "orphans": run_orphans,
    "finalize": run_finalize,
    "plots": run_plots,
}


# =============================================================================
# Runner
# =============================================================================


def check_settings() -> None:
    """Fails early on settings that would stop a run partway through."""
    for code in HU4_CODES:
        if len(code) != 4 or not code.isdigit():
            raise ValueError(f"Invalid HU4 code: {code!r}")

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
    if RUN_PREPARE:
        missing = [c for c in HU4_CODES
                   if not list(SOURCE_DIR.glob(f"NHDPLUS_H_{c}_HU4*.gdb"))]
        if missing:
            print(f"Note: no cached archive for {missing}; prepare will "
                  "download them.")
    else:
        missing = [c for c in HU4_CODES
                   if not (hu4_dir(c) / GPKG_NAME).exists()]
        if missing:
            raise FileNotFoundError(
                f"No GeoPackage for HU4 {missing}; enable RUN_PREPARE."
            )


def previous_run(code: str) -> dict[str, Any] | None:
    """The HU4's earlier run summary, if every enabled stage finished."""
    path = hu4_dir(code) / "domain_qa" / "main_run.toml"
    if not path.exists():
        return None
    try:
        saved = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError):
        return None
    status = saved.get("stage_status", {})
    if not all(status.get(stage) == "ok"
               for stage in STAGES if ENABLED[stage]):
        return None
    seconds = saved.get("stage_seconds", {})
    headlines = {k: v for k, v in saved.items()
                 if k.split("_", 1)[0] in STAGES}
    return {"status": status, "seconds": seconds, "headlines": headlines,
            "total_seconds": round(float(sum(seconds.values())), 1),
            "resumed": True}


def build_hu4(code: str) -> dict[str, Any]:
    """Runs the enabled stages for one HU4; returns its summary."""
    data_dir = hu4_dir(code)
    data_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "hu4": code,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "gpkg_name": GPKG_NAME,
    }
    timings: dict[str, float] = {}
    status: dict[str, str] = {}
    headlines: dict[str, Any] = {}
    failed = False

    for stage in STAGES:
        if not ENABLED[stage]:
            status[stage] = "skipped"
            continue
        if failed:
            status[stage] = "not run (earlier stage failed)"
            continue

        print("\n" + "-" * 78)
        print(f"HU4 {code}  STAGE: {stage}")
        print("-" * 78)
        t0 = time.perf_counter()
        try:
            report = RUNNERS[stage](code)
        except Exception as error:  # noqa: BLE001 - record, then continue
            timings[stage] = round(time.perf_counter() - t0, 1)
            status[stage] = f"failed: {type(error).__name__}: {error}"
            failed = True
            (data_dir / "domain_qa").mkdir(parents=True, exist_ok=True)
            (data_dir / "domain_qa" / "error.txt").write_text(
                f"HU4 {code}, stage {stage}\n\n{traceback.format_exc()}",
                encoding="utf-8",
            )
            print(f"\nHU4 {code} stage {stage} FAILED after "
                  f"{timings[stage]} s: {error}")
            if STOP_ON_ERROR:
                write_hu4_summary(code, summary, timings, status)
                raise
            continue

        timings[stage] = round(time.perf_counter() - t0, 1)
        status[stage] = "ok"
        print(f"\nHU4 {code} stage {stage} finished in {timings[stage]} s")
        for key in HEADLINES[stage]:
            if key in report:
                print(f"  {key}: {report[key]}")
                headlines[f"{stage}_{key}"] = report[key]
                summary[f"{stage}_{key}"] = report[key]

        # Free the stage's memory before the next one (large HU4s).
        del report
        gc.collect()

    write_hu4_summary(code, summary, timings, status)
    return {"status": status, "seconds": timings, "headlines": headlines}


def write_hu4_summary(
    code: str,
    summary: dict[str, Any],
    timings: dict[str, float],
    status: dict[str, str],
) -> None:
    """Writes one HU4's run summary as TOML (scalars and flat tables)."""
    flat: dict[str, Any] = {
        key: value for key, value in summary.items()
        if isinstance(value, (str, int, float, bool))
    }
    flat["finished_utc"] = datetime.now(timezone.utc).isoformat()
    flat["stage_status"] = status
    flat["stage_seconds"] = timings
    flat["settings"] = settings_snapshot()
    write_toml(flat, hu4_dir(code) / "domain_qa" / "main_run.toml")


def settings_snapshot() -> dict[str, Any]:
    """Settings recorded in every summary."""
    return {
        "run_prepare": RUN_PREPARE, "run_refactor": RUN_REFACTOR,
        "run_reroute": RUN_REROUTE, "run_orphans": RUN_ORPHANS,
        "run_finalize": RUN_FINALIZE, "run_plots": RUN_PLOTS,
        "pieces_as_hrus": PIECES_AS_HRUS,
        "enforce_huc12": ENFORCE_HUC12,
        "enforce_on_own_flowline": ENFORCE_ON_OWN_FLOWLINE,
        "finalize_tile_m": FINALIZE_TILE_M,
        "source_dir": str(SOURCE_DIR),
        "flow_direction": str(RASTER_DIR / FLOW_DIRECTION_NAME),
        "raw_dem": str(RASTER_DIR / RAW_DEM_NAME),
        "remove_artificial": REMOVE_ARTIFICIAL,
        "remove_canal_fed": REMOVE_CANAL_FED,
        "connect_mapped_sinks": CONNECT_MAPPED_SINKS,
        "preserve_ditch_routing": PRESERVE_DITCH_ROUTING,
        "trace_no_downstream": TRACE_NO_DOWNSTREAM,
        "dem_max_trace_m": DEM_MAX_TRACE_M,
        "outlet_mode": OUTLET_MODE,
        "min_outlet_area_km2": MIN_OUTLET_AREA_KM2,
        "terrain_crack_tile_m": TERRAIN_CRACK_TILE_M,
        "orphan_tile_m": ORPHAN_TILE_M,
        "sink_elevation_buffer_m": (
            SINK_ELEVATION_BUFFER_M if SINK_ELEVATION_BUFFER_M is not None
            else -1.0
        ),
        "merge_equivalent_pieces": MERGE_EQUIVALENT_PIECES,
        "min_piece_area_ha": MIN_PIECE_AREA_HA,
    }


def run_child(code: str) -> dict[str, Any]:
    """Builds one HU4 in a separate Python process.

    The child runs this script with ``--hu4``, prints to the same console,
    and writes the HU4's main_run.toml. A crash in compiled code ends only
    the child; it is recorded here with its exit code.
    """
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                             "--hu4", code])
    seconds = round(time.perf_counter() - t0, 1)
    saved = read_run(code, newer_than=t0)
    if result.returncode == 0 and saved is not None:
        saved["total_seconds"] = seconds
        return saved
    reason = (f"crashed (exit code {result.returncode & 0xFFFFFFFF:#010x})"
              if result.returncode < 0 or result.returncode > 1
              else "failed")
    if saved is None:
        saved = {"status": {"process": reason}, "seconds": {},
                 "headlines": {}}
        (hu4_dir(code) / "domain_qa").mkdir(parents=True, exist_ok=True)
        (hu4_dir(code) / "domain_qa" / "error.txt").write_text(
            f"HU4 {code}: process {reason}, no Python traceback (a crash "
            "in compiled code, for example GDAL). Rerun this HU4 alone to "
            "see whether it repeats.\n", encoding="utf-8")
    saved["total_seconds"] = seconds
    saved["process"] = reason
    return saved


def read_run(code: str, newer_than: float | None = None
             ) -> dict[str, Any] | None:
    """Reads an HU4's main_run.toml (status, timings, headlines)."""
    path = hu4_dir(code) / "domain_qa" / "main_run.toml"
    if not path.exists():
        return None
    if newer_than is not None and (
            path.stat().st_mtime < time.time()
            - (time.perf_counter() - newer_than) - 5):
        return None  # left over from an earlier run
    try:
        saved = tomllib.loads(path.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError):
        return None
    return {"status": saved.get("stage_status", {}),
            "seconds": saved.get("stage_seconds", {}),
            "headlines": {k: v for k, v in saved.items()
                          if k.split("_", 1)[0] in STAGES}}


def main() -> None:
    """Builds every HU4 in turn and writes the statewide summary."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--hu4", help="build only this HU4 (child process)")
    args = parser.parse_args()
    if args.hu4:
        result = build_hu4(args.hu4)
        failed = any(v.startswith(("failed", "not run"))
                     for v in result["status"].values())
        sys.exit(1 if failed else 0)

    check_settings()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc)
    results: dict[str, Any] = {}

    print("=" * 78)
    print(f"STATEWIDE DOMAIN BUILD: {len(HU4_CODES)} HU4s -> {BUILD_DIR}")
    print("=" * 78)

    for index, code in enumerate(HU4_CODES, start=1):
        print("\n" + "=" * 78)
        print(f"[{index}/{len(HU4_CODES)}] HU4 {code}")
        print("=" * 78)
        earlier = previous_run(code) if RESUME else None
        if earlier is not None:
            print("Already finished in an earlier run; skipped (RESUME).")
            results[code] = earlier
            continue
        t0 = time.perf_counter()
        if RUN_IN_SUBPROCESS:
            results[code] = run_child(code)
        else:
            results[code] = build_hu4(code)
            results[code]["total_seconds"] = round(
                time.perf_counter() - t0, 1)
        gc.collect()
        if STOP_ON_ERROR and not all(
                v in ("ok", "skipped")
                for v in results[code]["status"].values()):
            print(f"Stopping: HU4 {code} did not finish (STOP_ON_ERROR).")
            break

    ok = [c for c, r in results.items()
          if all(v in ("ok", "skipped") for v in r["status"].values())]
    failed = [c for c in results if c not in ok]

    # Statewide summaries: TOML (status and timings) and JSON (everything).
    status_table = {
        code: "; ".join(f"{k}={v}" for k, v in r["status"].items())
        for code, r in results.items()
    }
    seconds_table = {code: float(r.get("total_seconds", 0.0))
                     for code, r in results.items()}
    write_toml({
        "started_utc": started.isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "build_dir": str(BUILD_DIR),
        "hu4_ok": ok,
        "hu4_failed": failed,
        "hu4_status": status_table,
        "hu4_seconds": seconds_table,
        "settings": settings_snapshot(),
    }, BUILD_DIR / "statewide_run.toml")
    (BUILD_DIR / "statewide_run.json").write_text(
        json.dumps({"started_utc": started.isoformat(),
                    "results": results}, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 78)
    print("STATEWIDE BUILD COMPLETE")
    for code, r in results.items():
        state = ("ok" if code in ok else "FAILED")
        seconds = r.get("total_seconds")
        note = " (earlier run)" if r.get("resumed") else ""
        print(f"  HU4 {code}: {state}{note}"
              + (f", {seconds / 60:.1f} min" if seconds else ""))
    if failed:
        print(f"\nFailed: {failed}. See HU4_<code>\\domain_qa\\error.txt, "
              "fix, and rerun (RESUME skips the finished ones).")
    print(f"Summary: {BUILD_DIR / 'statewide_run.toml'}")
    print("=" * 78)


if __name__ == "__main__":
    main()