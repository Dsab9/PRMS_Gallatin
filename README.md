# MIHMS Domain Tools

Tools for building the model domain for the Montana statewide integrated hydrologic model (MIHMS), starting from NHDPlus HR. The Gallatin River basin is the test case, so the repository is still named `PRMS_Gallatin` on GitHub.

> **Status:** active development. Module names, settings, and outputs may change.
>
> **Naming note:** the repository name reflects where the project started (a PRMS/pywatershed build of the Gallatin Basin). The scope is now a statewide domain, so a rename may be worth considering. <!-- TODO: decide on a new repo name and update this note -->

## Goal

Clean up the statewide Montana NHDPlus HR dataset so it can serve as the domain for MIHMS. The statewide model will run an ensemble bucket hydrologic model combined with ET and soil moisture models. Routing runs through catchments after a flowline is selected in an interactive interface, so catchments and flowlines are linked.

The Gallatin is used as the test case because of current work on the Gallatin Stream and Aquifer Study (GASS). It also feeds a pywatershed (the Python implementation of PRMS) model of the Gallatin.

## Contents

| Folder | Purpose |
| --- | --- |
| `Domain_Builder/` | Builds a routed domain (segments, catchments, HRUs) from NHDPlus HR |
| `MIHMS_Routing/` <!-- TODO: confirm folder name --> | Routing for the statewide domain <!-- TODO: describe what is in this directory --> |
| `HRU_Stats/` | Summary statistics for HRUs <!-- TODO: one-line description of what is computed and from which inputs --> |

## Why the domain needs re-routing

Raw NHDPlus HR is not suitable as a routing network for the Gallatin as-is. The valley has canals, ditches, divergences, and artificial paths that create parallel and non-natural flow paths, and mapped sinks are overrepresented in the upper basin. The target is a dendritic network of natural flows, with divergences and canals eliminated from the final dataset. Mapped NHDPlus sinks are kept as sinks unless explicitly forced to route.

## Domain_Builder

### Workflow

All stages share one GeoPackage, and each stage reads the layers written by the previous one, so any stage can be rerun on its own (for example, only orphans and plots after changing the sink buffer).

| Stage | Module | What it does |
| --- | --- | --- |
| 1. prepare | `NHD_PlusHR.py` | Reads (or downloads) the NHDPlus HR HU4 archive and writes prepared layers for the chosen domain |
| 2. refactor | `Refactor_Flowlines.py` | Builds the natural network and catchment routing: removes artificial paths, canal-fed reaches, and divergence branches; reconnects mapped sinks and flowlines with no downstream connection |
| 3. reroute | `Reroute.py` | Produces the routed segments, catchments, and HRUs |
| 4. orphans | `Route_Orphans.py` | Routes remaining orphan catchments, including misidentified sinks, using the raw DEM and a sink elevation buffer |
| 5. plots | `Plotting.py` | QA maps |

`main.py` runs the full workflow from a single settings section. Shared helpers live in `utils.py`.

### Running

1. Edit the settings section at the top of `main.py`:
   - **Stage switches:** `RUN_PREPARE`, `RUN_REFACTOR`, `RUN_REROUTE`, `RUN_ORPHANS`, `RUN_PLOTS`, and `STOP_ON_ERROR`.
   - **Paths:** working folder, GeoPackage name, NHDPlus HR source folder, HU4 code(s), and the flow-direction and raw DEM rasters. Folder and file name are separate settings.
   - **Domain:** set exactly one of a watershed polygon layer (`DOMAIN_LAYER`) or an outlet HUC12 (`OUTLET_HUC12`; the whole Gallatin is `100200081403`).
   - **Refactor options:** artificial path and canal removal, divergence handling, sink connection, ditch routing, and the reconnect methods (`passthrough`, `dem_trace`, `extension`).
   - **Orphan routing:** sink elevation buffer and whether to write a label raster.
   - **Plots:** interactive vs. saved, and DPI.
2. Run:

   ```
   python main.py
   ```

### Inputs

- **NHDPlus HR** HU4 geodatabase. The Gallatin lies in HU4 `1002`. If the source folder does not already contain a matching `NHDPLUS_H_<hu4>_HU4*.gdb`, the prepare stage downloads and extracts it there; set `source_name` to read a specific file (renamed GDB, GPKG, or an edited copy) without downloading.
- **Flow direction raster** derived from a DEM that is *not* burned with NHD lines.
- **Raw (unfilled) DEM**, used for the sink test.

### Outputs

- A GeoPackage containing the layer produced by each stage.
- A QA report and a TOML snapshot of the settings from each module.
- `domain_qa/main_run.toml` from `main.py`: stages run, timings, and headline QA numbers.
- QA maps (when plotting is enabled). Plot colors are chosen to be colorblind-safe.

## MIHMS routing

<!-- TODO: describe the routing directory once its contents are confirmed: entry points, inputs (the master database), how flowline selection links to catchments, and outputs. -->

Routing in the statewide model runs through catchments after selecting a flowline in an interactive interface.

## Roadmap

- Rewrite `Route_Orphans.py`, which forces routing of misidentified sinks.
- Build a statewide dataset from 13 HU4s (0904, 1002–1012, 1701): each HU4 is built as its own domain, then stitched into one master database.
- Connect the master database to the MIHMS routing interface.

## HRU_Stats

<!-- TODO: describe the scripts in HRU_Stats, their inputs, and their outputs. -->

## Requirements

- Python 3.10 or newer
- A GIS-capable environment (the scripts configure the conda PROJ directory before importing GIS libraries, so a conda environment is the expected setup)
- Windows is the development platform

<!-- TODO: list packages (e.g. geopandas, rasterio, shapely, pywatershed) or add an environment.yml and link it here. -->

## Contact

David Saba, Montana DNRC, Water Resources Division, Water Sciences Bureau

## License

<!-- TODO: add a license, or state that the code is not licensed for reuse. -->
