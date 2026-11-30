r"""View watershed GeoJSON files against the full domain.

Plots one or more watershed GeoJSON files (from get_watershed.py) over the
domain's boundary, catchments, and flowlines, read from the domain-builder
GeoPackage. Two panels by default:

    left    the whole domain, with each watershed shaded
    right   zoomed to the watershed(s), with catchment boundaries and
            flowlines at readable detail

The flowline each watershed was queried from (``flowline_id`` in the
GeoJSON) is highlighted as the pour point.

Colors use the Okabe-Ito colorblind-safe palette, and multiple watersheds
also differ by hatch pattern, so no distinction depends on color alone.
For watersheds far apart, plot them one call at a time so the detail panel
stays zoomed in.

Interactive mode opens the figure in a popup with pan and zoom; the figure
is also saved as PNG unless ``save=False``.

Typical use:

    viewer = WatershedViewer(ViewerConfig(
        gpkg_dir=..., gpkg_name="nhdhr.gpkg",
        geojson_dir=..., geojson_names=("watershed_23002900001831.geojson",),
    ))
    viewer.plot()
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup before GeoPandas).
from utils import lower_columns

import geopandas as gpd
import matplotlib.pyplot as plt
import pyogrio
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


# =============================================================================
# Palette (Okabe-Ito) and styles
# =============================================================================

OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}

# One style per watershed file, cycled: (fill, hatch).
WATERSHED_STYLES = (
    (OI["orange"], None),
    (OI["sky_blue"], "///"),
    (OI["purple"], "\\\\\\"),
    (OI["green"], "xx"),
    (OI["yellow"], "..."),
)

INTERACTIVE_BACKENDS = ("QtAgg", "TkAgg")


# =============================================================================
# Configuration
# =============================================================================


class ViewerConfig:
    """Stores viewer settings.

    Args:
        gpkg_dir: Folder of the domain-builder GeoPackage (for example the
            Logan folder).
        gpkg_name: GeoPackage file name.
        geojson_dir: Folder holding the watershed GeoJSON files.
        geojson_names: GeoJSON file names to plot.
        output_dir: Folder for the saved PNG. Defaults to ``geojson_dir``.
        output_name: PNG file name.
        boundary_layer: Domain outline layer; falls back to a dissolve of the
            catchment layer if absent.
        catchment_layer: Catchment layer.
        flowline_layer: Flowline layer.
        work_crs: Plotting CRS.
        zoom_panel: Add the zoomed panel beside the domain panel.
        zoom_buffer_m: Margin around the watershed(s) in the zoomed panel.
        interactive: Open the figure in a popup window (pan/zoom).
        save: Save the figure as PNG.
        backend: Interactive Matplotlib backend; None tries QtAgg, then
            TkAgg.
        dpi: Saved figure resolution.
        figsize: Figure size in inches.
    """

    def __init__(
        self,
        gpkg_dir: str | Path,
        gpkg_name: str,
        geojson_dir: str | Path,
        geojson_names: tuple[str, ...] | list[str],
        output_dir: str | Path | None = None,
        output_name: str = "watershed_view.png",
        boundary_layer: str = "prepared_domain",
        catchment_layer: str = "domain_catchments",
        flowline_layer: str = "model_segments",
        work_crs: str = "EPSG:5070",
        zoom_panel: bool = True,
        zoom_buffer_m: float = 3000.0,
        interactive: bool = True,
        save: bool = True,
        backend: str | None = None,
        dpi: int = 250,
        figsize: tuple[float, float] = (20.0, 11.0),
    ) -> None:
        """Initializes and validates viewer settings."""
        self.gpkg_dir = Path(gpkg_dir)
        self.gpkg_name = str(gpkg_name)
        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        self.geojson_dir = Path(geojson_dir)
        self.geojson_names = tuple(str(n) for n in geojson_names)
        if not self.geojson_names:
            raise ValueError("Give at least one GeoJSON file name.")
        for path in self.geojson_paths:
            if not path.exists():
                raise FileNotFoundError(f"GeoJSON not found: {path}")

        self.output_dir = (Path(output_dir) if output_dir is not None
                           else self.geojson_dir)
        self.output_name = str(output_name)
        self.boundary_layer = str(boundary_layer)
        self.catchment_layer = str(catchment_layer)
        self.flowline_layer = str(flowline_layer)
        self.work_crs = str(work_crs)
        self.zoom_panel = bool(zoom_panel)
        self.zoom_buffer_m = float(zoom_buffer_m)
        self.interactive = bool(interactive)
        self.save = bool(save)
        self.backend = backend
        self.dpi = int(dpi)
        self.figsize = tuple(figsize)

        if not (self.interactive or self.save):
            raise ValueError("Set interactive=True, save=True, or both.")

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.gpkg_dir / self.gpkg_name

    @property
    def geojson_paths(self) -> list[Path]:
        """Returns the GeoJSON file paths."""
        return [self.geojson_dir / name for name in self.geojson_names]


# =============================================================================
# Viewer
# =============================================================================


class WatershedViewer:
    """Plots watershed GeoJSON files against the domain.

    Args:
        config: Viewer settings.
    """

    def __init__(self, config: ViewerConfig) -> None:
        """Initializes the viewer and chooses a Matplotlib backend."""
        self.config = config
        self.config.interactive = self._select_backend()
        self._domain: dict[str, gpd.GeoDataFrame] | None = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def plot(self, geojson_names: tuple[str, ...] | None = None) -> Path | None:
        """Draws the domain with the watershed(s).

        Args:
            geojson_names: Optional override of the configured files (same
                folder), so one viewer can show several queries in turn.

        Returns:
            Saved PNG path, or None if not saved.
        """
        cfg = self.config
        names = tuple(geojson_names) if geojson_names else cfg.geojson_names
        sheds = [self._read_geojson(cfg.geojson_dir / n) for n in names]
        domain = self._load_domain()

        ncols = 2 if cfg.zoom_panel else 1
        figure, axes = plt.subplots(1, ncols, figsize=cfg.figsize)
        axes = list(axes) if ncols == 2 else [axes]

        handles = self._draw_domain_panel(axes[0], domain, sheds, names)
        if cfg.zoom_panel:
            self._draw_zoom_panel(axes[1], domain, sheds, names)

        figure.legend(handles=handles, loc="lower center",
                      ncol=min(len(handles), 4), fontsize=10,
                      framealpha=0.95, bbox_to_anchor=(0.5, -0.01))
        figure.suptitle("Watershed view", fontsize=16, fontweight="bold")
        figure.tight_layout(rect=(0, 0.05, 1, 0.97))

        path = None
        if cfg.save:
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            path = cfg.output_dir / cfg.output_name
            figure.savefig(path, dpi=cfg.dpi, bbox_inches="tight",
                           facecolor="white")
            print(f"Saved {path}")

        if cfg.interactive:
            figure.canvas.manager.set_window_title("Watershed view")
            plt.show()
        else:
            plt.close(figure)

        return path

    # ------------------------------------------------------------------
    # Panels
    # ------------------------------------------------------------------

    def _draw_domain_panel(
        self,
        axis: Any,
        domain: dict[str, gpd.GeoDataFrame],
        sheds: list[gpd.GeoDataFrame],
        names: tuple[str, ...],
    ) -> list[Any]:
        """Whole domain: boundary, light catchments, flowlines, watersheds."""
        domain["catchments"].boundary.plot(ax=axis, color="#D0D0D0",
                                           linewidth=0.15, zorder=1)
        domain["flowlines"].plot(ax=axis, color=OI["blue"], linewidth=0.35,
                                 alpha=0.8, zorder=2)

        handles: list[Any] = [
            Line2D([0], [0], color="#D0D0D0", lw=1.2,
                   label="Catchment boundary"),
            Line2D([0], [0], color=OI["blue"], lw=1.5, label="Flowline"),
            Line2D([0], [0], color=OI["black"], lw=2.0,
                   label="Domain boundary"),
        ]

        for k, (shed, name) in enumerate(zip(sheds, names)):
            color, hatch = WATERSHED_STYLES[k % len(WATERSHED_STYLES)]
            shed.plot(ax=axis, facecolor=color, edgecolor=OI["black"],
                      linewidth=0.9, alpha=0.55, hatch=hatch, zorder=3)
            handles.append(Patch(facecolor=color, edgecolor=OI["black"],
                                 hatch=hatch, alpha=0.7,
                                 label=self._label(shed, name)))

        domain["boundary"].boundary.plot(ax=axis, color=OI["black"],
                                         linewidth=1.4, zorder=4)
        if self._draw_selected(axis, domain, sheds, linewidth=2.2):
            handles.append(Line2D([0], [0], color=OI["vermillion"], lw=3,
                                  label="Selected flowline (pour point)"))
        self._frame(axis, domain["boundary"].total_bounds, pad_fraction=0.02)
        axis.set_title("Domain", fontsize=13)
        return handles

    def _draw_zoom_panel(
        self,
        axis: Any,
        domain: dict[str, gpd.GeoDataFrame],
        sheds: list[gpd.GeoDataFrame],
        names: tuple[str, ...],
    ) -> None:
        """Zoomed to the watershed(s), with catchments and flowlines."""
        minx = min(s.total_bounds[0] for s in sheds)
        miny = min(s.total_bounds[1] for s in sheds)
        maxx = max(s.total_bounds[2] for s in sheds)
        maxy = max(s.total_bounds[3] for s in sheds)
        buffer = self.config.zoom_buffer_m
        extent = (minx - buffer, miny - buffer, maxx + buffer, maxy + buffer)

        catchments = domain["catchments"].cx[extent[0]:extent[2],
                                             extent[1]:extent[3]]
        flowlines = domain["flowlines"].cx[extent[0]:extent[2],
                                           extent[1]:extent[3]]

        for k, shed in enumerate(sheds):
            color, hatch = WATERSHED_STYLES[k % len(WATERSHED_STYLES)]
            shed.plot(ax=axis, facecolor=color, edgecolor="none",
                      alpha=0.35, hatch=hatch, zorder=1)

        catchments.boundary.plot(ax=axis, color="#8C8C8C", linewidth=0.35,
                                 zorder=2)
        flowlines.plot(ax=axis, color=OI["blue"], linewidth=0.9, zorder=3)

        for shed in sheds:
            shed.boundary.plot(ax=axis, color=OI["black"], linewidth=1.6,
                               zorder=4)
        domain["boundary"].boundary.plot(ax=axis, color=OI["black"],
                                         linewidth=1.0, linestyle="--",
                                         zorder=4)
        self._draw_selected(axis, domain, sheds, linewidth=3.2)

        self._frame(axis, extent, pad_fraction=0.0)
        axis.set_title("Watershed detail", fontsize=13)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _draw_selected(
        axis: Any,
        domain: dict[str, gpd.GeoDataFrame],
        sheds: list[gpd.GeoDataFrame],
        linewidth: float,
    ) -> bool:
        """Highlights each watershed's selected flowline, if recorded."""
        ids = {str(s.iloc[0]["flowline_id"]) for s in sheds
               if "flowline_id" in s.columns}
        flowlines = domain["flowlines"]
        selected = flowlines[flowlines["source_id"].astype(str).isin(ids)]
        if selected.empty:
            return False
        selected.plot(ax=axis, color=OI["vermillion"], linewidth=linewidth,
                      zorder=6)
        return True

    @staticmethod
    def _label(shed: gpd.GeoDataFrame, name: str) -> str:
        """Legend label from the GeoJSON's own properties when present."""
        props = shed.iloc[0]
        flowline = props.get("flowline_id", None)
        area = shed.geometry.area.sum() / 1e6
        title = f"Watershed {flowline}" if flowline else Path(name).stem
        return f"{title} ({area:,.1f} km²)"

    @staticmethod
    def _frame(axis: Any, bounds: Any, pad_fraction: float) -> None:
        """Sets equal-aspect extent with optional padding."""
        minx, miny, maxx, maxy = bounds
        pad = pad_fraction * max(maxx - minx, maxy - miny)
        axis.set_xlim(minx - pad, maxx + pad)
        axis.set_ylim(miny - pad, maxy + pad)
        axis.set_aspect("equal")
        axis.set_axis_off()

    def _read_geojson(self, path: Path) -> gpd.GeoDataFrame:
        """Reads a watershed GeoJSON (WGS84) into the plotting CRS."""
        shed = gpd.read_file(path)
        if shed.crs is None:
            shed = shed.set_crs("EPSG:4326")  # RFC 7946 default
        return shed.to_crs(self.config.work_crs)

    def _load_domain(self) -> dict[str, gpd.GeoDataFrame]:
        """Reads boundary, catchments, and flowlines once."""
        if self._domain is not None:
            return self._domain

        cfg = self.config
        layers = {name for name, _ in pyogrio.list_layers(cfg.gpkg_path)}

        def read(layer: str, columns: list[str] | None = None):
            if layer not in layers:
                raise ValueError(f"Layer {layer!r} not in {cfg.gpkg_name}.")
            return lower_columns(gpd.read_file(
                cfg.gpkg_path, layer=layer, columns=columns,
            )).to_crs(cfg.work_crs)

        catchment_layer = (cfg.catchment_layer if cfg.catchment_layer in layers
                           else "model_catchments")
        catchments = read(catchment_layer, ["catchment_id"])
        flowlines = read(cfg.flowline_layer, ["source_id"])

        if cfg.boundary_layer in layers:
            boundary = read(cfg.boundary_layer)
        else:
            boundary = gpd.GeoDataFrame(
                geometry=[catchments.geometry.union_all()],
                crs=catchments.crs,
            )

        self._domain = {"boundary": boundary, "catchments": catchments,
                        "flowlines": flowlines}
        return self._domain

    def _select_backend(self) -> bool:
        """Uses a GUI backend for popups, or Agg for save-only runs."""
        if not self.config.interactive:
            plt.switch_backend("Agg")
            return False

        candidates = ((self.config.backend,) if self.config.backend
                      else INTERACTIVE_BACKENDS)
        for backend in candidates:
            try:
                plt.switch_backend(backend)
                return True
            except Exception:  # noqa: BLE001 - try the next backend
                continue

        print(f"WARNING: no interactive backend available ({candidates}); "
              "saving the figure only.")
        plt.switch_backend("Agg")
        self.config.save = True
        return False


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Views a watershed GeoJSON against the Gallatin (Logan) domain."""
    config = ViewerConfig(
        gpkg_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        geojson_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\MIHMS_routing\database"
        ),
        geojson_names=("test.geojson",),
        interactive=True,
        save=False,
    )
    WatershedViewer(config).plot()


if __name__ == "__main__":
    main()
