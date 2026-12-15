r"""QA maps for the domain builder.

Single plotting module for the workflow. Three maps:

    1. network_map
       Catchment boundaries (no fill), natural flowlines, removed flowlines
       by reason, and reconnection paths.
       Layers: natural_catchments, natural_flowlines, removed_flowlines,
       natural_repairs.

    2. routing_status_map
       Model catchments filled by routing status, with model segments.
       Layers: model_catchments, model_segments.

    3. catchment_routing_map
       Domain catchments with an arrow from each catchment to its downstream
       catchment, colored by how it was routed, with model segments.
       Layers: domain_catchments, model_segments.

Colors use the Okabe-Ito colorblind-safe palette, and every category also
differs by line style, line weight, or fill so no distinction depends on
color alone. Legends report counts (and areas for polygons).

Arrows start and end at each catchment's representative point rather than
its centroid; a representative point is always inside the polygon, which
matters for long, curved canal catchments whose centroid can fall outside.

Interactive mode (``interactive=True``) also opens each map in a popup
window with the standard pan/zoom toolbar. Clicking a catchment shows its
IDs and routing fields in an info box; clicking empty map clears it. Popups
open when ``plot_all`` finishes (or when ``show`` is called) and the script
waits until they are closed. Figures are still saved unless ``save=False``.

Any map whose layers are missing is skipped with a message, so this can run
after any stage. Legend counts describe what is in view: the whole domain,
or only features intersecting ``extent`` for zoomed maps. All maps take an optional ``extent`` (minx, miny, maxx,
maxy in ``work_crs``) for zoomed views; ``extent_around`` builds one from
catchment IDs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, column helpers).
from utils import lower_columns

import geopandas as gpd
import matplotlib
import matplotlib.pyplot as plt
import shapely
import numpy as np
import pandas as pd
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
    "grey": "#999999",
    "light_grey": "#E6E6E6",
}

# Map 1: removed flowlines by flow_class (color + line style).
REMOVED_STYLES = {
    "artificial": ("Canal / ditch / pipeline", OI["orange"], (0, (4, 2))),
    "minor_divergence": ("Minor divergence", OI["purple"], (0, (1, 1.5))),
    "divergence_branch": ("Divergence branch", OI["purple"],
                          (0, (5, 2, 1, 2))),
    "canal_fed_branch": ("Canal-fed reach", OI["vermillion"],
                         (0, (3, 1, 1, 1, 1, 1))),
}

# Map 2: routing_status fills (Routing.py output). Routed is neutral so
# the catchments that still need work stand out.
STATUS_STYLES = {
    "routed": ("Routed", OI["light_grey"], None),
    "pending_ditch": ("Pending: ditch", OI["orange"], None),
    "pending_via_ditch": ("Pending: via ditch", OI["yellow"], "///"),
    "pending_no_downstream": ("Pending: no downstream", OI["vermillion"],
                              "xx"),
    "pending_sink": ("Pending: NHD sink", OI["sky_blue"], None),
    "pending_missing_flowline": ("Pending: missing flowline", OI["grey"],
                                 "..."),
    "receiver_not_in_network": ("Receiver not in network", OI["purple"],
                                "\\\\\\"),
}

# Map 3: final routing_status fills (Finalize_Routing.py output).
FINAL_STYLES = {
    "routed": ("Routed by network", OI["light_grey"], None),
    "routed_orphan": ("Routed orphan", OI["yellow"], None),
    "routed_piece": ("Ditch piece (terrain routed)", OI["orange"], None),
    "routed_huc12": ("Re-routed inside HUC12", OI["green"], "..."),
    "routed_to_sink": ("Routed to retained sink", OI["purple"], "///"),
    "sink_retained": ("Retained sink", OI["sky_blue"], None),
    "unresolved": ("Unresolved", OI["grey"], "xx"),
}

# Map 3 arrows by final routing_status of the source catchment.
ARROW_STYLES = {
    "routed": ("Network routing", "#555555", 0.0012),
    "routed_orphan": ("Orphan routing", OI["vermillion"], 0.0018),
    "routed_piece": ("Ditch piece routing", OI["orange"], 0.0018),
    "routed_huc12": ("HUC12 re-routing", OI["green"], 0.0018),
    "routed_to_sink": ("Routing to sink", OI["purple"], 0.0018),
}


# Fields shown when a catchment is clicked in interactive mode.
CLICK_FIELDS = {
    "network_map": ("catchment_id", "network_role", "hru_routing",
                    "to_source_id", "hru_to_source_id", "area_km2"),
    "routing_status_map": ("catchment_id", "hru_id", "routing_status",
                           "hru_routing", "hru_segment", "to_catchment_id",
                           "hru_to_source_id"),
    "catchment_routing_map": ("catchment_id", "hru_id", "routing_status",
                              "pending_status", "orphan_method",
                              "to_catchment_id", "hru_segment",
                              "orphan_purity", "sink_depth_m"),
}

INTERACTIVE_BACKENDS = ("QtAgg", "TkAgg")


# =============================================================================
# Configuration
# =============================================================================


class PlotConfig:
    """Stores plotting settings.

    Args:
        data_dir: Folder containing the GeoPackage.
        gpkg_name: GeoPackage file name.
        output_dir: Folder for figures. Defaults to data_dir/domain_qa/plots.
        work_crs: CRS for plotting and extents.
        dpi: Output resolution.
        figsize: Figure size in inches.
        interactive: Open each map in a popup window with pan/zoom and
            click-to-inspect catchments.
        save: Save figures to ``output_dir``.
        backend: Interactive Matplotlib backend; None tries QtAgg, then
            TkAgg. Ignored when ``interactive`` is False.
    """

    def __init__(
        self,
        data_dir: str | Path,
        gpkg_name: str,
        output_dir: str | Path | None = None,
        work_crs: str = "EPSG:5070",
        dpi: int = 300,
        figsize: tuple[float, float] = (14.0, 16.0),
        interactive: bool = False,
        save: bool = True,
        backend: str | None = None,
    ) -> None:
        """Initializes plotting settings."""
        self.data_dir = Path(data_dir)
        self.gpkg_name = str(gpkg_name)
        if not self.gpkg_path.exists():
            raise FileNotFoundError(f"GeoPackage not found: {self.gpkg_path}")

        self.output_dir = (
            Path(output_dir) if output_dir is not None
            else self.data_dir / "domain_qa" / "plots"
        )
        self.work_crs = str(work_crs)
        self.dpi = int(dpi)
        self.figsize = tuple(figsize)
        self.interactive = bool(interactive)
        self.save = bool(save)
        self.backend = backend

        if not (self.interactive or self.save):
            raise ValueError("Set interactive=True, save=True, or both.")

    @property
    def gpkg_path(self) -> Path:
        """Returns the GeoPackage path."""
        return self.data_dir / self.gpkg_name


def _coords(boundary: Any) -> list[tuple[float, float]]:
    """Returns boundary coordinates with NaN breaks between parts, for a
    single plot call."""
    parts = getattr(boundary, "geoms", [boundary])
    coords: list[tuple[float, float]] = []
    for part in parts:
        coords.extend(part.coords)
        coords.append((np.nan, np.nan))
    return coords


# =============================================================================
# Plotter
# =============================================================================


class DomainPlotter:
    """Draws the domain-builder QA maps.

    Args:
        config: Plotting settings.
    """

    def __init__(self, config: PlotConfig) -> None:
        """Initializes the plotter and lists available layers."""
        self.config = config
        self.available = {
            name for name, _ in pyogrio.list_layers(config.gpkg_path)
        }
        self._cache: dict[str, gpd.GeoDataFrame] = {}
        self._open_figures: list[Any] = []
        self.config.interactive = self._select_backend()

    def _select_backend(self) -> bool:
        """Uses a GUI backend for popups, or Agg for save-only runs.

        Returns:
            Whether interactive display is available.
        """
        if not self.config.interactive:
            plt.switch_backend("Agg")
            return False

        candidates = (
            (self.config.backend,) if self.config.backend
            else INTERACTIVE_BACKENDS
        )
        for backend in candidates:
            try:
                plt.switch_backend(backend)
                return True
            except Exception:  # noqa: BLE001 - try the next backend
                continue

        print(
            f"WARNING: no interactive backend available ({candidates}); "
            "saving figures only."
        )
        plt.switch_backend("Agg")
        if not self.config.save:
            self.config.save = True
        return False

    def show(self, block: bool = True) -> None:
        """Opens all pending map windows.

        Args:
            block: Wait until the windows are closed.
        """
        if not self._open_figures:
            return
        plt.show(block=block)
        if block:
            self._open_figures.clear()

    # ------------------------------------------------------------------
    # Public entry points
    # ------------------------------------------------------------------

    def plot_all(
        self,
        extent: tuple[float, float, float, float] | None = None,
        suffix: str = "",
    ) -> dict[str, Path]:
        """Draws every map whose layers exist.

        Args:
            extent: Optional (minx, miny, maxx, maxy) zoom in work_crs.
            suffix: Appended to file names, for example ``"_valley"``.

        Returns:
            Map name to saved path, for maps that were drawn.
        """
        outputs: dict[str, Path] = {}
        for name, method in (
            ("network_map", self.plot_network),
            ("routing_status_map", self.plot_routing_status),
            ("catchment_routing_map", self.plot_catchment_routing),
        ):
            path = method(extent=extent, suffix=suffix)
            if path is not None:
                outputs[name] = path

        if self.config.interactive:
            self.show()
        return outputs

    def extent_around(
        self,
        catchment_ids: list[str],
        buffer_m: float = 2000.0,
        layer: str = "model_catchments",
    ) -> tuple[float, float, float, float]:
        """Returns an extent around catchments, for zoomed maps.

        Args:
            catchment_ids: Catchment IDs to frame.
            buffer_m: Margin in meters.
            layer: Layer holding the catchments.
        """
        catchments = self._layer(layer)
        subset = catchments[
            catchments["catchment_id"].astype(str).isin(
                [str(c) for c in catchment_ids]
            )
        ]
        if subset.empty:
            raise ValueError("None of the catchment IDs were found.")
        minx, miny, maxx, maxy = subset.total_bounds
        return (minx - buffer_m, miny - buffer_m,
                maxx + buffer_m, maxy + buffer_m)

    # ------------------------------------------------------------------
    # Map 1: network
    # ------------------------------------------------------------------

    def plot_network(
        self,
        extent: tuple[float, float, float, float] | None = None,
        suffix: str = "",
    ) -> Path | None:
        """Catchment outlines, natural and removed flowlines, and repairs."""
        needed = ("natural_catchments", "natural_flowlines")
        if not self._has(needed, "network_map"):
            return None

        catchments = self._layer("natural_catchments")
        frame = catchments
        catchments = self._in_view(catchments, extent)
        natural = self._in_view(self._layer("natural_flowlines"), extent)
        removed = self._in_view(
            self._layer("removed_flowlines", required=False), extent
        )
        repairs = self._in_view(
            self._layer("natural_repairs", required=False), extent
        )

        figure, axis = self._figure()
        handles: list[Any] = []

        catchments.boundary.plot(ax=axis, color="#BBBBBB", linewidth=0.2,
                                 zorder=1)
        handles.append(Line2D([0], [0], color="#BBBBBB", lw=1,
                              label=f"Catchment boundary ({len(catchments):,})"))

        if removed is not None and not removed.empty:
            for flow_class, (label, color, dash) in REMOVED_STYLES.items():
                subset = removed[removed["flow_class"] == flow_class]
                if subset.empty:
                    continue
                subset.plot(ax=axis, color=color, linewidth=0.7,
                            linestyle=dash, zorder=2)
                handles.append(Line2D(
                    [0], [0], color=color, lw=1.5, linestyle=dash,
                    label=f"Removed: {label} ({len(subset):,})",
                ))

        natural.plot(ax=axis, color=OI["blue"], linewidth=0.6, zorder=3)
        handles.append(Line2D([0], [0], color=OI["blue"], lw=1.5,
                              label=f"Natural flowline ({len(natural):,})"))

        if repairs is not None and not repairs.empty:
            accepted = repairs[repairs["method"].notna()]
            failed = repairs[repairs["method"].isna()]
            if not accepted.empty:
                accepted.plot(ax=axis, color=OI["green"], linewidth=1.6,
                              zorder=4)
                handles.append(Line2D(
                    [0], [0], color=OI["green"], lw=2.5,
                    label=f"Reconnection path ({len(accepted):,})",
                ))
            if not failed.empty:
                failed.plot(ax=axis, color=OI["black"], linewidth=1.0,
                            linestyle=(0, (1, 1)), zorder=4)
                handles.append(Line2D(
                    [0], [0], color=OI["black"], lw=1.5,
                    linestyle=(0, (1, 1)),
                    label=f"Failed reconnection attempt ({len(failed):,})",
                ))

        self._outlet(axis, natural, handles)
        return self._finish(
            figure, axis, handles, extent, frame,
            "Natural network, removed flowlines, and reconnections",
            f"network_map{suffix}.png",
            click_layer=frame, map_name="network_map",
        )

    # ------------------------------------------------------------------
    # Map 2: routing status
    # ------------------------------------------------------------------

    def plot_routing_status(
        self,
        extent: tuple[float, float, float, float] | None = None,
        suffix: str = "",
    ) -> Path | None:
        """Model catchments filled by routing status, with segments."""
        needed = ("model_catchments", "model_segments")
        if not self._has(needed, "routing_status_map"):
            return None

        frame = self._layer("model_catchments")
        catchments = self._in_view(frame, extent)
        segments = self._in_view(self._layer("model_segments"), extent)

        figure, axis = self._figure()
        handles = self._category_fill(axis, catchments, "routing_status",
                                      STATUS_STYLES)

        segments.plot(ax=axis, color=OI["black"], linewidth=0.45, zorder=3)
        handles.append(Line2D([0], [0], color=OI["black"], lw=1.2,
                              label=f"Model segment ({len(segments):,})"))

        self._outlet(axis, segments, handles)
        return self._finish(
            figure, axis, handles, extent, frame,
            "Catchment routing status after Routing.py",
            f"routing_status_map{suffix}.png",
            click_layer=frame, map_name="routing_status_map",
        )

    # ------------------------------------------------------------------
    # Map 3: catchment-to-catchment routing
    # ------------------------------------------------------------------

    def plot_catchment_routing(
        self,
        extent: tuple[float, float, float, float] | None = None,
        suffix: str = "",
    ) -> Path | None:
        """Domain catchments with downstream-catchment arrows and segments."""
        needed = ("domain_catchments", "model_segments")
        if not self._has(needed, "catchment_routing_map"):
            return None

        catchments = self._layer("domain_catchments")
        segments = self._in_view(self._layer("model_segments"), extent)

        figure, axis = self._figure()
        handles = self._category_fill(
            axis, self._in_view(catchments, extent), "routing_status",
            FINAL_STYLES,
        )

        segments.plot(ax=axis, color=OI["blue"], linewidth=0.45, alpha=0.8,
                      zorder=3)
        handles.append(Line2D([0], [0], color=OI["blue"], lw=1.2,
                              label=f"Model segment ({len(segments):,})"))

        handles += self._routing_arrows(axis, catchments, extent)

        self._outlet(axis, segments, handles)
        return self._finish(
            figure, axis, handles, extent, catchments,
            "Catchment-to-catchment routing (domain)",
            f"catchment_routing_map{suffix}.png",
            click_layer=catchments, map_name="catchment_routing_map",
        )

    def _routing_arrows(
        self,
        axis: Any,
        catchments: gpd.GeoDataFrame,
        extent: tuple[float, float, float, float] | None,
    ) -> list[Any]:
        """Draws arrows from each catchment to its to_catchment_id."""
        points = catchments.set_index(
            catchments["catchment_id"].astype(str)
        ).geometry.representative_point()

        links = catchments[["catchment_id", "to_catchment_id",
                            "routing_status"]].copy()
        links["catchment_id"] = links["catchment_id"].astype(str)
        links = links[links["to_catchment_id"].notna()]
        links["to_catchment_id"] = links["to_catchment_id"].astype(str)
        links = links[links["to_catchment_id"].isin(points.index)]

        start = points.loc[links["catchment_id"]].values
        end = points.loc[links["to_catchment_id"]].values
        links["x0"] = [p.x for p in start]
        links["y0"] = [p.y for p in start]
        links["dx"] = [e.x - s.x for s, e in zip(start, end)]
        links["dy"] = [e.y - s.y for s, e in zip(start, end)]

        if extent is not None:
            minx, miny, maxx, maxy = extent
            inside = (links["x0"].between(minx, maxx)
                      & links["y0"].between(miny, maxy))
            links = links[inside]

        # Thinner arrows for full-basin views, heavier when zoomed in.
        scale = 1.0 if extent is None else 2.2

        handles: list[Any] = []
        for status, (label, color, width) in ARROW_STYLES.items():
            subset = links[links["routing_status"] == status]
            if subset.empty:
                continue
            axis.quiver(
                subset["x0"], subset["y0"], subset["dx"], subset["dy"],
                angles="xy", scale_units="xy", scale=1, color=color,
                width=width * scale, headwidth=4, headlength=5,
                headaxislength=4.5, zorder=5 if status == "routed" else 6,
            )
            handles.append(Line2D(
                [0], [0], color=color, lw=1.5, marker=">", markersize=6,
                markevery=[1], label=f"{label} ({len(subset):,})",
            ))
        return handles

    # ------------------------------------------------------------------
    # Shared drawing helpers
    # ------------------------------------------------------------------

    def _category_fill(
        self,
        axis: Any,
        catchments: gpd.GeoDataFrame,
        field: str,
        styles: dict[str, tuple[str, str, str | None]],
    ) -> list[Any]:
        """Fills polygons by category with color plus hatching."""
        handles: list[Any] = []
        area = catchments.geometry.area / 1e6

        for value, (label, color, hatch) in styles.items():
            subset = catchments[catchments[field] == value]
            if subset.empty:
                continue
            subset.plot(ax=axis, facecolor=color, edgecolor="purple",
                        linewidth=0.15, hatch=hatch, zorder=1)
            handles.append(Patch(
                facecolor=color, edgecolor="#666666", hatch=hatch,
                label=(f"{label} ({len(subset):,}; "
                       f"{area[subset.index].sum():,.0f} km²)"),
            ))

        other = catchments[~catchments[field].isin(styles)]
        if not other.empty:
            other.plot(ax=axis, facecolor="white", edgecolor=OI["black"],
                       linewidth=0.3, zorder=1)
            handles.append(Patch(facecolor="white", edgecolor=OI["black"],
                                 label=f"Other ({len(other):,})"))
        return handles

    def _outlet(
        self,
        axis: Any,
        lines: gpd.GeoDataFrame,
        handles: list[Any],
    ) -> None:
        """Marks every outlet flowline or segment (a domain such as an HU4
        can drain out in several places); markers shrink when there are
        many."""
        if "is_outlet" not in lines.columns:
            return
        outlet = lines[lines["is_outlet"] == 1]
        if outlet.empty:
            return
        points = [g.interpolate(0.5, normalized=True)
                  for g in outlet.geometry]
        size = 140 if len(points) <= 5 else 60 if len(points) <= 50 else 25
        axis.scatter([p.x for p in points], [p.y for p in points], s=size,
                     marker="*", color=OI["vermillion"],
                     edgecolor=OI["black"], linewidth=0.6, zorder=10)
        label = "Outlet" if len(points) == 1 else f"Outlets ({len(points)})"
        handles.append(Line2D([0], [0], marker="*", color="w",
                              markerfacecolor=OI["vermillion"],
                              markeredgecolor=OI["black"], markersize=13,
                              label=label))

    @staticmethod
    def _in_view(
        gdf: gpd.GeoDataFrame | None,
        extent: tuple[float, float, float, float] | None,
    ) -> gpd.GeoDataFrame | None:
        """Returns features intersecting the extent (all if None), so
        legend counts describe what is shown."""
        if gdf is None or extent is None or gdf.empty:
            return gdf
        minx, miny, maxx, maxy = extent
        return gdf.cx[minx:maxx, miny:maxy]

    def _figure(self) -> tuple[Any, Any]:
        """Creates a figure and axes."""
        return plt.subplots(figsize=self.config.figsize)

    def _finish(
        self,
        figure: Any,
        axis: Any,
        handles: list[Any],
        extent: tuple[float, float, float, float] | None,
        frame: gpd.GeoDataFrame,
        title: str,
        file_name: str,
        click_layer: gpd.GeoDataFrame | None = None,
        map_name: str = "",
    ) -> Path | None:
        """Sets extent, legend, and title; saves and/or keeps the figure
        open for interactive display."""
        if extent is None:
            minx, miny, maxx, maxy = frame.total_bounds
            pad = 0.02 * max(maxx - minx, maxy - miny)
            extent = (minx - pad, miny - pad, maxx + pad, maxy + pad)

        axis.set_xlim(extent[0], extent[2])
        axis.set_ylim(extent[1], extent[3])
        axis.set_aspect("equal")
        axis.set_axis_off()
        axis.set_title(title, fontsize=15, fontweight="bold")
        axis.legend(handles=handles, loc="upper left",
                    bbox_to_anchor=(1.01, 1.0), fontsize=9,
                    framealpha=0.95, borderpad=0.8)

        path = None
        if self.config.save:
            self.config.output_dir.mkdir(parents=True, exist_ok=True)
            path = self.config.output_dir / file_name
            figure.savefig(path, dpi=self.config.dpi, bbox_inches="tight",
                           facecolor="white")
            print(f"Saved {path}")

        if self.config.interactive:
            figure.canvas.manager.set_window_title(title)
            if click_layer is not None:
                self._attach_inspector(figure, axis, click_layer,
                                       CLICK_FIELDS.get(map_name, ()))
            self._open_figures.append(figure)
        else:
            plt.close(figure)

        return path

    def _attach_inspector(
        self,
        figure: Any,
        axis: Any,
        layer: gpd.GeoDataFrame,
        fields: tuple[str, ...],
    ) -> None:
        """Shows a catchment's fields when it is clicked.

        Ignores clicks while a pan or zoom tool is active, so navigation
        still works normally.
        """
        fields = tuple(f for f in fields if f in layer.columns)
        geometries = layer.geometry.values
        tree = shapely.STRtree(geometries)
        info = axis.text(
            0.01, 0.01, "", transform=axis.transAxes, fontsize=9,
            va="bottom", ha="left", zorder=20, family="monospace",
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white",
                  "edgecolor": OI["black"], "alpha": 0.95},
            visible=False,
        )
        highlight: list[Any] = []

        def on_click(event: Any) -> None:
            toolbar = getattr(figure.canvas, "toolbar", None)
            if toolbar is not None and getattr(toolbar, "mode", ""):
                return
            if event.inaxes is not axis or event.xdata is None:
                return

            for artist in highlight:
                artist.remove()
            highlight.clear()

            point = shapely.Point(event.xdata, event.ydata)
            hits = tree.query(point, predicate="intersects")
            if len(hits) == 0:
                info.set_visible(False)
                figure.canvas.draw_idle()
                return

            row = layer.iloc[int(hits[0])]
            lines = []
            for field in fields:
                value = row[field]
                if isinstance(value, float):
                    value = "" if np.isnan(value) else f"{value:.3f}"
                lines.append(f"{field:<18} {value}")
            info.set_text("\n".join(lines))
            info.set_visible(True)

            outline = gpd.GeoSeries([row.geometry], crs=layer.crs).boundary
            highlight.extend(
                axis.plot(*np.asarray(_coords(outline.iloc[0])).T,
                          color=OI["black"], linewidth=2.2, zorder=19)
            )
            figure.canvas.draw_idle()

        figure.canvas.mpl_connect("button_press_event", on_click)

    # ------------------------------------------------------------------
    # Layer access
    # ------------------------------------------------------------------

    def _has(self, layers: tuple[str, ...], map_name: str) -> bool:
        """Returns True if all layers exist; otherwise prints a skip note."""
        missing = [layer for layer in layers if layer not in self.available]
        if missing:
            print(f"Skipping {map_name}: missing layers {missing}")
            return False
        return True

    def _layer(
        self,
        name: str,
        required: bool = True,
    ) -> gpd.GeoDataFrame | None:
        """Reads (and caches) a layer in the working CRS."""
        if name in self._cache:
            return self._cache[name]
        if name not in self.available:
            if required:
                raise ValueError(f"Layer {name!r} not found.")
            return None
        gdf = lower_columns(
            gpd.read_file(self.config.gpkg_path, layer=name)
        ).to_crs(self.config.work_crs)
        self._cache[name] = gdf
        return gdf


# =============================================================================
# Standalone runner
# =============================================================================


def main() -> None:
    """Draws all QA maps for the Gallatin, full basin."""
    config = PlotConfig(
        data_dir=Path(
            r"C:\Users\CND367\Documents\Python_Scripts\PRMS"
            r"\PRMS_Gallatin\Domain_Builder\Logan"
        ),
        gpkg_name="nhdhr.gpkg",
        interactive=True,   # popups with pan/zoom and click-to-inspect
        save=True,
    )

    plotter = DomainPlotter(config)

    # plotter.plot_network()
    # plotter.plot_routing_status()
    plotter.plot_catchment_routing()
    plotter.show()

    # All maps at once (opens all windows at the end when interactive).
    # plotter.plot_all()

    # Zoomed example: frame a few catchments with a 3 km margin.
    # extent = plotter.extent_around(["23002900012345"], buffer_m=3000)
    # plotter.plot_all(extent=extent, suffix="_zoom")


if __name__ == "__main__":
    main()