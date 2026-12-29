"""Combine all PRMS parameters into files that pywatershed can run.

Inputs
    domain_cascade.nc, domain_no_cascade.nc   build_domain_tables.py
    hru_stats.parquet                         HRU_Stats
    segment_parameters.nc                     Segment_Stats
    parameter_settings.toml                   everything else

The settings file replaces or adds values, so it is the place to change
vegetation and other defaults. Each parameter is then expanded to the shape
pywatershed expects, checked against pywatershed's own list, dimensions, and
allowed range, and written with a record of where it came from.

Outputs (in ``output_dir``)
    parameters_cascade.nc       for the cascade processes
    parameters_no_cascade.nc    for pywatershed 3.0
    parameter_sources.csv       source, range, and mean of every parameter
    parameter_settings_used.toml, param_builder_config.toml   snapshots
    param_builder_qa.json       checks, and a comparison with NHM
"""

from __future__ import annotations

import json
import shutil
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pywatershed as pws
import xarray as xr

COV_TYPES = {"bare": 0, "grass": 1, "shrub": 2, "deciduous": 3, "conifer": 4}

HRU_STATS_PARAMETERS = (
    "hru_elev", "hru_slope", "hru_aspect", "cov_type", "covden_sum",
    "covden_win", "snow_intcp", "srain_intcp", "wrain_intcp",
    "hru_percent_imperv", "soil_moist_max", "soil_rechr_max_frac",
    "soil_type",
)

PROCESSES = (
    "PRMSSolarGeometry", "PRMSAtmosphere", "PRMSCanopy", "PRMSSnow",
    "PRMSRunoffNoDprst", "PRMSSoilzoneNoDprst", "PRMSGroundwaterNoDprst",
    "PRMSChannel",
)

# Shown beside the NHM area-weighted means in the QA report.
NHM_COMPARED = (
    "hru_elev", "hru_slope", "covden_sum", "covden_win", "rad_trncf",
    "snow_intcp", "soil_moist_max", "soil_rechr_max_frac", "snarea_thresh",
    "jh_coef_hru", "carea_max", "gwflow_coef",
)

# NHDPlus IDs are longer than the limit PRMS sets for NHM segment numbers.
# They are labels, so the range check skips them.
ID_PARAMETERS = {"tosegment_nhm"}

# pywatershed's metadata lists these by HRU, but its snow code needs a single
# value for the whole model, which is also how NHM stores them.
SINGLE_VALUE_PARAMETERS = {
    "albset_rna", "albset_rnm", "albset_sna", "albset_snm", "den_init",
    "den_max", "settle_const"}

SECTIONS = {
    "by_cov_type", "relation", "constant", "monthly", "curve", "multiply"}


class ParamBuilderConfig:
    """Stores parameter-builder settings.

    Args:
        tables_dir: Folder with ``domain_cascade.nc`` and
            ``domain_no_cascade.nc``.
        hru_stats_dir: Folder with the HRU statistics parquet.
        hru_stats_name: HRU statistics file name.
        segment_dir: Folder with the segment parameters.
        segment_name: Segment parameter file name.
        settings_dir: Folder with the settings file.
        settings_name: Settings file name.
        output_dir: Folder for the outputs, created if needed.
        nhm_reference: Optional CSV of NHM values to compare with.
    """

    def __init__(
        self,
        tables_dir: Path,
        hru_stats_dir: Path,
        segment_dir: Path,
        settings_dir: Path,
        output_dir: Path,
        hru_stats_name: str = "hru_stats.parquet",
        segment_name: str = "segment_parameters.nc",
        settings_name: str = "parameter_settings.toml",
        nhm_reference: Path | None = None,
    ) -> None:
        self.tables_dir = Path(tables_dir)
        self.hru_stats_path = Path(hru_stats_dir) / hru_stats_name
        self.segment_path = Path(segment_dir) / segment_name
        self.settings_path = Path(settings_dir) / settings_name
        self.output_dir = Path(output_dir)
        self.nhm_reference = Path(nhm_reference) if nhm_reference else None

        needed = [
            self.tables_dir / "domain_cascade.nc",
            self.tables_dir / "domain_no_cascade.nc",
            self.hru_stats_path, self.segment_path, self.settings_path]
        if self.nhm_reference:
            needed.append(self.nhm_reference)
        missing = [str(p) for p in needed if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Inputs not found: {missing}")


class ParamBuilder:
    """Builds, checks, and writes the PRMS parameter files."""

    def __init__(self, config: ParamBuilderConfig) -> None:
        self.config = config
        self.values: dict[str, np.ndarray] = {}
        self.sources: dict[str, str] = {}
        self.warnings: list[str] = []
        self.qa: dict[str, Any] = {}

    def run(self) -> dict[str, Any]:
        """Builds and writes the parameter files; returns the QA report."""
        self._load_files()
        self._apply_settings()
        self._add_defaults()
        self._check()
        self._write()
        return self.qa

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------

    def _load_files(self) -> None:
        cfg = self.config
        self.domains = {
            name: xr.load_dataset(cfg.tables_dir / f"domain_{name}.nc")
            for name in ("cascade", "no_cascade")}
        domain = self.domains["cascade"]
        self.nhru = domain.sizes["nhru"]
        self.nsegment = domain.sizes["nsegment"]
        self.sizes = {
            "nhru": self.nhru, "nsegment": self.nsegment, "nmonth": 12,
            "ndoy": 366, "ndeplval": 11, "scalar": 1}

        # HRU statistics must describe the same HRUs.
        stats = pd.read_parquet(cfg.hru_stats_path).sort_values("hru_id")
        if stats["hru_id"].astype(int).tolist() != list(
                range(1, self.nhru + 1)):
            raise ValueError(
                f"{cfg.hru_stats_path.name} does not match the domain's "
                f"{self.nhru} HRUs. Rerun HRU_Stats with create_parquet on.")
        missing = [c for c in HRU_STATS_PARAMETERS if c not in stats]
        if missing:
            raise ValueError(
                f"{cfg.hru_stats_path.name} has no {missing}. Run those "
                "HRU_Stats steps first.")
        if "hru_area_acres" in stats and not np.allclose(
                stats["hru_area_acres"], domain["hru_area"], rtol=1e-4):
            raise ValueError(
                "HRU areas in the statistics differ from the domain. Rerun "
                "HRU_Stats with create_parquet on.")
        for name in HRU_STATS_PARAMETERS:
            self._set(name, stats[name].to_numpy(), "HRU_Stats")

        segments = xr.load_dataset(cfg.segment_path)
        if not np.array_equal(segments["nhm_seg"], domain["nhm_seg"]):
            raise ValueError(
                f"{cfg.segment_path.name} does not match the domain's "
                "segments. Rerun Segment_Stats.")
        for name in segments.data_vars:
            self._set(name, segments[name].to_numpy(), "Segment_Stats")

        # The domain's raw slope is replaced by Segment_Stats.
        for name in domain.data_vars:
            if name not in self.values:
                self._set(name, domain[name].to_numpy(), "domain tables")

        self._set("doy", np.arange(1, 367), "day index")

        with open(cfg.settings_path, "rb") as file:
            self.settings = tomllib.load(file)
        unknown = set(self.settings) - SECTIONS
        if unknown:
            raise ValueError(f"Unknown settings sections: {sorted(unknown)}")

    def _set(self, name: str, values: Any, source: str) -> None:
        self.values[name] = np.array(values)
        self.sources[name] = source

    # ------------------------------------------------------------------
    # Settings
    # ------------------------------------------------------------------

    @staticmethod
    def _cov_codes(names: Any, parameter: str) -> list[int]:
        unknown = set(names) - set(COV_TYPES)
        if unknown:
            raise ValueError(
                f"{parameter}: unknown cover types {sorted(unknown)}; use "
                f"{list(COV_TYPES)}.")
        return [COV_TYPES[n] for n in names]

    def _apply_settings(self) -> None:
        s = self.settings
        cov = self.values["cov_type"].astype(int)

        for name, by_type in s.get("by_cov_type", {}).items():
            codes = self._cov_codes(by_type, name)
            before = self.sources.get(name)
            values = (
                self.values[name].astype(float) if before
                else np.full(self.nhru, np.nan))
            for code, value in zip(codes, by_type.values()):
                values[cov == code] = value
            types = ", ".join(by_type)
            self._set(name, values, (
                f"settings by_cov_type ({types})"
                + (f"; rest {before}" if before and len(codes) < 5 else "")))

        for name, rule in s.get("relation", {}).items():
            x = self.values[rule["x"]].astype(float)
            if rule["form"] == "exponential":
                result = rule["scale"] * np.exp(rule["rate"] * x)
            elif rule["form"] == "linear":
                result = rule["intercept"] + rule["slope"] * x
            else:
                raise ValueError(f"{name}: unknown form {rule['form']!r}.")
            result = np.clip(
                result, rule.get("min", -np.inf), rule.get("max", np.inf))
            source = f"settings relation on {rule['x']}"
            if "cov_types" in rule:
                use = np.isin(cov, self._cov_codes(rule["cov_types"], name))
                before = self.values.get(name, np.full(self.nhru, np.nan))
                result = np.where(use, result, before)
                source += f" ({', '.join(rule['cov_types'])})"
                if name in self.sources:
                    source += f"; {self.sources[name]}"
            self._set(name, result, source)

        for section in ("constant", "monthly", "curve"):
            for name, value in s.get(section, {}).items():
                meta = self._meta(name)
                dims = meta["dims"]
                if section == "monthly":
                    if "nmonth" not in dims or len(value) != 12:
                        raise ValueError(
                            f"{name} must be monthly, with 12 values.")
                    values = np.repeat(
                        np.asarray(value)[:, None], self.sizes[dims[1]], 1)
                elif section == "curve":
                    if len(value) != 11 or (np.diff(value) < 0).any():
                        raise ValueError(
                            f"{name} needs 11 values that never decrease.")
                    values = np.asarray(value)
                else:
                    values = np.full([self.sizes[d] for d in dims], value)
                self._set(name, values, f"settings {section}")

        for name, factor in s.get("multiply", {}).items():
            if name not in self.values:
                raise ValueError(f"multiply: {name} is not a known parameter.")
            self._set(
                name, self.values[name] * factor,
                f"{self.sources[name]}; times {factor}")

    @staticmethod
    def _meta(name: str) -> dict[str, Any]:
        found = pws.meta.find_variables([name])
        if name not in found:
            raise ValueError(f"{name} is not a pywatershed parameter.")
        meta = dict(found[name])
        if name in SINGLE_VALUE_PARAMETERS:
            meta["dims"] = ("scalar",)
        return meta

    def _required(self) -> dict[str, list[str]]:
        required: dict[str, list[str]] = {}
        for process in PROCESSES:
            for name in getattr(pws, process).get_parameters():
                required.setdefault(name, []).append(process)
        return required

    def _add_defaults(self) -> None:
        """Fills anything still missing from pywatershed's defaults."""
        for name in self._required():
            if name in self.values:
                continue
            meta = self._meta(name)
            if meta.get("default") is None:
                raise ValueError(f"{name} has no value and no default.")
            self._set(
                name,
                np.full([self.sizes[d] for d in meta["dims"]],
                        meta["default"]),
                "pywatershed default")
            self.warnings.append(
                f"{name} is not in the settings; pywatershed's default "
                f"{meta['default']} was used.")

    # ------------------------------------------------------------------
    # Check
    # ------------------------------------------------------------------

    def _check(self) -> None:
        required = self._required()
        problems, rows = [], []

        for name in sorted(self.values):
            values = self.values[name]
            known = bool(pws.meta.find_variables([name]))
            meta = self._meta(name) if known else {}
            dims = tuple(meta.get("dims", ()))

            if name in required:
                shape = tuple(self.sizes[d] for d in dims)
                if values.shape != shape:
                    problems.append(
                        f"{name} has shape {values.shape}, expected {shape}")

            numbers = values.astype(float)
            if not np.isfinite(numbers).all():
                problems.append(
                    f"{name} has {int((~np.isfinite(numbers)).sum())} "
                    "missing values")
            for key, outside in (("minimum", np.less), ("maximum", np.greater)):
                if name in ID_PARAMETERS:
                    break
                try:
                    limit = float(meta.get(key))
                except (TypeError, ValueError):
                    continue  # a named or missing limit
                # Allow for limits stored in single precision.
                slack = 1e-6 * max(1.0, abs(limit))
                bad = outside(
                    numbers, limit - slack if key == "minimum"
                    else limit + slack)
                if bad.any():
                    problems.append(
                        f"{name}: {int(bad.sum())} value(s) beyond the "
                        f"{key} {limit:g} (range {np.nanmin(numbers):.4g} "
                        f"to {np.nanmax(numbers):.4g})")

            rows.append({
                "parameter": name, "source": self.sources[name],
                "dimensions": " x ".join(dims) or "see domain tables",
                "units": meta.get("units", ""),
                "min": numbers.min(), "mean": numbers.mean(),
                "max": numbers.max(),
                "used_by": ", ".join(required.get(name, [])),
                "description": meta.get("desc", "")})

        if (self.values["covden_win"] > self.values["covden_sum"] + 1e-6).any():
            problems.append("covden_win is larger than covden_sum")

        if problems:
            raise ValueError(
                "Parameter problems:\n  " + "\n  ".join(problems))

        self.table = pd.DataFrame(rows)
        self.qa = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "pywatershed_version": pws.__version__,
            "nhru": self.nhru, "nsegment": self.nsegment,
            "required_parameters": len(required),
            "parameters_by_source": {
                k: int(v) for k, v in self.table.loc[
                    self.table["parameter"].isin(required), "source"]
                .str.split(r"[ ;(]").str[0].value_counts().items()},
            "cov_type_area_pct": self._cover_shares(),
            "warnings": self.warnings,
        }
        if self.config.nhm_reference:
            self.qa["area_weighted_mean_model_vs_nhm"] = self._compare_nhm()

    def _cover_shares(self) -> dict[str, float]:
        area = self.values["hru_area"]
        cov = self.values["cov_type"].astype(int)
        return {
            name: round(float(100 * area[cov == code].sum() / area.sum()), 1)
            for name, code in COV_TYPES.items()}

    def _compare_nhm(self) -> dict[str, list[float]]:
        nhm = pd.read_csv(self.config.nhm_reference)
        area = self.values["hru_area"]
        return {
            name: [
                float(f"{np.average(self.values[name], weights=area):.4g}"),
                float(f"{np.average(nhm[name], weights=nhm['hru_area']):.4g}"),
            ]
            for name in NHM_COMPARED if name in nhm}

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def _dataset(self, name: str) -> xr.Dataset:
        """Returns one complete parameter set."""
        domain = self.domains[name]
        data: dict[str, Any] = {}

        for parameter in self._required():
            meta = self._meta(parameter)
            # hru_type differs between the two files.
            values = (
                domain[parameter].to_numpy() if parameter == "hru_type"
                else self.values[parameter])
            kind = "int64" if meta["type"] == "I" else "float64"
            data[parameter] = (tuple(meta["dims"]), values.astype(kind))

        for extra in domain.data_vars:  # cascade links, hru_lon
            if extra not in data:
                data[extra] = domain[extra]
        data["hru_elev"] = ("nhru", self.values["hru_elev"].astype(float))

        return xr.Dataset(
            data,
            coords={
                "nhm_id": ("nhru", domain["nhm_id"].to_numpy()),
                "nhm_seg": ("nsegment", domain["nhm_seg"].to_numpy())},
            attrs={"created_utc": self.qa["created_utc"],
                   "settings": self.config.settings_path.name})

    def _write(self) -> None:
        cfg = self.config
        out = cfg.output_dir
        out.mkdir(parents=True, exist_ok=True)

        for name in self.domains:
            self._dataset(name).to_netcdf(out / f"parameters_{name}.nc")

        self.table.to_csv(out / "parameter_sources.csv", index=False)
        shutil.copyfile(
            cfg.settings_path, out / "parameter_settings_used.toml")
        (out / "param_builder_config.toml").write_text(
            "".join(f"{k} = {json.dumps(str(v))}\n"
                    for k, v in vars(cfg).items() if v is not None)
            + f"created_utc = {json.dumps(self.qa['created_utc'])}\n",
            encoding="utf-8")
        (out / "param_builder_qa.json").write_text(
            json.dumps(self.qa, indent=2), encoding="utf-8")
