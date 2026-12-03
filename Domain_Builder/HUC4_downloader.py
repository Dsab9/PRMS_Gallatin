r"""Download and verify NHDPlus HR HU4 archives for a multi-HU4 build.

Fetches each HU4 staged File Geodatabase into one cache folder, using the
same archive handling as NHD_PlusHR.py (TNM Access lookup with the staged
S3 link as fallback, caching, extraction). HU4s already in the cache are not
downloaded again, so the script can be rerun after an interruption, and
NHD_PlusHR.py later reads the archives from the same folder.

Each HU4 is downloaded on its own: a failure is reported and the rest
continue. For every HU4 the report lists the extracted geodatabase, its size
on disk, and feature counts of the layers the domain builder needs, so a
truncated or incomplete archive shows up before any processing.

Outputs in ``source_dir``:

    download_qa.json       per-HU4 status, paths, sizes, layer counts
    download_config.toml   settings snapshot
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Shared helpers (PROJ setup, TOML writer).
from utils import write_toml

import pyogrio

from NHD_PlusHR import HU4Archive

# Layers the domain builder reads from each HU4 geodatabase.
REQUIRED_LAYERS = ("NHDFlowline", "NHDPlusFlowlineVAA", "NHDPlusCatchment",
                   "WBDHU12", "NHDPlusSink")  #"NHDWaterbody"


class DownloadConfig:
    """Stores download settings.

    Args:
        source_dir: Cache folder for the HU4 archives (the same folder
            NHD_PlusHR.py uses as ``source_dir``). Created if missing.
        hu4_codes: HU4 codes to download.
        overwrite: Download and extract again even if cached.
        check_layers: Count features in the required layers after
            extraction (a quick integrity check).
    """

    def __init__(
        self,
        source_dir: str | Path,
        hu4_codes: list[str] | tuple[str, ...],
        overwrite: bool = False,
        check_layers: bool = True,
    ) -> None:
        """Initializes and validates download settings."""
        self.source_dir = Path(source_dir)
        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.hu4_codes = tuple(dict.fromkeys(str(c).strip()
                                             for c in hu4_codes))
        for code in self.hu4_codes:
            if len(code) != 4 or not code.isdigit():
                raise ValueError(f"Invalid HU4 code: {code!r}")
        self.overwrite = bool(overwrite)
        self.check_layers = bool(check_layers)

    def to_dict(self) -> dict[str, Any]:
        """Returns a TOML/JSON-serializable copy of the settings."""
        return {
            "source_dir": str(self.source_dir),
            "hu4_codes": list(self.hu4_codes),
            "overwrite": self.overwrite,
            "check_layers": self.check_layers,
        }


class HU4Downloader:
    """Downloads and verifies a list of HU4 archives.

    Args:
        config: Download settings.
    """

    def __init__(self, config: DownloadConfig) -> None:
        """Initializes the downloader."""
        self.config = config

    def run(self) -> dict[str, Any]:
        """Downloads every HU4 and writes the QA report.

        Returns:
            JSON-compatible report, one entry per HU4.
        """
        cfg = self.config
        report: dict[str, Any] = {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "source_dir": str(cfg.source_dir),
            "hu4": {},
        }

        for index, hu4 in enumerate(cfg.hu4_codes, start=1):
            print(f"\n[{index}/{len(cfg.hu4_codes)}] HU4 {hu4}")
            report["hu4"][hu4] = self._one(hu4)
            status = report["hu4"][hu4]["status"]
            print(f"   {status}: {report['hu4'][hu4].get('gdb', '')}")

        entries = report["hu4"].values()
        report["ok"] = [h for h, e in report["hu4"].items()
                        if e["status"] == "ok"]
        report["failed"] = [h for h, e in report["hu4"].items()
                            if e["status"] != "ok"]
        report["total_gdb_gb"] = round(
            sum(e.get("gdb_mb", 0.0) for e in entries) / 1000.0, 2)

        (cfg.source_dir / "download_qa.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        snapshot = cfg.to_dict()
        snapshot["created_utc"] = report["created_utc"]
        write_toml(snapshot, cfg.source_dir / "download_config.toml")

        print(f"\nDone: {len(report['ok'])} ok, {len(report['failed'])} "
              f"failed, {report['total_gdb_gb']} GB extracted")
        if report["failed"]:
            print(f"Failed HU4s (rerun to retry): {report['failed']}")
        return report

    def _one(self, hu4: str) -> dict[str, Any]:
        """Downloads, extracts, and checks one HU4."""
        cfg = self.config
        t0 = time.perf_counter()
        archive = HU4Archive(hu4, cfg.source_dir)
        try:
            gdb = archive.gdb_path(overwrite=cfg.overwrite)
        except Exception as error:  # noqa: BLE001 - report and continue
            return {"status": f"failed: {type(error).__name__}: {error}",
                    "seconds": round(time.perf_counter() - t0, 1)}

        entry: dict[str, Any] = {
            "status": "ok",
            "gdb": str(gdb),
            "url": archive.url or "cached",
            "gdb_mb": round(folder_size(gdb) / 1e6, 1),
            "seconds": round(time.perf_counter() - t0, 1),
        }
        if cfg.check_layers:
            entry["layers"], missing = layer_counts(gdb)
            if missing:
                entry["status"] = f"incomplete: missing {missing}"
        return entry


def folder_size(path: Path) -> int:
    """Returns the total size of a file or folder in bytes."""
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def layer_counts(gdb: Path) -> tuple[dict[str, int], list[str]]:
    """Feature counts of the required layers, and any that are missing."""
    available = {name for name, _ in pyogrio.list_layers(gdb)}
    counts: dict[str, int] = {}
    missing: list[str] = []
    for layer in REQUIRED_LAYERS:
        if layer not in available:
            missing.append(layer)
            continue
        counts[layer] = int(pyogrio.read_info(gdb, layer=layer)["features"])
    return counts, missing


def main() -> None:
    """Downloads the HU4s covering Montana."""
    config = DownloadConfig(
        source_dir=Path(
            r"C:\Users\CND367\Documents\PRMS\shapefiles\MIHMS"
        ),
        hu4_codes=(
            "0904", "1002", "1003", "1004", "1005", "1006", "1007",
            "1008", "1009", "1010", "1011", "1012", "1701",
        ),
    )
    HU4Downloader(config).run()


if __name__ == "__main__":
    main()