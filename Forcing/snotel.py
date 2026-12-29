"""Compare a gridded weather source with the SNOTEL stations it covers.

Uses the NRCS AWDB web service. Each station is compared with the grid cell
it sits in, over the days both have data. Treat differences as a guide:
SNOTEL gages catch less snow in wind, older SNOTEL temperatures have known
sensor biases, and a cell's mean elevation differs from the station's.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

AWDB = "https://wcc.sc.egov.usda.gov/awdbRestApi/services/v1"
FT_TO_M = 0.3048
MM_PER_INCH = 25.4
ELEMENTS = {"PRCPSA": "prcp", "TMAX": "tmax", "TMIN": "tmin"}


def _get(path: str, **query: str) -> Any:
    url = f"{AWDB}/{path}?{urllib.parse.urlencode(query, safe=':,*')}"
    # The service sometimes refuses a request that works moments later.
    request = urllib.request.Request(
        url, headers={"User-Agent": "Mozilla/5.0"})
    for wait in (3, 10, None):
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                return json.load(response)
        except OSError:
            if wait is None:
                raise
            time.sleep(wait)


def compare_with_snotel(
    grid: xr.Dataset, cell_elevation: np.ndarray
) -> list[dict[str, Any]]:
    """Returns one comparison per active SNOTEL station in the grid window.

    ``grid`` has prcp (mm) and tmax and tmin (degrees C) on
    (time, lat, lon). Results are in inches and degrees F.
    """
    lat, lon = grid["lat"].to_numpy(), grid["lon"].to_numpy()
    days = pd.DatetimeIndex(grid["time"])
    stations = [
        s for s in _get(
            "stations", stationTriplets="*:MT:SNTL,*:WY:SNTL,*:ID:SNTL",
            activeOnly="true")
        if lat.min() < s["latitude"] < lat.max()
        and lon.min() < s["longitude"] < lon.max()]

    results = []
    for station in stations:
        row = int(np.abs(lat - station["latitude"]).argmin())
        col = int(np.abs(lon - station["longitude"]).argmin())
        reply = _get(
            "data", stationTriplets=station["stationTriplet"],
            elements=",".join(ELEMENTS), duration="DAILY",
            beginDate=f"{days[0]:%Y-%m-%d}", endDate=f"{days[-1]:%Y-%m-%d}")
        if not reply:
            continue

        z = cell_elevation[row, col]
        result: dict[str, Any] = {
            "station": station["name"],
            "station_elev_m": round(station["elevation"] * FT_TO_M),
            "cell_elev_m": round(float(z)) if np.isfinite(z) else None}
        for item in reply[0]["data"]:
            name = ELEMENTS[item["stationElement"]["elementCode"]]
            observed = pd.Series(
                {pd.Timestamp(v["date"]): v["value"] for v in item["values"]
                 if v.get("value") is not None}, dtype=float)
            model = grid[name][:, row, col].to_series()
            model = (model / MM_PER_INCH if name == "prcp"
                     else model * 1.8 + 32.0)
            both = pd.concat(
                [observed, model], axis=1, keys=["snotel", "grid"]).dropna()
            if len(both) < 300:
                continue
            if name == "prcp":
                years = len(both) / 365.25
                result["precip_in_per_yr_snotel_grid"] = [
                    round(float(both[c].sum() / years), 1)
                    for c in ("snotel", "grid")]
            else:
                error = both["grid"] - both["snotel"]
                spring = error[error.index.month.isin([3, 4, 5])]
                result[f"{name}_grid_minus_snotel_F"] = {
                    "all_year": round(float(error.mean()), 1),
                    "mar_may": round(float(spring.mean()), 1)}
        results.append(result)
    return results
