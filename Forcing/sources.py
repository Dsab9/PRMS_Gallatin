"""Gridded daily weather sources, read for a small window only.

Every source returns the same thing: an xarray Dataset on (time, lat, lon)
with ``prcp`` (mm), ``tmax`` and ``tmin`` (degrees C). Files are read over
HTTP with byte ranges, so only the blocks around the basin are transferred.
Each piece is cached, so an interrupted download picks up where it stopped.

    nldas3   NASA NLDAS-3 beta, 0.01 degree (about 1 km), 2001-2023.
             One file a day; about 3.5 MB is transferred for each day.
             Days are midnight to midnight UTC (5 pm to 5 pm Mountain
             Standard Time). I confirmed this against the hourly files.
    gridmet  gridMET, 1/24 degree (about 4 km), 1979 to about yesterday.
             One file per variable and year. Days end at midnight Mountain
             Standard Time. Recent values are provisional, so the newest
             year is downloaded again on every run.

To add a source, write a class with ``name`` and ``load`` and add it to
``SOURCES``.
"""

from __future__ import annotations

import http.client
import io
import time
import urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xarray as xr

KELVIN = 273.15

# West, south, east, north in degrees.
Bounds = tuple[float, float, float, float]


# =============================================================================
# Reading remote HDF5 files in pieces
# =============================================================================


class RemoteFile(io.RawIOBase):
    """A read-only remote file that fetches and keeps only needed blocks."""

    def __init__(self, url: str, block_size: int = 2**18) -> None:
        super().__init__()
        parts = urllib.parse.urlsplit(url)
        self._path = parts.path
        self._url = url
        self._connection = http.client.HTTPSConnection(
            parts.netloc, timeout=90)
        self._block_size = block_size
        self._blocks: dict[int, bytes] = {}
        self._position = 0
        self._connection.request("HEAD", self._path)
        response = self._connection.getresponse()
        response.read()
        if response.status == 404:
            raise FileNotFoundError(url)
        if response.status != 200:
            raise OSError(f"HTTP {response.status} for {url}")
        self._size = int(response.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = 0) -> int:
        start = {0: 0, 1: self._position, 2: self._size}[whence]
        self._position = start + offset
        return self._position

    def close(self) -> None:
        self._connection.close()
        super().close()

    def _fetch(self, first: int, last: int) -> None:
        """Fetches consecutive blocks with one request."""
        start = first * self._block_size
        stop = min((last + 1) * self._block_size, self._size) - 1
        self._connection.request(
            "GET", self._path, headers={"Range": f"bytes={start}-{stop}"})
        response = self._connection.getresponse()
        data = response.read()
        if response.status != 206 or len(data) != stop - start + 1:
            raise OSError(
                f"Partial read failed (HTTP {response.status}) for "
                f"{self._url}")
        for i in range(first, last + 1):
            offset = (i - first) * self._block_size
            self._blocks[i] = data[offset:offset + self._block_size]

    def readinto(self, buffer: memoryview) -> int:
        count = min(len(buffer), max(self._size - self._position, 0))
        if count == 0:
            return 0
        first = self._position // self._block_size
        last = (self._position + count - 1) // self._block_size
        missing = [i for i in range(first, last + 1) if i not in self._blocks]
        if missing:
            self._fetch(missing[0], missing[-1])
        data = b"".join(self._blocks[i] for i in range(first, last + 1))
        offset = self._position - first * self._block_size
        buffer[:count] = data[offset:offset + count]
        self._position += count
        return count


def read_window(
    url: str,
    variables: tuple[str, ...],
    bounds: Bounds,
    attempts: int = 5,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, dict]:
    """Reads variables inside ``bounds`` from a remote HDF5/NetCDF4 file.

    Scale, offset, and fill values are applied. Failed reads are retried
    with growing waits.

    Returns:
        Arrays by name, latitudes, longitudes, and other file information
        (``day`` values and global attributes when present).
    """
    for attempt in range(attempts):
        try:
            with RemoteFile(url) as remote, h5py.File(remote, "r") as file:
                lat, lon = file["lat"][:], file["lon"][:]
                rows = np.flatnonzero((lat >= bounds[1]) & (lat <= bounds[3]))
                cols = np.flatnonzero((lon >= bounds[0]) & (lon <= bounds[2]))
                if not len(rows) or not len(cols):
                    raise ValueError(f"The domain is outside {url}.")
                rows = slice(rows[0], rows[-1] + 1)
                cols = slice(cols[0], cols[-1] + 1)

                arrays = {}
                for name in variables:
                    data = file[name]
                    raw = data[:, rows, cols]
                    values = raw.astype("float64")
                    scale = float(np.ravel(data.attrs.get(
                        "scale_factor", 1.0))[0])
                    offset = float(np.ravel(data.attrs.get(
                        "add_offset", 0.0))[0])
                    values = values * scale + offset
                    if "_FillValue" in data.attrs:
                        fill = np.ravel(data.attrs["_FillValue"])[0]
                        values[raw == fill] = np.nan
                    arrays[name] = values

                extra = {
                    "day": file["day"][:] if "day" in file else None,
                    "attributes": {
                        k: (v.decode() if isinstance(v, bytes) else v)
                        for k, v in file.attrs.items()}}
                return arrays, lat[rows], lon[cols], extra
        except FileNotFoundError:
            raise
        except (OSError, http.client.HTTPException) as error:
            if attempt == attempts - 1:
                raise RuntimeError(
                    f"Could not read {url} after {attempts} tries: {error}"
                ) from error
            time.sleep(2.0 * 2**attempt)
    raise AssertionError("unreachable")


def save_cache(data: xr.Dataset, path: Path, bounds: Bounds) -> None:
    """Writes a cache file, so that a stopped run leaves no partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    data.attrs["bounds"] = [float(b) for b in bounds]
    data.to_netcdf(partial, encoding={
        v: {"zlib": True, "dtype": "float32"} for v in data.data_vars})
    partial.replace(path)


def load_cache(path: Path, bounds: Bounds) -> xr.Dataset | None:
    """Returns a cached piece if it was made for the same window."""
    if not path.exists():
        return None
    data = xr.load_dataset(path)
    if not np.allclose(data.attrs.get("bounds", [0.0] * 4), bounds):
        return None
    return data


# =============================================================================
# Sources
# =============================================================================


def _read_nldas3_day(
    url: str, day: pd.Timestamp, bounds: Bounds
) -> xr.Dataset:
    """Reads one NLDAS-3 day (runs in a worker process)."""
    arrays, lat, lon, _ = read_window(
        url, ("Rainf", "Tair_max", "Tair_min"), bounds)
    # The file's own time value is the end of the day, so the date comes
    # from the file name.
    return xr.Dataset(
        {
            "prcp": (("time", "lat", "lon"), arrays["Rainf"]),
            "tmax": (("time", "lat", "lon"), arrays["Tair_max"] - KELVIN),
            "tmin": (("time", "lat", "lon"), arrays["Tair_min"] - KELVIN),
        },
        coords={"time": [day], "lat": lat, "lon": lon})


class Nldas3Source:
    """NLDAS-3 beta daily forcing from NASA's public bucket."""

    name = "nldas3"
    first_day = pd.Timestamp("2001-01-01")
    last_day = pd.Timestamp("2023-12-31")
    day_definition = "midnight to midnight UTC (5 pm to 5 pm MST)"
    url = (
        "https://nasa-waterinsight.s3.us-west-2.amazonaws.com/NLDAS3/"
        "forcing/daily/{day:%Y%m}/NLDAS_FOR0010_D.A{day:%Y%m%d}.030.beta.nc")

    def __init__(self, workers: int = 8) -> None:
        self.workers = int(workers)

    def load(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        bounds: Bounds,
        cache_dir: Path,
    ) -> xr.Dataset:
        """Returns the daily grids, one cached file per month."""
        months = pd.period_range(start, end, freq="M")
        pieces: dict[pd.Period, xr.Dataset] = {}
        needed = []
        for month in months:
            cached = load_cache(self._cache(cache_dir, month), bounds)
            if cached is None:
                needed.append(month)
            else:
                pieces[month] = cached

        if needed:
            days = sum(m.days_in_month for m in needed)
            print(
                f"NLDAS-3: {len(pieces)} months cached; downloading "
                f"{len(needed)} months (about {days * 3.5 / 1000:.1f} GB).",
                flush=True)
            with ProcessPoolExecutor(self.workers) as pool:
                for month in needed:
                    pieces[month] = self._month(pool, month, bounds)
                    save_cache(
                        pieces[month], self._cache(cache_dir, month), bounds)
                    print(f"  {month} done", flush=True)

        data = xr.concat([pieces[m] for m in months], dim="time")
        return data.sel(time=slice(start, end))

    def _cache(self, folder: Path, month: pd.Period) -> Path:
        return folder / self.name / f"{self.name}_{month}.nc"

    def _month(
        self, pool: ProcessPoolExecutor, month: pd.Period, bounds: Bounds
    ) -> xr.Dataset:
        days = pd.date_range(month.start_time, periods=month.days_in_month)
        jobs = [
            pool.submit(_read_nldas3_day, self.url.format(day=d), d, bounds)
            for d in days]
        try:
            for job in as_completed(jobs):
                job.result()  # stop at the first failure
        except Exception:
            for job in jobs:
                job.cancel()
            raise
        return xr.concat([j.result() for j in jobs], dim="time")


class GridmetSource:
    """gridMET daily weather from the University of Idaho / UC Merced."""

    name = "gridmet"
    first_day = pd.Timestamp("1979-01-01")
    last_day: pd.Timestamp | None = None  # updated daily
    day_definition = "midnight to midnight Mountain Standard Time"
    url = "https://www.northwestknowledge.net/metdata/data/{file}_{year}.nc"
    files = {
        "prcp": ("pr", "precipitation_amount"),
        "tmax": ("tmmx", "air_temperature"),
        "tmin": ("tmmn", "air_temperature"),
    }

    def __init__(self, workers: int = 8) -> None:
        self.workers = int(workers)  # not needed; kept for a common call

    def load(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        bounds: Bounds,
        cache_dir: Path,
    ) -> xr.Dataset:
        """Returns the daily grids, one cached file per finished year."""
        pieces = []
        for year in range(start.year, end.year + 1):
            path = cache_dir / self.name / f"{self.name}_{year}.nc"
            data = load_cache(path, bounds)
            if data is None:
                print(f"gridMET: downloading {year}", flush=True)
                data, final = self._year(year, bounds)
                if final:
                    save_cache(data, path, bounds)
            pieces.append(data)
        data = xr.concat(pieces, dim="time")
        return data.sel(time=slice(start, end))

    def _year(self, year: int, bounds: Bounds) -> tuple[xr.Dataset, bool]:
        out, final = {}, True
        for name, (file, variable) in self.files.items():
            arrays, lat, lon, extra = read_window(
                self.url.format(file=file, year=year), (variable,), bounds)
            time_ = pd.Timestamp("1900-01-01") + pd.to_timedelta(
                extra["day"], unit="D")
            values = arrays[variable]
            if name != "prcp":
                values = values - KELVIN
            out[name] = xr.DataArray(
                values, dims=("time", "lat", "lon"),
                coords={"time": time_, "lat": lat, "lon": lon})
            whole_year = len(time_) >= 365
            permanent = extra["attributes"].get("last_permanent_slice")
            final &= whole_year and (
                permanent is None or int(permanent) >= len(time_))
        # Variables can be updated at different times; keep shared days.
        return xr.merge(
            [v.rename(k) for k, v in out.items()], join="inner"), final


SOURCES = {Nldas3Source.name: Nldas3Source, GridmetSource.name: GridmetSource}
