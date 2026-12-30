"""Find LANDFIRE EVT and EVC files and turn their codes into PRMS classes.

EVC (Existing Vegetation Cover) gives each 30 m cell a lifeform and a percent
cover: 110-199 tree, 210-299 shrub, 310-399 herb, where the last two digits
are the percent. EVT (Existing Vegetation Type) names the plant community.

    PRMS cov_type       comes from
    0 bare              EVC barren, quarry, snow/ice, sparse vegetation
    1 grasses           EVC herb, crops, developed land without trees/shrubs
    2 shrubs            EVC shrub, vineyard
    3 deciduous trees   EVC tree, with a deciduous EVT
    4 coniferous trees  EVC tree, with an evergreen EVT

EVC decides the lifeform because LANDFIRE updates it for disturbance every
year and EVT only sometimes: a burned forest can be herb in EVC and still a
forest in EVT. EVT is used only to split trees into deciduous and evergreen,
from LANDFIRE's own attribute table (EVT_SBCLS, then EVT_PHYS).

Cover for the classes that carry no percent (``CLASS_COVER``) is from the
MIHMS remap covdensum2022.rmp, except open space (21), which is not in that
file and uses the developed-herbaceous value.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

COV_BARE = 0
COV_GRASS = 1
COV_SHRUB = 2
COV_DECIDUOUS = 3
COV_CONIFER = 4

TREE = -1  # placeholder until EVT splits trees into deciduous and conifer
EXCLUDED = -2  # open water
INVALID = -9  # fill, or a code LANDFIRE does not define

# EVC codes without a percent cover -> cover type.
CLASS_TYPES: dict[int, int] = {
    11: EXCLUDED,
    12: COV_BARE,  # snow/ice
    13: COV_DECIDUOUS,  # developed-upland deciduous forest
    14: COV_CONIFER,  # developed-upland evergreen forest
    15: TREE,  # developed-upland mixed forest
    16: COV_GRASS,  # developed-upland herbaceous
    17: COV_SHRUB,  # developed-upland shrubland
    21: COV_GRASS,  # developed; hru_percent_imperv holds the paved part
    22: COV_GRASS,
    23: COV_GRASS,
    24: COV_GRASS,
    25: COV_GRASS,  # roads
    31: COV_BARE,
    32: COV_BARE,  # quarries, gravel pits, well and wind pads
    61: COV_SHRUB,  # vineyard
    63: COV_GRASS,  # crops
    64: COV_GRASS,
    65: COV_GRASS,
    68: COV_GRASS,
    69: EXCLUDED,  # aquaculture
    82: COV_GRASS,
    100: COV_BARE,  # sparse vegetation canopy (under 10 percent)
}

# Percent cover for the same codes. Codes left out are 0.
CLASS_COVER: dict[int, float] = {
    13: 50, 14: 60, 15: 55, 16: 45, 17: 35, 21: 45, 22: 10, 23: 5,
    61: 80, 63: 80, 64: 80, 65: 80, 68: 80, 82: 80,
}

# Middle of the impervious range that defines each developed class. Only used
# when there is no impervious raster. Roads (25) have no defined range; the
# low-intensity value is a guess.
CLASS_IMPERVIOUS: dict[int, float] = {
    21: 0.10, 22: 0.35, 23: 0.65, 24: 0.90, 25: 0.35,
}

TABLE_URLS = (
    "https://landfire.gov/sites/default/files/CSV/LF{year}/LF{year}_EVT.csv",
    "https://landfire.gov/sites/default/files/CSV/{year}/LF{year}_EVT.csv",
)
TABLE_COLUMNS = {"VALUE", "EVT_NAME", "EVT_LF", "EVT_PHYS", "EVT_SBCLS"}


def find_landfire_raster(folder: Path, year: int, product: str) -> Path:
    """Finds the one EVT or EVC GeoTIFF for ``year`` in or below ``folder``.

    Works with the unzipped download as it comes, for example
    ``LF2025_EVT_CONUS/Tif/LC25_EVT_260.tif``.

    Raises:
        FileNotFoundError: If the folder is missing or nothing matches.
        ValueError: If several files match (pass an explicit path).
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"LANDFIRE folder does not exist: {folder}")

    tokens = (f"lc{year % 100}_", f"lf{year % 100}_", str(year))
    matches = [
        path
        for path in sorted(folder.rglob("*"))
        if path.suffix.lower() in (".tif", ".tiff")
        and product.lower() in path.name.lower()
        and any(
            token in str(path.relative_to(folder)).lower()
            for token in tokens)
    ]

    if not matches:
        raise FileNotFoundError(
            f"No {year} {product} GeoTIFF in or below {folder}. Unzip the "
            f"LANDFIRE download there, or pass the raster path yourself.")
    if len(matches) > 1:
        raise ValueError(
            f"Several {year} {product} rasters match: "
            f"{[str(m) for m in matches]}. Pass the one to use.")
    return matches[0]


def load_evt_table(
    folder: Path, year: int, path: Path | None = None
) -> tuple[pd.DataFrame, str]:
    """Returns LANDFIRE's EVT attribute table, indexed by code, and its name.

    Uses ``path`` if given, then ``LF<year>_EVT.csv`` in ``folder``, then
    downloads that file from landfire.gov into ``folder``.
    """
    table_path = Path(path) if path else Path(folder) / f"LF{year}_EVT.csv"

    if not table_path.exists():
        if path:
            raise FileNotFoundError(f"EVT table missing: {table_path}")
        _download_table(table_path, year)

    table = pd.read_csv(table_path, encoding="utf-8-sig")
    absent = TABLE_COLUMNS - set(table.columns)
    if absent:
        raise ValueError(f"{table_path} has no columns {sorted(absent)}.")
    return table.set_index("VALUE"), table_path.name


def _download_table(table_path: Path, year: int) -> None:
    error: Exception | None = None
    for url in TABLE_URLS:
        request = urllib.request.Request(
            url.format(year=year), headers={"User-Agent": "Mozilla/5.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                content = response.read()
        except OSError as problem:
            error = problem
            continue
        if content.lstrip(b"\xef\xbb\xbf").startswith(b"VALUE,"):
            table_path.write_bytes(content)
            return
    raise RuntimeError(
        f"Could not download the {year} EVT table ({error}). Get "
        f"LF{year}_EVT.csv from https://landfire.gov/vegetation/evt and save "
        f"it as {table_path}.")


def tree_types(table: pd.DataFrame, mixed_type: int) -> dict[int, int]:
    """Returns cov_type 3 or 4 for every EVT code whose lifeform is tree.

    Evergreen or deciduous comes from EVT_SBCLS. Mixed classes use EVT_PHYS:
    conifer is 4, hardwood and riparian are 3, and the rest (such as aspen
    with mixed conifer) take ``mixed_type``.
    """
    result = {}
    trees = table[table["EVT_LF"] == "Tree"]
    for code, subclass, physiognomy in zip(
            trees.index, trees["EVT_SBCLS"], trees["EVT_PHYS"]):
        subclass = str(subclass).lower()
        if subclass.startswith("evergreen"):
            result[int(code)] = COV_CONIFER
        elif subclass.startswith("deciduous"):
            result[int(code)] = COV_DECIDUOUS
        elif physiognomy == "Conifer":
            result[int(code)] = COV_CONIFER
        elif physiognomy in ("Hardwood", "Riparian"):
            result[int(code)] = COV_DECIDUOUS
        else:
            result[int(code)] = mixed_type
    return result


def classify_cells(
    evt: np.ndarray,
    evc: np.ndarray,
    evt_tree_types: dict[int, int],
    mixed_type: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classifies paired EVT and EVC cells.

    Returns:
        cov_type (or ``EXCLUDED`` / ``INVALID``), cover fraction (0-1), and
        True where EVC is tree but EVT is not a tree type; those cells take
        ``mixed_type``.
    """
    evc = np.where(np.isfinite(evc), evc, INVALID).astype(int)
    evt = np.where(np.isfinite(evt), evt, INVALID).astype(int)

    cov = np.full(evc.shape, INVALID)
    cover = np.zeros(evc.shape)

    for low, cov_type in ((110, TREE), (210, COV_SHRUB), (310, COV_GRASS)):
        inside = (evc >= low) & (evc < low + 90)
        cov[inside] = cov_type
        cover[inside] = (evc[inside] % 100) / 100.0

    for code, cov_type in CLASS_TYPES.items():
        inside = evc == code
        cov[inside] = cov_type
        cover[inside] = CLASS_COVER.get(code, 0.0) / 100.0

    tree = cov == TREE
    leaf = np.array(
        [evt_tree_types.get(code, INVALID) for code in evt[tree]], dtype=int)
    mismatch = np.zeros(evc.shape, dtype=bool)
    mismatch[tree] = leaf == INVALID
    cov[tree] = np.where(leaf == INVALID, mixed_type, leaf)

    return cov, cover, mismatch