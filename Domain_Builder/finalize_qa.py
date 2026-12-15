r"""QA checks for the finalized routing (used by Finalize_Routing.py).

Every check reads the final unit table (catchments and ditch pieces, indexed
by ``catchment_id``) and the routing map ``to`` (unit -> downstream unit or
None). None of them change routing; they flag units for review.

    lateral_exits            units draining into a HUC12 other than their
                             own or its WBD ToHUC (HUC12 conflicts)
    huc12_exit_table         per HUC12: exits, where they go, conflicts,
                             internal terminals, closed HUC12s
    trace_contributor_check  repair-trace contributors that are not upstream
                             of their receiver in the final tree
    enclosure_check          units mostly enclosed by a HUC12 drainage group
                             they do not drain to (holes a watershed lookup
                             would leave)
    routing_gaps             distance between each unit and its receiver
                             (non-adjacent routing links)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import Polygon


# =============================================================================
# Routing helpers
# =============================================================================


def reaches(to: dict[str, str | None], start: str, target: str,
            limit: int = 1_000_000) -> bool:
    """True if ``target`` lies on the downstream path from ``start``
    (``start`` itself included)."""
    node = start
    for _ in range(limit):
        if node is None:
            return False
        if node == target:
            return True
        node = to.get(node)
    return False


def terminals(to: dict[str, str | None]) -> dict[str, str]:
    """Maps every unit to the last unit on its downstream path.

    A path that loops (it should not) ends at the first repeated unit.
    """
    out: dict[str, str] = {}
    for start in to:
        if start in out:
            continue
        path = []
        seen = set()
        node = start
        while True:
            if node in out:
                end = out[node]
                break
            path.append(node)
            seen.add(node)
            nxt = to.get(node)
            if nxt is None or nxt not in to or nxt in seen:
                end = node
                break
            node = nxt
        for item in path:
            out[item] = end
    return out


def is_valid_exit(huc: Any, to_huc: Any, tohuc: dict[str, str]) -> bool:
    """True if a link from HUC12 ``huc`` into ``to_huc`` is allowed.

    Allowed: staying in the HUC12, entering its WBD ToHUC, or either end
    having no HUC12 (outside every HUC12, so nothing to enforce).
    """
    if not isinstance(huc, str) or not isinstance(to_huc, str):
        return True
    return to_huc == huc or to_huc == tohuc.get(huc)


def lateral_exits(
    cat: pd.DataFrame,
    to: dict[str, str | None],
    tohuc: dict[str, str],
) -> list[str]:
    """Units whose receiver is in a HUC12 other than their own or its
    WBD ToHUC."""
    huc = cat["huc12"].to_dict()
    return [u for u, t in to.items()
            if t is not None and t in huc
            and not is_valid_exit(huc.get(u), huc.get(t), tohuc)]


# =============================================================================
# HUC12 exits
# =============================================================================


def huc12_exit_table(
    cat: pd.DataFrame,
    to: dict[str, str | None],
    tohuc: dict[str, str],
    in_domain_hucs: set[str],
) -> pd.DataFrame:
    """One row per HUC12 describing how its units leave it.

    Columns: ``n_units``, ``area_km2``, ``wbd_tohuc``, ``n_exits`` (units
    draining into another HUC12), ``exit_hucs``, ``n_valid_exits`` (into
    the WBD ToHUC), ``n_lateral_exits`` (anywhere else), ``n_outlets``
    (units with no receiver that are domain outlets), ``n_terminals`` (units
    with no receiver that are not domain outlets: retained sinks and
    unresolved units), and ``closed``: 1 when nothing leaves the HUC12 and
    its WBD ToHUC is in the domain, so its water never reaches the HUC12
    downstream of it.
    """
    huc = cat["huc12"].to_dict()
    area = (cat.geometry.area / 1e6).to_dict()
    status = cat["routing_status"].to_dict()
    rows: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "n_units": 0, "area_km2": 0.0, "n_exits": 0, "exit_hucs": set(),
        "n_valid_exits": 0, "n_lateral_exits": 0, "n_outlets": 0,
        "n_terminals": 0})
    for u, h in huc.items():
        if not isinstance(h, str):
            continue
        row = rows[h]
        row["n_units"] += 1
        row["area_km2"] += area[u]
        t = to.get(u)
        if t is None:
            if status.get(u) == "routed":
                row["n_outlets"] += 1
            else:
                row["n_terminals"] += 1
            continue
        th = huc.get(t)
        if not isinstance(th, str) or th == h:
            continue
        row["n_exits"] += 1
        row["exit_hucs"].add(th)
        if th == tohuc.get(h):
            row["n_valid_exits"] += 1
        else:
            row["n_lateral_exits"] += 1
    out = []
    for h, row in sorted(rows.items()):
        down = tohuc.get(h)
        closed = (row["n_exits"] == 0 and row["n_outlets"] == 0
                  and isinstance(down, str) and down in in_domain_hucs)
        out.append({
            "huc12": h, "wbd_tohuc": down or "",
            "n_units": row["n_units"],
            "area_km2": round(row["area_km2"], 4),
            "n_exits": row["n_exits"],
            "exit_hucs": ",".join(sorted(row["exit_hucs"])),
            "n_valid_exits": row["n_valid_exits"],
            "n_lateral_exits": row["n_lateral_exits"],
            "n_outlets": row["n_outlets"],
            "n_terminals": row["n_terminals"],
            "closed": int(closed),
        })
    return pd.DataFrame(out)


# =============================================================================
# Trace contributors
# =============================================================================


def _id_list(text: Any) -> list[str]:
    if not isinstance(text, str) or not text:
        return []
    return [x for x in text.split(",") if x]


def trace_contributor_check(
    cat: pd.DataFrame,
    to: dict[str, str | None],
    pieces_of: dict[str, list[str]],
) -> pd.DataFrame:
    """Classifies every recorded trace contributor against the final tree.

    The refactor step records, on a repair's receiver, the catchments (and
    ditch pieces) the repair path crossed. In a single routing tree a
    contributor is either already upstream of its receiver or it is not;
    the query-time "add contributors" step is gone, so the second kind is
    flagged for monitoring.

    Classes:
        redundant    the contributor drains to the receiver anyway
        off_tree     the contributor drains somewhere else
        loop_risk    the receiver drains to the contributor (adding the
                     contributor's area upstream would close a loop)
        missing      the contributor is not a final unit

    Contributor IDs that are retired ditch catchments are expanded to their
    pieces (``pieces_of``).

    Returns:
        One row per (receiver, contributor) with ``class``, ``area_km2``,
        ``contributor_role``, and ``contributor_huc12``.
    """
    area = (cat.geometry.area / 1e6).to_dict()
    role = cat.get("network_role", pd.Series("", index=cat.index)).to_dict()
    huc = cat["huc12"].to_dict()
    rows = []
    for column in ("trace_contributor_ids", "trace_contributor_part_ids"):
        if column not in cat.columns:
            continue
        for receiver, text in cat[column].items():
            for raw in _id_list(text):
                for c in pieces_of.get(raw, [raw]):
                    if c not in to:
                        kind = "missing"
                    elif reaches(to, c, receiver):
                        kind = "redundant"
                    elif reaches(to, receiver, c):
                        kind = "loop_risk"
                    else:
                        kind = "off_tree"
                    rows.append({
                        "receiver_id": receiver,
                        "contributor_id": c,
                        "recorded_as": raw,
                        "source_column": column,
                        "class": kind,
                        "area_km2": round(float(area.get(c, 0.0)), 5),
                        "contributor_role": role.get(c, ""),
                        "contributor_huc12": huc.get(c, ""),
                        "receiver_huc12": huc.get(receiver, ""),
                    })
    columns = ["receiver_id", "contributor_id", "recorded_as",
               "source_column", "class", "area_km2", "contributor_role",
               "contributor_huc12", "receiver_huc12"]
    return pd.DataFrame(rows, columns=columns).drop_duplicates(
        ["receiver_id", "contributor_id"])


# =============================================================================
# Enclosures (watershed holes)
# =============================================================================


def huc12_exit_of(
    cat: pd.DataFrame,
    to: dict[str, str | None],
) -> dict[str, str]:
    """Maps each unit to the last unit on its path inside its own HUC12.

    Units with the same HUC12 and exit unit form one drainage group: the
    part of the HUC12 a lookup at that exit returns. Units without a HUC12
    are grouped by their terminal unit.
    """
    huc = cat["huc12"].to_dict()
    out: dict[str, str] = {}
    for start in to:
        if start in out:
            continue
        h = huc.get(start)
        path = []
        seen = set()
        node = start
        while True:
            if node in out and huc.get(node) == h:
                end = out[node]
                break
            path.append(node)
            seen.add(node)
            nxt = to.get(node)
            if (nxt is None or nxt not in to or nxt in seen
                    or (isinstance(h, str) and huc.get(nxt) != h)):
                end = node
                break
            node = nxt
        for item in path:
            out[item] = end
    return out


def enclosure_check(
    cat: gpd.GeoDataFrame,
    to: dict[str, str | None],
    min_share: float = 0.9,
) -> pd.DataFrame:
    """Finds units sitting inside another drainage group's holes.

    Each HUC12 drainage group (see :func:`huc12_exit_of`) is dissolved and
    its interior holes taken. A unit of a different group with at least
    ``min_share`` of its area inside those holes is enclosed: a lookup at
    the enclosing group's exit returns a watershed with that unit missing
    from its middle. Enclosed retained sinks (and units draining to them)
    are expected closed depressions and are labeled ``sink``; anything else
    is ``routed_elsewhere``, the case the old query-time canal fill patched.

    Returns:
        One row per enclosed unit: ``catchment_id``, ``enclosed_by_exit``,
        ``share_inside``, ``kind``, ``area_km2``.
    """
    exit_of = huc12_exit_of(cat, to)
    end = terminals(to)
    sink = set(cat.index[cat.get("routing_status", pd.Series(
        "", index=cat.index)).isin(("sink_retained", "routed_to_sink"))])
    groups: dict[str, list[str]] = defaultdict(list)
    for u, e in exit_of.items():
        groups[e].append(u)

    geoms = cat.geometry
    ids = cat.index.to_numpy()
    tree = shapely.STRtree(geoms.values)
    columns = ["catchment_id", "enclosed_by_exit", "share_inside", "kind",
               "area_km2"]
    rows = []
    for e, members in groups.items():
        if len(members) < 3:
            continue
        outline = shapely.union_all(geoms.loc[members].values)
        holes = [Polygon(ring) for poly in getattr(outline, "geoms",
                                                   [outline])
                 if poly.geom_type == "Polygon"
                 for ring in poly.interiors]
        if not holes:
            continue
        hole = shapely.union_all(holes)
        if hole.is_empty or hole.area <= 0:
            continue
        shapely.prepare(hole)
        for i in tree.query(hole, predicate="intersects"):
            u = ids[i]
            if exit_of.get(u) == e:
                continue
            g = geoms.values[i]
            share = shapely.area(shapely.intersection(g, hole)) / max(
                g.area, 1e-9)
            if share < min_share:
                continue
            kind = ("sink" if u in sink or end.get(u) in sink
                    else "routed_elsewhere")
            rows.append({"catchment_id": u, "enclosed_by_exit": e,
                         "share_inside": round(float(share), 3),
                         "kind": kind,
                         "area_km2": round(float(g.area / 1e6), 5)})
    return pd.DataFrame(rows, columns=columns)


# =============================================================================
# Routing gaps
# =============================================================================


def routing_gaps(
    cat: gpd.GeoDataFrame,
    to: dict[str, str | None],
) -> pd.Series:
    """Distance (m) from each unit to its receiver; NaN without one.

    Neighbors share an edge (0 m). Larger values are links that jump over
    other units: a traced ditch piece reaching past a canal strip, or a
    repair path crossing catchments.
    """
    have = [u for u, t in to.items() if t is not None and t in cat.index]
    out = pd.Series(np.nan, index=cat.index, dtype="float64")
    if not have:
        return out
    a = cat.geometry.loc[have].values
    b = cat.geometry.loc[[to[u] for u in have]].values
    out.loc[have] = shapely.distance(a, b)
    return out
