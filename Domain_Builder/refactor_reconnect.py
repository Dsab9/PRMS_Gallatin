r"""Reconnection of captured reaches for Refactor_Flowlines.py (mixin).

Natural reaches that drained into a removed feature (``captured``), end at a
mapped NHDPlus sink (``mapped_sink``), or have no NHD downstream record
(``no_vaa``) are reconnected to a natural receiver by the configured
methods, in order: ``passthrough``, ``dem_trace``, ``extension`` (see the
Refactor_Flowlines.py docstring). Each accepted link is checked against the
working graph so no combination of repairs creates a cycle. The catchments
and ditch pieces each repair path crosses are recorded as trace
contributors on the receiver.

Split out of Refactor_Flowlines.py; ``NaturalNetworkBuilder`` inherits
:class:`ReconnectionMixin`, which uses the builder's ``config``,
``flowlines``, ``catchments``, ``ditch_parts``, and ``repairs``.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points
from tqdm import tqdm

from refactor_geometry import D8Tracer, downstream_end, tail_heading


class ReconnectionMixin:
    """Reconnection and trace-contributor methods for
    ``NaturalNetworkBuilder``."""

    def _record_trace_contributors(self) -> None:
        """Finds the catchments (and ditch parts) each repair path crosses.

        Adds ``passed_catchment_ids`` and ``passed_part_ids`` to each
        accepted repair record, and builds ``self.trace_contributors`` and
        ``self.trace_contributor_parts``: receiver source_id -> set of IDs.
        With ``crack_ditches``, ditch catchments are tested part by part and
        recorded by part ID; other catchments are recorded whole. The
        repaired reach's own catchment and the receiver's catchment are
        excluded, and a feature counts only if the path runs at least
        ``trace_contributor_min_m`` inside it.
        """
        self.trace_contributors: dict[str, set[str]] = defaultdict(set)
        self.trace_contributor_parts: dict[str, set[str]] = defaultdict(set)
        for record in self.repairs:
            record["passed_catchment_ids"] = ""
            record["passed_part_ids"] = ""

        if not self.config.record_trace_contributors or not self.repairs:
            return

        catchments = self.catchments
        catchment_ids = catchments["catchment_id"].astype(str).to_numpy()
        owner = dict(zip(catchments["source_id"].astype(str), catchment_ids))

        # Features to test: whole catchments, with ditches replaced by
        # their parts when cracked.
        cracked = self.ditch_parts
        cracked_parents = set(cracked["parent_catchment_id"])
        whole = ~pd.Series(catchment_ids).isin(cracked_parents).to_numpy()
        geometries = list(catchments.geometry.values[whole])
        feature_ids = list(catchment_ids[whole])
        parents = list(catchment_ids[whole])
        is_part = [False] * len(feature_ids)
        geometries += list(cracked.geometry.values)
        feature_ids += list(cracked["part_id"])
        parents += list(cracked["parent_catchment_id"])
        is_part += [True] * len(cracked)

        tree = shapely.STRtree(geometries)
        minimum = self.config.trace_contributor_min_m

        for record in self.repairs:
            receiver = record.get("receiver_source_id")
            path = record.get("geometry")
            if receiver is None or path is None or path.is_empty:
                continue

            skip = {owner.get(record["source_id"]), owner.get(receiver)}
            passed, passed_parts = [], []
            for index in tree.query(path, predicate="intersects"):
                if parents[index] in skip:
                    continue
                inside = shapely.intersection(path, geometries[index]).length
                if inside < minimum:
                    continue
                if is_part[index]:
                    passed_parts.append(feature_ids[index])
                else:
                    passed.append(feature_ids[index])

            record["passed_catchment_ids"] = ",".join(sorted(passed))
            record["passed_part_ids"] = ",".join(sorted(passed_parts))
            self.trace_contributors[receiver].update(passed)
            self.trace_contributor_parts[receiver].update(passed_parts)

    def _reconnect_candidates(self) -> dict[str, str]:
        """Returns natural reaches to reconnect, keyed to their reason.

        captured      original downstream was removed
        no_vaa        no NHD downstream record (InNetwork = 0)
        mapped_sink   ends at a mapped sink (only with connect_mapped_sinks)
        """
        f = self.flowlines
        natural = f.loc[self._natural_ids()]
        dn_status = natural.get(
            "dn_status", pd.Series("", index=natural.index)
        )

        candidates: dict[str, str] = {}

        captured = natural["original_to_source_id"].notna() & natural[
            "to_source_id"
        ].isna()
        for source_id in natural.index[captured]:
            candidates[source_id] = "captured"

        for source_id in natural.index[dn_status.eq("not_in_network")]:
            candidates.setdefault(source_id, "no_vaa")

        if self.config.connect_mapped_sinks:
            terminal = dn_status.eq("terminal") & natural[
                "original_to_source_id"
            ].isna()
            for source_id in natural.index[terminal]:
                candidates.setdefault(source_id, "mapped_sink")

        return dict(sorted(candidates.items()))

    def _reconnect(self, graph: nx.DiGraph) -> None:
        """Reconnects captured natural reaches to natural receivers."""
        f = self.flowlines
        candidates = self._reconnect_candidates()
        captured = list(candidates)
        f["network_status"] = None
        f["repair_method"] = None
        f["repair_distance_m"] = np.nan
        f["reconnect_reason"] = f.index.map(candidates)

        if not captured:
            return

        natural = f.loc[self._natural_ids()]
        tree_geometries = natural.geometry.values
        tree_ids = natural.index.to_numpy()
        tree = shapely.STRtree(tree_geometries)

        tracer = None
        if "dem_trace" in self.config.methods:
            ends = [downstream_end(f.at[s, "geometry"]) for s in captured]
            xs = [p.x for p in ends]
            ys = [p.y for p in ends]
            pad = self.config.dem_max_trace_m + 500.0
            tracer = D8Tracer(
                self.config.flow_direction_path,
                self.config.flow_direction_encoding,
                (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad),
                self.config.work_crs,
            )

        for source_id in tqdm(captured, desc="Reconnecting", unit="reach"):
            excluded = nx.ancestors(graph, source_id) | {source_id}
            reason = candidates[source_id]
            record = {
                "source_id": source_id,
                "reconnect_reason": reason,
                "original_to_source_id": f.at[source_id,
                                              "original_to_source_id"],
                "removed_receiver_class": self._removed_class(source_id),
                "receiver_source_id": None,
                "method": None,
                "distance_m": np.nan,
                "attempts": [],
                "geometry": None,
            }

            for method in self.config.methods:
                # Mapped sinks have no NHD downstream link to pass through.
                if method == "passthrough" and reason == "mapped_sink":
                    continue

                if method == "passthrough":
                    result = self._try_passthrough(source_id, excluded)
                elif method == "dem_trace":
                    result = self._try_dem_trace(
                        source_id, excluded, tracer, tree, tree_ids,
                    )
                else:
                    result = self._try_extension(
                        source_id, excluded, tree, tree_ids,
                    )

                record["attempts"].append(f"{method}:{result['outcome']}")

                if result["receiver"] is None:
                    if record["geometry"] is None:
                        record["geometry"] = result.get("geometry")
                    continue

                receiver = result["receiver"]

                # Combined-cycle check against links already applied.
                if receiver == source_id or nx.has_path(
                    graph, receiver, source_id
                ):
                    record["attempts"][-1] = f"{method}:cycle_rejected"
                    continue

                graph.add_edge(source_id, receiver)
                f.at[source_id, "to_source_id"] = receiver
                f.at[source_id, "network_status"] = "repaired"
                f.at[source_id, "repair_method"] = method
                f.at[source_id, "repair_distance_m"] = result["distance_m"]

                record.update(
                    receiver_source_id=receiver,
                    method=method,
                    distance_m=result["distance_m"],
                    geometry=result.get("geometry"),
                )
                break

            # A mapped sink that cannot be connected stays a sink; _finalize
            # labels it mapped_sink. Other failures are unresolved.
            if record["receiver_source_id"] is None and reason != "mapped_sink":
                f.at[source_id, "network_status"] = "unresolved"

            record["attempts"] = "; ".join(record["attempts"])
            self.repairs.append(record)

    def _removed_class(self, source_id: str) -> str | None:
        """Returns the class of the removed original downstream feature."""
        to_id = self.flowlines.at[source_id, "original_to_source_id"]
        if to_id is None or to_id not in self.flowlines.index:
            return None
        return self.flowlines.at[to_id, "flow_class"]

    def _try_passthrough(
        self,
        source_id: str,
        excluded: set[str],
    ) -> dict[str, Any]:
        """Follows original links through removed features (short only)."""
        f = self.flowlines
        node = f.at[source_id, "original_to_source_id"]
        seen: set[str] = set()

        while (
            node is not None
            and node in f.index
            and f.at[node, "flow_class"] != "natural"
            and node not in seen
        ):
            seen.add(node)
            node = f.at[node, "original_to_source_id"]

        if node is None or node not in f.index or node in excluded:
            return {"receiver": None, "outcome": "no_natural_downstream"}

        if f.at[node, "flow_class"] != "natural":
            return {"receiver": None, "outcome": "no_natural_downstream"}

        end = downstream_end(f.at[source_id, "geometry"])
        receiver_geometry = f.at[node, "geometry"]
        distance = float(end.distance(receiver_geometry))

        if distance > self.config.passthrough_max_m:
            return {
                "receiver": None,
                "outcome": f"too_far_{distance:.0f}m",
            }

        _, nearest = nearest_points(end, receiver_geometry)
        return {
            "receiver": node,
            "outcome": "accepted",
            "distance_m": distance,
            "geometry": LineString([end, nearest]) if distance > 0 else None,
        }

    def _try_dem_trace(
        self,
        source_id: str,
        excluded: set[str],
        tracer: D8Tracer,
        tree: shapely.STRtree,
        tree_ids: np.ndarray,
    ) -> dict[str, Any]:
        """Follows D8 downhill until a natural flowline is reached."""
        end = downstream_end(self.flowlines.at[source_id, "geometry"])
        cells, stop = tracer.trace(end.x, end.y, self.config.dem_max_trace_m)

        if not cells:
            return {"receiver": None, "outcome": f"no_cells_{stop}"}

        snap = self.config.dem_snap_m or max(15.0, 1.5 * tracer.cell_size)
        points = shapely.points(np.asarray(cells))
        hits = tree.query(points, predicate="dwithin", distance=snap)

        # hits[0] indexes trace cells, hits[1] indexes natural flowlines.
        order = np.argsort(hits[0], kind="stable")
        for cell_index, tree_index in zip(hits[0][order], hits[1][order]):
            receiver = str(tree_ids[tree_index])
            if receiver in excluded:
                continue

            path = [end] + [Point(c) for c in cells[: cell_index + 1]]
            line = LineString(path) if len(path) > 1 else None
            return {
                "receiver": receiver,
                "outcome": "accepted",
                "distance_m": float(line.length) if line else 0.0,
                "geometry": line,
            }

        line = LineString([end] + [Point(c) for c in cells]) if cells else None
        return {"receiver": None, "outcome": f"no_receiver_{stop}",
                "geometry": line}

    def _try_extension(
        self,
        source_id: str,
        excluded: set[str],
        tree: shapely.STRtree,
        tree_ids: np.ndarray,
    ) -> dict[str, Any]:
        """Extends the downstream tail and takes the first natural crossing."""
        geometry = self.flowlines.at[source_id, "geometry"]
        heading = tail_heading(geometry, self.config.extension_tail_m)

        if heading is None:
            return {"receiver": None, "outcome": "no_heading"}

        end = downstream_end(geometry)
        far = Point(
            end.x + heading[0] * self.config.extension_m,
            end.y + heading[1] * self.config.extension_m,
        )
        line = LineString([end, far])

        best: tuple[float, str] | None = None
        for tree_index in tree.query(line, predicate="intersects"):
            receiver = str(tree_ids[tree_index])
            if receiver in excluded:
                continue

            crossing = line.intersection(tree.geometries[tree_index])
            if crossing.is_empty:
                continue

            distance = float(
                min(
                    line.project(Point(coord))
                    for part in getattr(crossing, "geoms", [crossing])
                    for coord in part.coords
                )
            )

            # Ignore touches at the start point (the reach's own junction).
            if distance < 1e-6:
                continue

            if best is None or distance < best[0]:
                best = (distance, receiver)

        if best is None:
            return {"receiver": None, "outcome": "no_crossing",
                    "geometry": line}

        return {
            "receiver": best[1],
            "outcome": "accepted",
            "distance_m": best[0],
            "geometry": LineString([end, line.interpolate(best[0])]),
        }
