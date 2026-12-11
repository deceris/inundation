"""Roof rain routed to the ground (docs/implementation/47-roof-rain-beside-cache/plan.md).

A building cell is a roof: rain on it runs off down pipes, not through the roof. With
``WorkflowConfig.route_roof_rain`` each cell rains over its *catchment area* instead of
its own area: zero on a roof; on a ground cell its own area plus a share of every roof
whose outline lies within ``ROOF_DRAIN_REACH_M`` of its centroid, shared over those
ground cells by their area. A roof with no ground centroid in reach (a coarse mesh)
drains to its nearest ground centroid. The total is the mesh's area, so the rain that
falls is unchanged; only where it lands moves.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..tuning import ROOF_DRAIN_REACH_M

if TYPE_CHECKING:
    from numpy.typing import NDArray


@dataclass(frozen=True)
class RoofCatchment:
    """Per cell in the mesh file's order, the area [m^2] whose rain it receives."""

    area_m2: NDArray[np.float64]
    roof_cells: int
    roof_area_m2: float
    # Roofs with no ground centroid within reach, sent to the nearest one.
    unreached_roofs: int
    unreached_area_m2: float

    def summary(self) -> str:
        """One log line."""
        return (
            f"roof rain: {self.roof_cells} building cells, {self.roof_area_m2 / 1e4:.2f} ha, "
            f"routed to ground within {ROOF_DRAIN_REACH_M:g} m; {self.unreached_roofs} with "
            f"none in reach send {self.unreached_area_m2:.0f} m2 to the nearest ground cell"
        )


def roof_catchment(
    polygons: NDArray[np.object_],
    building: NDArray[np.bool_],
    reach_m: float = ROOF_DRAIN_REACH_M,
) -> RoofCatchment:
    """Catchment area of every cell, from its polygon and whether it is a building."""
    import shapely

    area = shapely.area(polygons).astype(np.float64)
    catchment = np.where(building, 0.0, area)
    roofs = np.flatnonzero(building)
    ground = np.flatnonzero(~building)
    if roofs.size == 0 or ground.size == 0:
        if ground.size == 0 and roofs.size:
            raise ValueError("route_roof_rain: every cell is a building, no ground takes the rain")
        return RoofCatchment(catchment, 0, 0.0, 0, 0.0)
    centroids = shapely.centroid(polygons[ground])
    reach = shapely.buffer(polygons[roofs], reach_m)
    # pairs[0] indexes ground (centroid within the buffered roof), pairs[1] indexes roofs.
    pairs = shapely.STRtree(reach).query(centroids, predicate="within")
    g, r = pairs[0], pairs[1]
    ground_area = area[ground[g]]
    reach_area = np.bincount(r, weights=ground_area, minlength=roofs.size)
    share = area[roofs[r]] * ground_area / reach_area[r]
    np.add.at(catchment, ground[g], share)
    unreached = np.setdiff1d(np.arange(roofs.size), r)
    if unreached.size:
        # Nearest ground centroid to the roof's outline; on a tie the first in file order.
        near = shapely.STRtree(centroids).query_nearest(
            polygons[roofs[unreached]], all_matches=True
        )
        first = np.full(unreached.size, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(first, near[0], near[1])
        np.add.at(catchment, ground[first], area[roofs[unreached]])
    return RoofCatchment(
        catchment,
        int(roofs.size),
        float(area[roofs].sum()),
        int(unreached.size),
        float(area[roofs[unreached]].sum()),
    )
