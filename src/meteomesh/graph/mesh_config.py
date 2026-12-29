from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class Bounds:
    """Axis-aligned lon/lat bounding box in degrees.

    The internal order is always:
        lon_min, lon_max, lat_min, lat_max

    CDS/ERA5 `area` uses another order:
        [north, west, south, east]
    Use `Bounds.from_cds_area(...)` when converting CDS-style boxes.
    """

    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    @classmethod
    def from_cds_area(cls, area: Sequence[float]) -> "Bounds":
        """Create Bounds from CDS-style area: [N, W, S, E]."""
        if len(area) != 4:
            raise ValueError("CDS area must have four values: [north, west, south, east].")
        north, west, south, east = map(float, area)
        return cls(lon_min=west, lon_max=east, lat_min=south, lat_max=north)

    @classmethod
    def from_mapping(cls, data: Mapping[str, float]) -> "Bounds":
        return cls(
            lon_min=float(data["lon_min"]),
            lon_max=float(data["lon_max"]),
            lat_min=float(data["lat_min"]),
            lat_max=float(data["lat_max"]),
        )

    def expand(self, pad_lon: float, pad_lat: float) -> "Bounds":
        return Bounds(
            lon_min=self.lon_min - float(pad_lon),
            lon_max=self.lon_max + float(pad_lon),
            lat_min=self.lat_min - float(pad_lat),
            lat_max=self.lat_max + float(pad_lat),
        )

    def contains(self, lon, lat):
        return (
            (self.lon_min <= lon)
            & (lon <= self.lon_max)
            & (self.lat_min <= lat)
            & (lat <= self.lat_max)
        )

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.lon_min, self.lon_max, self.lat_min, self.lat_max)

    def as_cds_area(self) -> list[float]:
        """Return CDS-style [N, W, S, E]."""
        return [self.lat_max, self.lon_min, self.lat_min, self.lon_max]


@dataclass(frozen=True)
class MeshZone:
    """One rectangular refinement zone in the multiscale spacing field."""

    name: str
    bounds: Bounds
    dx: float
    level: int
    description: str = ""

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "level": int(self.level),
            "dx": float(self.dx),
            "bounds": {
                "lon_min": self.bounds.lon_min,
                "lon_max": self.bounds.lon_max,
                "lat_min": self.bounds.lat_min,
                "lat_max": self.bounds.lat_max,
            },
            "description": self.description,
        }


@dataclass(frozen=True)
class MultiScaleMeshSpec:
    """Configuration for a global or regional multiscale JIGSAW mesh."""

    name: str
    area: Bounds
    outer_dx: float
    zones: list[MeshZone] = field(default_factory=list)
    base_step: float = 0.1
    bg_dx: float | None = None
    earth_radius_km: float = 6371.0

    def sorted_zones(self) -> list[MeshZone]:
        """Return zones ordered from coarser to finer.

        Applying zones in this order lets finer boxes overwrite coarser boxes.
        """
        return sorted(self.zones, key=lambda z: (float(z.dx), -int(z.level)), reverse=True)

    def describe(self) -> str:
        lines = [
            f"Mesh spec: {self.name}",
            f"  area      = {self.area}",
            f"  outer_dx  = {self.outer_dx}",
            f"  base_step = {self.base_step}",
            "  zones:",
        ]
        for z in self.sorted_zones():
            lines.append(
                f"    level={z.level} name={z.name:16s} dx={z.dx:<5g} bounds={z.bounds}"
            )
        return "\n".join(lines)


def default_global_4level_britain_spec() -> MultiScaleMeshSpec:
    """Default 4-level global mesh used in the current experiments.

    Levels:
      - OUTER:    1.0° global
      - RING:     0.5° expanded belt around ROI
      - ROI:      0.25° Britain / NE Atlantic ROI
      - SUB-ROI:  0.1° England area, CDS-style [55.0, -3.5, 50.5, 1.5]
    """
    global_area = Bounds(lon_min=-180.0, lon_max=180.0, lat_min=-89.999, lat_max=89.999)

    roi_025 = Bounds(lon_min=-11.0, lon_max=2.0, lat_min=49.0, lat_max=59.0)
    ring_05 = roi_025.expand(pad_lon=6.0, pad_lat=4.0)

    subroi_01 = Bounds.from_cds_area([55.0, -3.5, 50.5, 1.5])

    zones = [
        MeshZone(
            name="ring_05deg",
            level=1,
            bounds=ring_05,
            dx=0.50,
            description="0.5 degree belt around the ROI.",
        ),
        MeshZone(
            name="roi_025deg",
            level=2,
            bounds=roi_025,
            dx=0.25,
            description="0.25 degree ROI.",
        ),
        MeshZone(
            name="subroi_01deg",
            level=3,
            bounds=subroi_01,
            dx=0.10,
            description="0.1 degree Sub-ROI. CDS area: [55.0, -3.5, 50.5, 1.5].",
        ),
    ]

    return MultiScaleMeshSpec(
        name="global_1deg_ring05_roi025_subroi01",
        area=global_area,
        outer_dx=1.0,
        zones=zones,
        base_step=0.10,
        bg_dx=5.0,
    )
