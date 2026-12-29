from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Any

import numpy as np

from .mesh_config import Bounds, MeshZone


def build_latlon_hgrid_multiscale(
    area: Bounds,
    zones: list[MeshZone],
    outer_dx: float,
    *,
    bg_dx: float | None = None,
    base_step: float = 0.1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a lon/lat spacing grid H for JIGSAW.

    Parameters
    ----------
    area:
        Full meshing domain.
    zones:
        Refinement zones. They are applied from coarse to fine; finer zones overwrite
        coarser zones when boxes overlap.
    outer_dx:
        Target spacing outside all zones.
    bg_dx:
        Kept for compatibility with older notebooks. If None, it is ignored and
        `outer_dx` is used everywhere before zones are applied.
    base_step:
        Resolution of the H-grid in degrees. For a 0.1° Sub-ROI, use 0.1 or
        smaller for the sharpest transition representation.

    Returns
    -------
    xgrid, ygrid, H, zone_id
        H[j, i] is the requested spacing in degrees.
        zone_id[j, i] stores -1 for OUTER and the zone level for refinement zones.
    """
    if base_step <= 0:
        raise ValueError("base_step must be positive.")

    xgrid = np.arange(area.lon_min, area.lon_max + 1e-9, base_step, dtype=np.float64)
    ygrid = np.arange(area.lat_min, area.lat_max + 1e-9, base_step, dtype=np.float64)

    X, Y = np.meshgrid(xgrid, ygrid)
    H = np.full_like(X, float(outer_dx), dtype=np.float64)
    zone_id = np.full_like(X, -1, dtype=np.int16)

    # Coarser zones first; finer zones overwrite.
    zones_sorted = sorted(zones, key=lambda z: (float(z.dx), -int(z.level)), reverse=True)
    for zone in zones_sorted:
        mask = zone.bounds.contains(X, Y)
        H[mask] = float(zone.dx)
        zone_id[mask] = int(zone.level)

    return xgrid, ygrid, H, zone_id


def run_jigsaw(
    xgrid_deg: np.ndarray,
    ygrid_deg: np.ndarray,
    H_deg: np.ndarray,
    *,
    opt_iters: int = 8,
    opt_kern: str = "cvt+dqdx",
    qlim: float = 0.94,
    earth_radius_km: float = 6371.0,
    workdir: str | None = None,
    bin_path: str | None = None,
):
    """Run JIGSAW on an ellipsoidal Earth using a lon/lat H-grid."""
    import jigsawpy as jig

    tmp = None
    if workdir is None:
        tmp = tempfile.TemporaryDirectory(prefix="jigsaw_work_")
        wd = tmp.name
    else:
        os.makedirs(workdir, exist_ok=True)
        wd = workdir

    geom_path = os.path.join(wd, "geom.msh")
    hfun_path = os.path.join(wd, "hfun.msh")
    mesh_path = os.path.join(wd, "mesh.msh")
    jcfg_path = os.path.join(wd, "jig.jig")
    log_path = os.path.join(wd, "jigsaw.log")

    R = float(earth_radius_km)

    geom = jig.jigsaw_msh_t()
    geom.mshID = "ELLIPSOID-MESH"
    geom.radii = np.array([R, R, R], dtype=np.float64)

    xgrid_deg = np.asarray(xgrid_deg, dtype=np.float64)
    ygrid_deg = np.asarray(ygrid_deg, dtype=np.float64)
    H_deg = np.asarray(H_deg, dtype=np.float64)
    H_km = (math.pi / 180.0) * R * H_deg

    hfun = jig.jigsaw_msh_t()
    hfun.mshID = "ELLIPSOID-GRID"
    hfun.radii = geom.radii.copy()
    hfun.xgrid = np.radians(xgrid_deg)
    hfun.ygrid = np.radians(ygrid_deg)
    hfun.value = H_km

    jig.savemsh(geom_path, geom)
    jig.savemsh(hfun_path, hfun)

    jcfg_txt = textwrap.dedent(
        f"""
        GEOM_FILE = {geom_path}
        HFUN_FILE = {hfun_path}
        MESH_FILE = {mesh_path}
        MESH_DIMS = 2

        HFUN_SCAL = ABSOLUTE
        HFUN_HMIN = {float(np.nanmin(H_km))}
        HFUN_HMAX = {float(np.nanmax(H_km))}

        OPTM_KERN = "{opt_kern}"
        OPTM_ITER = {int(opt_iters)}
        OPTM_QLIM = {float(qlim)}
        OPTM_ZIP_ = true
        OPTM_DIV_ = true
        OPTM_TRIA = true

        VERBOSITY = 2
        LOG_FILE  = {log_path}
        """
    ).strip() + "\n"

    with open(jcfg_path, "w", encoding="utf-8") as f:
        f.write(jcfg_txt)

    candidates = []
    if bin_path:
        candidates.append(bin_path)

    candidates.extend(
        [
            "/content/jigsaw-python/jigsawpy/external/jigsaw/build/bin/jigsaw",
            "/content/jigsaw-python/external/jigsaw/build/bin/jigsaw",
            "/content/jigsaw-python/jigsawpy/external/jigsaw/bin/jigsaw",
        ]
    )

    found = shutil.which("jigsaw")
    if found:
        candidates.append(found)

    exe = next((p for p in candidates if p and os.path.isfile(p) and os.access(p, os.X_OK)), None)
    if exe is None:
        raise RuntimeError(
            "JIGSAW executable was not found. Build jigsaw-python in Colab or pass bin_path explicitly."
        )

    proc = subprocess.run([exe, jcfg_path], capture_output=True, text=True)
    if proc.returncode != 0:
        log_tail = ""
        if os.path.isfile(log_path):
            try:
                with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                    log_tail = "".join(f.readlines()[-120:])
            except Exception:
                pass
        raise RuntimeError(
            f"JIGSAW failed with code={proc.returncode}.\n"
            f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}\n\n"
            f"LOG TAIL ({log_path}):\n{log_tail}"
        )

    try:
        mesh = jig.jigsaw_msh_t()
        jig.loadmsh(mesh_path, mesh)
    except TypeError:
        mesh = jig.loadmsh(mesh_path)

    if tmp is not None:
        try:
            tmp.cleanup()
        except Exception:
            pass

    return mesh


def xyz_to_lonlat(xyz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convert 3-D Cartesian coordinates on a sphere to lon/lat degrees."""
    xyz = np.asarray(xyz, dtype=np.float64)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    lon = np.degrees(np.arctan2(y, x))
    r = np.sqrt(x * x + y * y + z * z)
    lat = np.degrees(np.arcsin(np.clip(z / r, -1.0, 1.0)))
    lon = (lon + 180.0) % 360.0 - 180.0
    return lon, lat


def jigsaw_mesh_to_lonlat_triangles(mesh) -> tuple[np.ndarray, np.ndarray]:
    """Extract lon/lat vertices and triangle connectivity from a JIGSAW mesh."""
    xyz = np.asarray(mesh.point["coord"], dtype=np.float64)

    if not hasattr(mesh, "tria3") or mesh.tria3 is None:
        raise RuntimeError("No tria3 attribute in JIGSAW mesh.")

    tris = np.asarray(mesh.tria3["index"], dtype=np.int64)
    if tris.size == 0:
        raise RuntimeError("No triangles returned by JIGSAW; check installation and inputs.")

    lon, lat = xyz_to_lonlat(xyz)
    verts_ll = np.column_stack([lon, lat])
    return verts_ll, tris


def crop_to_bbox(
    verts_ll: np.ndarray,
    tris: np.ndarray,
    area: Bounds,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop triangles by centroid and remap vertex indices."""
    v0 = verts_ll[tris[:, 0], :]
    v1 = verts_ll[tris[:, 1], :]
    v2 = verts_ll[tris[:, 2], :]
    cent = (v0 + v1 + v2) / 3.0

    mask = area.contains(cent[:, 0], cent[:, 1])
    tris_sel = tris[mask]

    used = np.unique(tris_sel.reshape(-1))
    remap = -np.ones(len(verts_ll), dtype=np.int64)
    remap[used] = np.arange(len(used), dtype=np.int64)

    return verts_ll[used], remap[tris_sel]


def project_equirect(
    verts_ll: np.ndarray,
    center_hint: tuple[float, float],
) -> np.ndarray:
    """Project lon/lat to an approximate local equirectangular plane."""
    lon0, lat0 = center_hint
    c = math.cos(math.radians(lat0))
    x = (verts_ll[:, 0] - lon0) * c
    y = verts_ll[:, 1] - lat0
    return np.column_stack([x, y, np.zeros_like(x)])


def save_mesh_npz(
    path: str | Path,
    verts_ll: np.ndarray,
    tris: np.ndarray,
    *,
    spec: Any | None = None,
    xgrid: np.ndarray | None = None,
    ygrid: np.ndarray | None = None,
    H: np.ndarray | None = None,
    zone_id: np.ndarray | None = None,
) -> None:
    """Save mesh and optional spacing-field metadata to a compressed NPZ file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "verts_ll": np.asarray(verts_ll, dtype=np.float64),
        "tris": np.asarray(tris, dtype=np.int64),
    }

    if xgrid is not None:
        payload["xgrid"] = np.asarray(xgrid, dtype=np.float64)
    if ygrid is not None:
        payload["ygrid"] = np.asarray(ygrid, dtype=np.float64)
    if H is not None:
        payload["H"] = np.asarray(H, dtype=np.float64)
    if zone_id is not None:
        payload["zone_id"] = np.asarray(zone_id, dtype=np.int16)
    if spec is not None:
        payload["spec_json"] = json.dumps(
            {
                "name": getattr(spec, "name", None),
                "area": getattr(spec, "area", None).as_tuple() if hasattr(getattr(spec, "area", None), "as_tuple") else None,
                "outer_dx": getattr(spec, "outer_dx", None),
                "base_step": getattr(spec, "base_step", None),
                "zones": [z.to_dict() for z in getattr(spec, "zones", [])],
            },
            ensure_ascii=False,
        )

    np.savez_compressed(path, **payload)


def save_vtk(
    path: str | Path,
    verts_ll: np.ndarray,
    tris: np.ndarray,
    *,
    center_hint: tuple[float, float] = (0.0, 0.0),
) -> None:
    """Export mesh to VTK using meshio."""
    try:
        import meshio
    except ImportError as exc:
        raise RuntimeError("meshio is required for VTK export. Install it with `pip install meshio`.") from exc

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    pts_xyz = project_equirect(verts_ll, center_hint)
    cells = [("triangle", np.asarray(tris, dtype=np.int64))]
    mesh = meshio.Mesh(
        points=pts_xyz,
        cells=cells,
        point_data={"lon": verts_ll[:, 0], "lat": verts_ll[:, 1]},
    )
    meshio.write(path, mesh)
