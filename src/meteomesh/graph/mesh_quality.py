from __future__ import annotations

import numpy as np
import pandas as pd

R_KM = 6371.0


def haversine_km(lon1, lat1, lon2, lat2, R: float = R_KM):
    """Great-circle distance in kilometres for lon/lat degrees."""
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    dlon = lon2 - lon1
    dlat = lat2 - lat1

    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    c = 2.0 * np.arctan2(np.sqrt(a), np.sqrt(np.maximum(1e-16, 1.0 - a)))
    return R * c


def compute_mesh_quality(
    verts_ll: np.ndarray,
    tris: np.ndarray,
    *,
    R: float = R_KM,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute triangle quality metrics on the sphere."""
    verts_ll = np.asarray(verts_ll, dtype=np.float64)
    tris = np.asarray(tris, dtype=np.int64)

    i, j, k = tris[:, 0], tris[:, 1], tris[:, 2]
    lon, lat = verts_ll[:, 0], verts_ll[:, 1]

    a = haversine_km(lon[j], lat[j], lon[k], lat[k], R=R)  # opposite i
    b = haversine_km(lon[i], lat[i], lon[k], lat[k], R=R)  # opposite j
    c = haversine_km(lon[i], lat[i], lon[j], lat[j], R=R)  # opposite k

    s = 0.5 * (a + b + c)
    area = np.sqrt(np.maximum(0.0, s * (s - a) * (s - b) * (s - c)))

    clamp = lambda x: np.clip(x, -1.0, 1.0)
    A = np.degrees(np.arccos(clamp((b * b + c * c - a * a) / np.maximum(1e-12, 2 * b * c))))
    B = np.degrees(np.arccos(clamp((a * a + c * c - b * b) / np.maximum(1e-12, 2 * a * c))))
    C = np.degrees(np.arccos(clamp((a * a + b * b - c * c) / np.maximum(1e-12, 2 * a * b))))

    min_ang = np.minimum(np.minimum(A, B), C)
    max_ang = np.maximum(np.maximum(A, B), C)

    q_area_len = (4.0 * np.sqrt(3.0) * area) / np.maximum(1e-12, (a * a + b * b + c * c))
    rcirc = (a * b * c) / np.maximum(1e-12, 4.0 * area)
    rmin = np.minimum(np.minimum(a, b), c)
    rho = rcirc / np.maximum(1e-12, rmin)

    df = pd.DataFrame(
        {
            "area_km2": area,
            "min_angle_deg": min_ang,
            "max_angle_deg": max_ang,
            "Q_area_len": q_area_len,
            "rho_radius_edge": rho,
            "edge_min_km": rmin,
            "edge_mean_km": (a + b + c) / 3.0,
        }
    )

    degree = np.zeros(len(verts_ll), dtype=np.int32)
    np.add.at(degree, tris.reshape(-1), 1)

    return df, degree


def bilinear_interp(
    xg: np.ndarray,
    yg: np.ndarray,
    Z: np.ndarray,
    xq: np.ndarray,
    yq: np.ndarray,
) -> np.ndarray:
    """Bilinear interpolation on a regular lon/lat grid."""
    xg = np.asarray(xg, dtype=np.float64)
    yg = np.asarray(yg, dtype=np.float64)
    Z = np.asarray(Z, dtype=np.float64)
    xq = np.asarray(xq, dtype=np.float64)
    yq = np.asarray(yq, dtype=np.float64)

    ix = np.clip(np.searchsorted(xg, xq) - 1, 0, len(xg) - 2)
    iy = np.clip(np.searchsorted(yg, yq) - 1, 0, len(yg) - 2)

    x0, x1 = xg[ix], xg[ix + 1]
    y0, y1 = yg[iy], yg[iy + 1]

    tx = np.clip((xq - x0) / np.maximum(1e-12, x1 - x0), 0.0, 1.0)
    ty = np.clip((yq - y0) / np.maximum(1e-12, y1 - y0), 0.0, 1.0)

    Z00 = Z[iy, ix]
    Z10 = Z[iy, ix + 1]
    Z01 = Z[iy + 1, ix]
    Z11 = Z[iy + 1, ix + 1]

    return (1 - tx) * (1 - ty) * Z00 + tx * (1 - ty) * Z10 + (1 - tx) * ty * Z01 + tx * ty * Z11


def add_relative_edge_length(
    df: pd.DataFrame,
    verts_ll: np.ndarray,
    tris: np.ndarray,
    xgrid: np.ndarray,
    ygrid: np.ndarray,
    Hdeg: np.ndarray,
    *,
    R: float = R_KM,
) -> pd.DataFrame:
    """Add h_r = realised mean edge length / target H at triangle centroid."""
    out = df.copy()

    cent = (
        verts_ll[tris[:, 0]]
        + verts_ll[tris[:, 1]]
        + verts_ll[tris[:, 2]]
    ) / 3.0

    Hdeg_cent = bilinear_interp(xgrid, ygrid, Hdeg, cent[:, 0], cent[:, 1])
    Hkm_cent = Hdeg_cent * (np.pi / 180.0) * R

    out["H_target_deg"] = Hdeg_cent
    out["H_target_km"] = Hkm_cent
    out["h_r"] = out["edge_mean_km"].values / np.maximum(1e-6, Hkm_cent)
    return out


def summarize_quality(
    df: pd.DataFrame,
    degree: np.ndarray,
    *,
    percentiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
) -> pd.DataFrame:
    """Print and return a compact quality summary."""
    cols = [
        "min_angle_deg",
        "max_angle_deg",
        "Q_area_len",
        "rho_radius_edge",
        "edge_mean_km",
    ]
    if "h_r" in df.columns:
        cols.append("h_r")

    summary = df[cols].describe(percentiles=list(percentiles))
    print(summary)
    print(
        "Vertex degree: mean=%.2f  min=%d  max=%d"
        % (degree.mean(), int(degree.min()), int(degree.max()))
    )
    return summary
