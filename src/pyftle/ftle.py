"""Finite-time Lyapunov exponent fields from gridded velocities."""

import numpy as np
import xarray as xr

from ._field import VelocityField
from .advect import check_nsteps, duration_seconds, integrate


def ftle(
    ds,
    duration,
    t0=None,
    direction="forward",
    u="uo",
    v="vo",
    lon="longitude",
    lat="latitude",
    time="time",
    coords="lonlat",
    seed_lon=None,
    seed_lat=None,
    nsteps=100,
):
    """Compute a finite-time Lyapunov exponent (FTLE) field.

    A grid of particles seeded at (seed_lon, seed_lat) — the velocity grid
    itself by default — is advected over ``duration`` (seconds or a
    timedelta) from release time ``t0``. The FTLE at each seed is

        1 / (2 |T|) * ln(lambda_max(C)),

    where C is the Cauchy–Green strain tensor of the flow map, estimated by
    central differences on the seed grid. Ridges of the forward FTLE mark
    repelling material lines; ridges of the backward FTLE mark attracting
    ones (where drifting material collects).

    For ``coords="lonlat"``, velocities are m/s and displacement gradients
    are metric-corrected by cos(latitude); the FTLE is per second either way.
    Seeds on land or outside the velocity grid are NaN. Returns an xarray.DataArray with the seed grid as coordinates.
    """
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction must be 'forward' or 'backward', got {direction!r}")
    field = VelocityField(ds, u=u, v=v, lon=lon, lat=lat, time=time, coords=coords)
    if not field.steady and t0 is None:
        raise ValueError("t0 is required when the dataset has a time dimension")

    seconds = duration_seconds(duration)
    nsteps = check_nsteps(nsteps)
    signed = seconds if direction == "forward" else -seconds
    t_start = field.seconds(t0)
    field.check_window(t_start, t_start + signed)

    seed_lon = field.lon if seed_lon is None else np.asarray(seed_lon, dtype=float)
    seed_lat = field.lat if seed_lat is None else np.asarray(seed_lat, dtype=float)
    if seed_lon.ndim != 1 or seed_lat.ndim != 1:
        raise ValueError("seed_lon and seed_lat must be one-dimensional")
    if len(seed_lon) < 2 or len(seed_lat) < 2:
        raise ValueError("the seed grid needs at least 2 points per axis")
    for name, axis in (("seed_lon", seed_lon), ("seed_lat", seed_lat)):
        steps = np.diff(axis)
        if not (np.all(steps > 0) or np.all(steps < 0)):
            raise ValueError(f"{name} must be strictly monotonic")

    X0, Y0 = np.meshgrid(seed_lon, seed_lat)
    Xf, Yf = integrate(field, X0, Y0, t_start, signed, nsteps)

    # Flow-map gradient on the seed grid: axis 0 is lat, axis 1 is lon.
    dXf_dlat, dXf_dlon = np.gradient(Xf, seed_lat, seed_lon)
    dYf_dlat, dYf_dlon = np.gradient(Yf, seed_lat, seed_lon)

    if coords == "lonlat":
        # Local metric: dx = R cos(lat) dlon, dy = R dlat, at the seed
        # latitude for initial separations and the final latitude for final
        # ones. The R factors cancel in the ratios.
        cos0 = np.clip(np.cos(np.radians(Y0)), 0.01, None)
        cosf = np.clip(np.cos(np.radians(Yf)), 0.01, None)
        F11 = dXf_dlon * cosf / cos0
        F12 = dXf_dlat * cosf
        F21 = dYf_dlon / cos0
        F22 = dYf_dlat
    else:
        F11, F12, F21, F22 = dXf_dlon, dXf_dlat, dYf_dlon, dYf_dlat

    # Largest eigenvalue of the 2x2 symmetric Cauchy-Green tensor C = F^T F.
    C11 = F11**2 + F21**2
    C12 = F11 * F12 + F21 * F22
    C22 = F12**2 + F22**2
    half_trace = (C11 + C22) / 2
    lam_max = half_trace + np.sqrt(((C11 - C22) / 2) ** 2 + C12**2)

    with np.errstate(divide="ignore", invalid="ignore"):
        values = np.log(lam_max) / (2 * seconds)
    # Seeds on land or off the velocity grid have no defined FTLE.
    values = np.where(field.is_water(X0, Y0), values, np.nan)

    return xr.DataArray(
        values,
        dims=(lat, lon),
        coords={lat: seed_lat, lon: seed_lon},
        name=f"ftle_{direction}",
        attrs={
            "units": "1/s",
            "direction": direction,
            "integration_time_s": seconds,
            "long_name": f"{direction} finite-time Lyapunov exponent",
        },
    )
