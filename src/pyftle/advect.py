"""Particle advection through a gridded velocity field."""

import datetime

import numpy as np

from ._field import EARTH_RADIUS_M, VelocityField

_DEG_PER_M = 180.0 / (np.pi * EARTH_RADIUS_M)


def duration_seconds(duration):
    """Normalise a duration (seconds, timedelta, or timedelta64) to float seconds."""
    if isinstance(duration, np.timedelta64):
        seconds = float(duration / np.timedelta64(1, "s"))
    elif isinstance(duration, datetime.timedelta):
        seconds = duration.total_seconds()
    elif isinstance(duration, (int, float)) and not isinstance(duration, bool):
        seconds = float(duration)
    else:
        raise TypeError(
            f"duration must be seconds or a timedelta, got {type(duration).__name__}"
        )
    if not seconds > 0:
        raise ValueError(f"duration must be positive, got {seconds}")
    return seconds


def _tendencies(field, t, x, y):
    """Position tendencies in grid units per second; frozen over missing data."""
    u, v = field(t, x, y)
    u = np.nan_to_num(u, nan=0.0)
    v = np.nan_to_num(v, nan=0.0)
    if field.coords == "lonlat":
        coslat = np.clip(np.cos(np.radians(y)), 0.01, None)
        return u * _DEG_PER_M / coslat, v * _DEG_PER_M
    return u, v


def integrate(field, lon0, lat0, t_start, signed_duration, nsteps):
    """Fourth-order Runge–Kutta integration of particle positions.

    Positions are advanced from t_start over signed_duration (negative for
    backward trajectories) in nsteps equal steps. Particles that leave the
    grid, or sit over missing data, hold their position (zero velocity).
    """
    x = np.asarray(lon0, dtype=float).ravel().copy()
    y = np.asarray(lat0, dtype=float).ravel().copy()
    dt = signed_duration / nsteps
    for i in range(nsteps):
        t = t_start + i * dt
        k1x, k1y = _tendencies(field, t, x, y)
        k2x, k2y = _tendencies(field, t + dt / 2, x + dt / 2 * k1x, y + dt / 2 * k1y)
        k3x, k3y = _tendencies(field, t + dt / 2, x + dt / 2 * k2x, y + dt / 2 * k2y)
        k4x, k4y = _tendencies(field, t + dt, x + dt * k3x, y + dt * k3y)
        x += dt / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
        y += dt / 6 * (k1y + 2 * k2y + 2 * k3y + k4y)
    return x.reshape(np.shape(lon0)), y.reshape(np.shape(lat0))


def advect(
    ds,
    lon0,
    lat0,
    duration,
    t0=None,
    direction="forward",
    u="uo",
    v="vo",
    lon="longitude",
    lat="latitude",
    time="time",
    coords="lonlat",
    nsteps=100,
):
    """Advect particles through the velocity field in ds.

    Returns the final (lon, lat) positions, same shape as the inputs.
    ``duration`` is in seconds or a timedelta; ``direction`` is "forward"
    or "backward". ``t0`` is the release time, required when the dataset
    has a time dimension.
    """
    if direction not in ("forward", "backward"):
        raise ValueError(f"direction must be 'forward' or 'backward', got {direction!r}")
    field = VelocityField(ds, u=u, v=v, lon=lon, lat=lat, time=time, coords=coords)
    if not field.steady and t0 is None:
        raise ValueError("t0 is required when the dataset has a time dimension")
    seconds = duration_seconds(duration)
    signed = seconds if direction == "forward" else -seconds
    t_start = field.seconds(t0)
    field.check_window(t_start, t_start + signed)
    return integrate(field, lon0, lat0, t_start, signed, nsteps)
