"""Velocity field sampling for particle advection."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

EARTH_RADIUS_M = 6_371_000.0


class VelocityField:
    """Samples (u, v) from a gridded velocity dataset at arbitrary points.

    Wraps an xarray Dataset holding u and v components on a regular
    lon/lat (or x/y) grid, optionally with a time dimension. Interpolation
    is linear in every dimension. Missing data (land) is treated as zero
    velocity, so currents taper to zero across the coastal cell. Points
    outside the grid sample as NaN.

    Extra dimensions of length one (e.g. a single depth level) are
    squeezed; a longer extra dimension is an error asking for a selection,
    never a silent slice.
    """

    def __init__(self, ds, u, v, lon, lat, time, coords):
        if coords not in ("lonlat", "xy"):
            raise ValueError(f"coords must be 'lonlat' or 'xy', got {coords!r}")
        for name in (u, v):
            if name not in ds:
                raise KeyError(
                    f"variable {name!r} not in dataset; "
                    f"available: {sorted(ds.data_vars)}"
                )
        for name in (lon, lat):
            if name not in ds.coords:
                raise KeyError(
                    f"coordinate {name!r} not in dataset; "
                    f"available: {sorted(ds.coords)}"
                )

        self.coords = coords
        self.lon = np.asarray(ds[lon].values, dtype=float)
        self.lat = np.asarray(ds[lat].values, dtype=float)

        self.steady = time is None or time not in ds.dims
        if self.steady:
            dims = (lat, lon)
            self.t = None
            self._epoch = None
        else:
            dims = (time, lat, lon)
            tvals = ds[time].values
            if np.issubdtype(tvals.dtype, np.datetime64):
                self._epoch = tvals[0]
                self.t = (tvals - tvals[0]) / np.timedelta64(1, "s")
            else:
                self._epoch = None
                self.t = np.asarray(tvals, dtype=float)

        U = self._component(ds, u, dims)
        V = self._component(ds, v, dims)

        # Ascending axes keep window checks and seed ordering simple.
        if not self.steady and self.t[0] > self.t[-1]:
            self.t = self.t[::-1]
            U, V = U[::-1], V[::-1]
        if self.lat[0] > self.lat[-1]:
            self.lat = self.lat[::-1]
            U, V = U[..., ::-1, :], V[..., ::-1, :]
        if self.lon[0] > self.lon[-1]:
            self.lon = self.lon[::-1]
            U, V = U[..., ::-1], V[..., ::-1]

        # Missing values become zero velocity before interpolation: a NaN
        # corner would otherwise poison every point in its cell, including
        # the ocean node beside it.
        missing = np.isnan(U) | np.isnan(V)
        U = np.where(missing, 0.0, U)
        V = np.where(missing, 0.0, V)
        # A cell is land if it is missing at every time.
        land = missing if self.steady else missing.all(axis=0)

        grid = (self.lat, self.lon) if self.steady else (self.t, self.lat, self.lon)
        self._u = RegularGridInterpolator(
            grid, U, method="linear", bounds_error=False, fill_value=np.nan
        )
        self._v = RegularGridInterpolator(
            grid, V, method="linear", bounds_error=False, fill_value=np.nan
        )
        self._land = RegularGridInterpolator(
            (self.lat, self.lon), land.astype(float), method="nearest",
            bounds_error=False, fill_value=1.0,
        )

    @staticmethod
    def _component(ds, name, dims):
        da = ds[name]
        for d in list(da.dims):
            if d in dims:
                continue
            if da.sizes[d] == 1:
                da = da.squeeze(d, drop=True)
            else:
                raise ValueError(
                    f"variable {name!r} has extra dimension {d!r} of length "
                    f"{da.sizes[d]}; select a single level (e.g. .isel({d}=0)) first"
                )
        missing = [d for d in dims if d not in da.dims]
        if missing:
            raise ValueError(
                f"variable {name!r} is missing dimension(s) {missing}; "
                f"it has {list(da.dims)}"
            )
        return da.transpose(*dims).values.astype(float)

    def seconds(self, when):
        """Convert a time to seconds on this field's internal time axis."""
        if self.steady:
            return 0.0
        if self._epoch is not None:
            return float((np.datetime64(when) - self._epoch) / np.timedelta64(1, "s"))
        return float(when)

    def describe_time(self, t_seconds):
        """Render an internal time back in the dataset's own units."""
        if self._epoch is not None:
            return str(self._epoch + np.timedelta64(int(round(t_seconds)), "s"))
        return f"{t_seconds:g}"

    def check_window(self, t_start, t_end):
        """Refuse an integration window the time axis does not cover."""
        if self.steady:
            return
        lo, hi = sorted((t_start, t_end))
        if lo < self.t[0] or hi > self.t[-1]:
            raise ValueError(
                "integration window "
                f"[{self.describe_time(lo)}, {self.describe_time(hi)}] is not "
                "covered by the velocity data, which spans "
                f"[{self.describe_time(self.t[0])}, {self.describe_time(self.t[-1])}]"
            )

    def is_water(self, lon_pts, lat_pts):
        """True where a point lies on the grid and its nearest node is not land."""
        pts = np.column_stack([np.ravel(lat_pts), np.ravel(lon_pts)])
        return (self._land(pts) == 0).reshape(np.shape(lon_pts))

    def __call__(self, t, lon_pts, lat_pts):
        """Velocities at points, at internal time t (seconds). NaN off-grid."""
        if self.steady:
            pts = np.column_stack([lat_pts, lon_pts])
        else:
            pts = np.column_stack(
                [np.full(len(lon_pts), t), lat_pts, lon_pts]
            )
        return self._u(pts), self._v(pts)
