# Usage

*C. H. Ross. 2026-12-01. Distributed with pyftle under the MIT licence.*

## 1. Scope

This chapter lists the inputs, parameters, and outputs of the three public
functions. The method is described in `docs/02-methods.md`.

## 2. Input data

Any `xarray.Dataset` with u and v velocity components on a regular grid,
with or without a time dimension.

- Default names follow Copernicus Marine: `uo`, `vo`, `longitude`,
  `latitude`, `time`. All are overridable. A missing name raises an error
  that lists the available names.
- Velocities are in m/s on a lon/lat grid (`coords="lonlat"`). For
  Cartesian fields, `coords="xy"` uses positions and velocities in the same
  length unit with no spherical conversion.
- Axes may be ascending or descending.
- An extra dimension (e.g. depth) is squeezed if it has length one.
  Otherwise an error asks for a selection such as `ds.isel(depth=0)`.
- Missing values (NaN) are treated as land.

## 3. Common parameters

| Parameter | Default | Meaning |
|---|---|---|
| `duration` | required | Integration window: seconds, `datetime.timedelta`, or `numpy.timedelta64`. Must be positive and finite. |
| `t0` | `None` | Release time. Required when the dataset has a time dimension. |
| `direction` | `"forward"` | `"forward"` or `"backward"` in time. |
| `u`, `v` | `"uo"`, `"vo"` | Velocity variable names. |
| `lon`, `lat`, `time` | `"longitude"`, `"latitude"`, `"time"` | Coordinate names. |
| `coords` | `"lonlat"` | `"lonlat"` (m/s on degrees) or `"xy"` (Cartesian). |
| `nsteps` | `100` | Number of fixed RK4 steps over the window. Positive integer. |

The integration window must lie within the dataset's time axis; otherwise
an error names both spans.

## 4. Functions

### 4.1 `ftle(ds, duration, ..., seed_lon=None, seed_lat=None)`

Returns the FTLE in 1/s as a `DataArray` named `ftle_forward` or
`ftle_backward`, with attributes `units`, `direction`, and
`integration_time_s`.

`seed_lon` and `seed_lat` are 1-D, strictly monotonic axes of at least two
points. They default to the velocity grid. A finer seed grid resolves
thinner structures. Seeds on land or outside the velocity grid are NaN.

### 4.2 `advect(ds, lon0, lat0, duration, ...)`

Returns final positions `(lon, lat)`. `lon0` and `lat0` are broadcast
against each other, so a scalar and an array may be mixed.

### 4.3 `lcs_mask(ftle_field, percentile=95)`

Returns a boolean `DataArray`, True where the FTLE is at or above the given
percentile of the non-NaN values. `percentile` is in (0, 100). The
threshold is stored in the `threshold` attribute.
