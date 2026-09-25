# pyftle

Finite-time Lyapunov exponent (FTLE) fields and Lagrangian coherent
structure (LCS) candidates from gridded ocean velocities. A companion to
[pydatamatch](https://github.com/chross22/pydatamatch): where pydatamatch
joins environmental fields onto observations, pyftle turns velocity fields
(e.g. Copernicus Marine `uo`/`vo`) into maps of transport structure.

The FTLE at a point measures how fast initially nearby water parcels
separate over a finite time window. Ridges of the forward-time FTLE mark
repelling material lines (transport barriers); ridges of the backward-time
FTLE mark attracting lines, where drifting material — larvae, chlorophyll,
oil — collects.

```python
import numpy as np
import xarray as xr
import pyftle

ds = xr.open_dataset("currents.nc")  # uo, vo on (time, latitude, longitude)

f = pyftle.ftle(
    ds,
    duration=np.timedelta64(10, "D"),
    t0="2015-06-01",
    direction="backward",
)
lcs = pyftle.lcs_mask(f, percentile=95)
```

`ftle` returns an `xarray.DataArray` in 1/s on the seed grid (the velocity
grid by default; pass `seed_lon`/`seed_lat` for a finer or smaller grid).
`advect` exposes the underlying trajectory integration directly.

## Installation

```bash
pip install git+https://github.com/chross22/pyftle
```

## Input requirements

Any `xarray.Dataset` with u and v velocity components in m/s on a regular
longitude/latitude grid, with or without a time dimension. Variable and
coordinate names default to the Copernicus Marine conventions
(`uo`, `vo`, `longitude`, `latitude`, `time`) and are overridable. A missing
name is an error listing the candidates, never a guess. An extra dimension
such as depth is squeezed when it has length one and refused otherwise,
naming the selection to make.

For idealised or model-native Cartesian fields, `coords="xy"` treats
positions and velocities in the same length unit with no spherical-metric
conversion.

## Method

1. A grid of particles is advected through the velocity field with
   fourth-order Runge–Kutta integration (`nsteps` equal steps over the
   window). Velocities are interpolated linearly in longitude, latitude,
   and time. On a lon/lat grid, m/s velocities are converted to angular
   rates with the spherical metric (dx = R cos φ dλ). Particles that leave
   the grid or sit over missing data (land) hold their position.
2. The flow-map gradient is estimated by central differences on the seed
   grid, metric-corrected on lon/lat grids at both the seed and final
   latitudes.
3. The FTLE is ln(λmax(C)) / (2|T|), with C = FᵀF the Cauchy–Green strain
   tensor (Shadden, Lekien & Marsden 2005, Physica D 212, 271–304).
4. `lcs_mask` marks cells at or above a chosen FTLE percentile. This is
   threshold extraction of high-stretching regions, not differential-
   geometric ridge extraction; see Limitations.

An integration window not covered by the data's time axis is refused
before any integration, naming both windows.

## Limitations

- `lcs_mask` thresholds the FTLE; it does not test the Hessian ridge
  condition, so masks are regions containing LCSs rather than the material
  lines themselves.
- Particles freeze at coastlines and open boundaries rather than being
  flagged, which biases the FTLE low in cells whose neighbourhoods touch
  land within the window.
- Velocity interpolation is linear; the integration time step is fixed
  (`nsteps`), not adaptive. For strongly time-dependent fields, check
  convergence by doubling `nsteps`.
- No account is taken of vertical motion: trajectories are horizontal at
  the level the velocities describe.

## Verification

The test suite is analytic and offline:

- A linear saddle flow (u = ax, v = −ay) recovers the exact Lyapunov
  exponent a to 2%, forward and backward.
- Solid-body rotation gives FTLE ≈ 0.
- Uniform flow displaces particles exactly and yields FTLE < 1e-6 /s on a
  lon/lat grid.
- The standard time-dependent double gyre (Shadden et al. 2005) produces a
  finite, strongly structured field.

```bash
pip install -e ".[dev]"
pytest
```
