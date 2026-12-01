# pyftle

Finite-time Lyapunov exponent (FTLE) fields and Lagrangian coherent
structure (LCS) candidates from gridded ocean velocities, such as Copernicus
Marine `uo`/`vo`. A companion to
[pydatamatch](https://github.com/chross22/pydatamatch).

The FTLE measures how fast nearby water parcels separate over a time window.
Forward-time ridges mark repelling lines (transport barriers). Backward-time
ridges mark attracting lines, where drifting material collects.

## Install

```bash
pip install git+https://github.com/chross22/pyftle
```

## Example

```python
import numpy as np
import xarray as xr
import pyftle

ds = xr.open_dataset("currents.nc")  # uo, vo on (time, latitude, longitude)

f = pyftle.ftle(ds, duration=np.timedelta64(10, "D"),
                t0="2015-06-01", direction="backward")
lcs = pyftle.lcs_mask(f, percentile=95)
```

## Functions

| Function | Returns |
|---|---|
| `ftle(ds, duration, t0, direction, ...)` | FTLE field (1/s) as an `xarray.DataArray` on the seed grid. Land and off-grid seeds are NaN. |
| `advect(ds, lon0, lat0, duration, t0, direction, ...)` | Final particle positions `(lon, lat)`. |
| `lcs_mask(ftle_field, percentile=95)` | Boolean mask of cells at or above the FTLE percentile. |

## Documentation

- [docs/01-usage.md](docs/01-usage.md): inputs, parameters, outputs.
- [docs/02-methods.md](docs/02-methods.md): method, limitations, verification.
- [CHANGELOG.md](CHANGELOG.md): release notes.

## Development

```bash
pip install -e ".[dev]"
pytest
```

MIT licence.
