# Changelog

## 0.2.0 (2026-12-01)

### Fixed

- Land and off-grid seeds now return NaN from `ftle` instead of 0. The zeros
  lowered the `lcs_mask` percentile threshold on coastal domains.
- Ocean grid nodes beside land no longer sample NaN velocity. Missing values
  are now zero velocity before interpolation, so currents taper to zero
  across the coastal cell instead of freezing particles one cell offshore.
- Datasets with a descending time axis are accepted.
- NumPy integer durations (e.g. `np.int64`) are accepted. Infinite or NaN
  durations are refused.
- `nsteps` must be a positive integer; `0` previously raised
  `ZeroDivisionError`.
- `advect` broadcasts `lon0` against `lat0`.
- `ftle` refuses non-monotonic seed axes.

### Changed

- Coastal FTLE values differ slightly from 0.1.0 because of the land
  handling above.

### Documentation

- Shorter README; usage and methods chapters in `docs/`.

## 0.1.0

- Initial release: `ftle`, `advect`, `lcs_mask`.
