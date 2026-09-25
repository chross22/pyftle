"""LCS candidate extraction from FTLE fields."""

import numpy as np


def lcs_mask(ftle_field, percentile=95):
    """Boolean mask of LCS candidates: cells at or above an FTLE percentile.

    This is threshold extraction, not ridge extraction in the differential-
    geometric sense (no Hessian test); it marks the high-stretching regions
    within which ridge-following would locate the material lines. NaN cells
    are never marked. Returns a boolean DataArray on the same grid.
    """
    if not 0 < percentile < 100:
        raise ValueError(f"percentile must be in (0, 100), got {percentile}")
    values = np.asarray(ftle_field.values, dtype=float)
    if np.all(np.isnan(values)):
        raise ValueError("the FTLE field is entirely NaN")
    threshold = np.nanpercentile(values, percentile)
    mask = ftle_field >= threshold
    mask.name = "lcs_mask"
    mask.attrs = {
        "percentile": percentile,
        "threshold": float(threshold),
        "source": ftle_field.name,
    }
    return mask
