import numpy as np
import pytest
import xarray as xr

from pyftle import lcs_mask


def field(values):
    values = np.asarray(values, dtype=float)
    return xr.DataArray(
        values,
        dims=("y", "x"),
        coords={"y": np.arange(values.shape[0]), "x": np.arange(values.shape[1])},
        name="ftle_forward",
    )


def test_mask_marks_the_top_fraction():
    rng = np.random.default_rng(0)
    f = field(rng.random((50, 50)))
    mask = lcs_mask(f, percentile=95)
    frac = mask.values.mean()
    assert 0.04 <= frac <= 0.06
    assert mask.dtype == bool
    assert mask.attrs["source"] == "ftle_forward"


def test_nan_cells_are_never_marked():
    values = np.ones((4, 4))
    values[0, 0] = np.nan
    values[3, 3] = 5.0
    mask = lcs_mask(field(values), percentile=90)
    assert not mask.values[0, 0]
    assert mask.values[3, 3]


def test_all_nan_field_is_refused():
    with pytest.raises(ValueError, match="entirely NaN"):
        lcs_mask(field(np.full((3, 3), np.nan)))


def test_percentile_bounds():
    with pytest.raises(ValueError, match="percentile"):
        lcs_mask(field(np.ones((3, 3))), percentile=100)
