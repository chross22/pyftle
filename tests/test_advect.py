import numpy as np
import pytest
import xarray as xr

import pyftle
from pyftle import advect


def uniform_xy(u0=0.1, v0=0.0):
    x = np.linspace(-2, 2, 41)
    y = np.linspace(-2, 2, 41)
    U = np.full((41, 41), u0)
    V = np.full((41, 41), v0)
    return xr.Dataset(
        {"u": (("y", "x"), U), "v": (("y", "x"), V)},
        coords={"x": x, "y": y},
    )


def test_uniform_flow_displaces_exactly():
    ds = uniform_xy(u0=0.1, v0=-0.05)
    lon0 = np.array([0.0, 0.5])
    lat0 = np.array([0.0, -0.5])
    xf, yf = advect(ds, lon0, lat0, duration=10.0,
                    u="u", v="v", lon="x", lat="y", coords="xy")
    np.testing.assert_allclose(xf, lon0 + 1.0, atol=1e-10)
    np.testing.assert_allclose(yf, lat0 - 0.5, atol=1e-10)


def test_backward_reverses_forward():
    ds = uniform_xy(u0=0.1)
    xf, yf = advect(ds, np.array([0.0]), np.array([0.0]), duration=5.0,
                    direction="backward", u="u", v="v", lon="x", lat="y",
                    coords="xy")
    np.testing.assert_allclose(xf, [-0.5], atol=1e-10)


def test_particles_off_grid_freeze():
    ds = uniform_xy(u0=1.0)
    # Reaches the boundary at t=1; may overshoot by at most one step's
    # travel before every stage samples off-grid, then holds.
    kwargs = dict(u="u", v="v", lon="x", lat="y", coords="xy", nsteps=1000)
    xf, _ = advect(ds, np.array([1.0]), np.array([0.0]), duration=100.0, **kwargs)
    assert xf[0] <= 2.0 + 1.0 * (100.0 / 1000)
    # Frozen: doubling the remaining time moves it nowhere.
    xf2, _ = advect(ds, np.array([1.0]), np.array([0.0]), duration=200.0,
                    u="u", v="v", lon="x", lat="y", coords="xy", nsteps=2000)
    np.testing.assert_allclose(xf2, xf, atol=1e-9)


def test_time_window_outside_data_is_refused():
    ds = uniform_xy()
    times = np.array(["2015-06-01", "2015-06-02"], dtype="datetime64[ns]")
    ds = ds.expand_dims(time=times).transpose("time", "y", "x")
    with pytest.raises(ValueError, match="not covered"):
        advect(ds, np.array([0.0]), np.array([0.0]),
               duration=np.timedelta64(30, "D"), t0="2015-06-01",
               u="u", v="v", lon="x", lat="y", coords="xy")


def test_missing_variable_names_candidates():
    ds = uniform_xy()
    with pytest.raises(KeyError, match="'uo'.*'u', 'v'"):
        advect(ds, np.array([0.0]), np.array([0.0]), duration=1.0,
               lon="x", lat="y", coords="xy")


def test_nonpositive_duration_is_refused():
    ds = uniform_xy()
    with pytest.raises(ValueError, match="positive"):
        advect(ds, np.array([0.0]), np.array([0.0]), duration=0,
               u="u", v="v", lon="x", lat="y", coords="xy")


def _uniform_lonlat(times=None):
    lon = np.linspace(-70, -60, 41)
    lat = np.linspace(40, 45, 21)
    shape = (21, 41) if times is None else (len(times), 21, 41)
    dims = ("latitude", "longitude") if times is None else ("time", "latitude", "longitude")
    coords = {"longitude": lon, "latitude": lat}
    if times is not None:
        coords["time"] = np.array(times, dtype="datetime64[ns]")
    return xr.Dataset(
        {"uo": (dims, np.full(shape, 0.1)), "vo": (dims, np.zeros(shape))},
        coords=coords,
    )


def test_numpy_integer_duration_is_accepted():
    ds = _uniform_lonlat()
    a = pyftle.advect(ds, -65.0, 42.0, np.int64(3600))
    b = pyftle.advect(ds, -65.0, 42.0, 3600)
    np.testing.assert_allclose(a, b)


@pytest.mark.parametrize("duration", [float("inf"), float("nan"), 0, -5])
def test_bad_duration_is_refused(duration):
    with pytest.raises(ValueError, match="duration"):
        pyftle.advect(_uniform_lonlat(), -65.0, 42.0, duration)


@pytest.mark.parametrize("nsteps", [0, -1, 2.5, True])
def test_bad_nsteps_is_refused(nsteps):
    with pytest.raises(ValueError, match="nsteps"):
        pyftle.advect(_uniform_lonlat(), -65.0, 42.0, 3600, nsteps=nsteps)


def test_descending_time_axis_is_handled():
    asc = _uniform_lonlat(["2015-06-01", "2015-06-02", "2015-06-03"])
    desc = asc.isel(time=slice(None, None, -1))
    a = pyftle.advect(asc, -65.0, 42.0, 86400, t0="2015-06-01")
    b = pyftle.advect(desc, -65.0, 42.0, 86400, t0="2015-06-01")
    np.testing.assert_allclose(a, b)


def test_seed_positions_broadcast():
    x, y = pyftle.advect(_uniform_lonlat(), np.array([-66.0, -65.0]), 42.0, 3600)
    assert x.shape == y.shape == (2,)


def test_ocean_node_beside_land_keeps_its_velocity():
    ds = _uniform_lonlat()
    ds["uo"][:, 30:] = np.nan
    ds["vo"][:, 30:] = np.nan
    lon29 = float(ds.longitude[29])
    x, _ = pyftle.advect(ds, lon29 - 0.5, 42.0, 600)
    assert x > lon29 - 0.5
