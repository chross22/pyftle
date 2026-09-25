import numpy as np
import pytest
import xarray as xr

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
