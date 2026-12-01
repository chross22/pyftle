import numpy as np
import pytest
import xarray as xr

import pyftle


def steady_xy(ufunc, vfunc, extent=2.0, n=81):
    x = np.linspace(-extent, extent, n)
    y = np.linspace(-extent, extent, n)
    X, Y = np.meshgrid(x, y)
    return xr.Dataset(
        {"u": (("y", "x"), ufunc(X, Y)), "v": (("y", "x"), vfunc(X, Y))},
        coords={"x": x, "y": y},
    )


def test_saddle_flow_recovers_analytic_exponent():
    # u = a x, v = -a y has Lyapunov exponent exactly a everywhere.
    a = 0.5
    ds = steady_xy(lambda X, Y: a * X, lambda X, Y: -a * Y)
    seeds = np.linspace(-0.2, 0.2, 21)
    f = pyftle.ftle(ds, duration=2.0, u="u", v="v", lon="x", lat="y",
                    coords="xy", seed_lon=seeds, seed_lat=seeds, nsteps=200)
    np.testing.assert_allclose(f.values, a, atol=0.01)
    assert f.attrs["units"] == "1/s"
    assert f.name == "ftle_forward"


def test_backward_saddle_swaps_the_exponent():
    # Backward in time, the contracting axis becomes the stretching one:
    # the exponent is still a.
    a = 0.5
    ds = steady_xy(lambda X, Y: a * X, lambda X, Y: -a * Y)
    seeds = np.linspace(-0.2, 0.2, 21)
    f = pyftle.ftle(ds, duration=2.0, direction="backward", u="u", v="v",
                    lon="x", lat="y", coords="xy",
                    seed_lon=seeds, seed_lat=seeds, nsteps=200)
    np.testing.assert_allclose(f.values, a, atol=0.01)
    assert f.name == "ftle_backward"


def test_solid_rotation_has_zero_exponent():
    ds = steady_xy(lambda X, Y: -Y, lambda X, Y: X)
    seeds = np.linspace(-0.5, 0.5, 21)
    f = pyftle.ftle(ds, duration=1.0, u="u", v="v", lon="x", lat="y",
                    coords="xy", seed_lon=seeds, seed_lat=seeds, nsteps=400)
    np.testing.assert_allclose(f.values, 0.0, atol=0.02)


def double_gyre(A=0.1, eps=0.25, omega=2 * np.pi / 10):
    x = np.linspace(0, 2, 201)
    y = np.linspace(0, 1, 101)
    t = np.arange(0, 20.5, 0.5)
    T, Y, X = np.meshgrid(t, y, x, indexing="ij")
    a = eps * np.sin(omega * T)
    b = 1 - 2 * eps * np.sin(omega * T)
    fxt = a * X**2 + b * X
    dfdx = 2 * a * X + b
    U = -np.pi * A * np.sin(np.pi * fxt) * np.cos(np.pi * Y)
    V = np.pi * A * np.cos(np.pi * fxt) * np.sin(np.pi * Y) * dfdx
    return xr.Dataset(
        {"u": (("time", "y", "x"), U), "v": (("time", "y", "x"), V)},
        coords={"time": t, "y": y, "x": x},
    )


def test_double_gyre_ftle_is_finite_and_structured():
    ds = double_gyre()
    f = pyftle.ftle(ds, duration=10.0, t0=0.0, u="u", v="v", lon="x", lat="y",
                    coords="xy", seed_lon=np.linspace(0.05, 1.95, 40),
                    seed_lat=np.linspace(0.05, 0.95, 20), nsteps=200)
    assert np.all(np.isfinite(f.values))
    # The double gyre's separatrix produces strong stretching; the field
    # must show real structure, not a constant.
    assert f.values.max() > 0.2
    assert f.values.max() > 2 * np.median(f.values)


def test_lonlat_uniform_flow_is_shear_free_to_leading_order():
    lon = np.linspace(-70, -65, 51)
    lat = np.linspace(38, 42, 41)
    times = np.array(["2015-06-01", "2015-06-03"], dtype="datetime64[ns]")
    U = np.full((2, 41, 51), 0.5)
    V = np.zeros((2, 41, 51))
    ds = xr.Dataset(
        {"uo": (("time", "latitude", "longitude"), U),
         "vo": (("time", "latitude", "longitude"), V)},
        coords={"time": times, "latitude": lat, "longitude": lon},
    )
    f = pyftle.ftle(ds, duration=np.timedelta64(1, "D"), t0="2015-06-01",
                    seed_lon=np.linspace(-68, -67, 11),
                    seed_lat=np.linspace(39, 40, 11))
    assert np.all(np.isfinite(f.values))
    assert np.abs(f.values).max() < 1e-6  # 1/s


def test_t0_required_for_time_dependent_data():
    ds = double_gyre()
    with pytest.raises(ValueError, match="t0 is required"):
        pyftle.ftle(ds, duration=1.0, u="u", v="v", lon="x", lat="y",
                    coords="xy")


def test_seed_grid_needs_two_points_per_axis():
    ds = steady_xy(lambda X, Y: X, lambda X, Y: Y)
    with pytest.raises(ValueError, match="at least 2 points"):
        pyftle.ftle(ds, duration=1.0, u="u", v="v", lon="x", lat="y",
                    coords="xy", seed_lon=[0.0], seed_lat=[0.0, 0.1])


def test_extra_depth_dimension_must_be_selected():
    ds = steady_xy(lambda X, Y: X, lambda X, Y: Y)
    ds = ds.expand_dims(depth=[0.0, 10.0]).transpose("depth", "y", "x")
    with pytest.raises(ValueError, match="depth.*select a single level"):
        pyftle.ftle(ds, duration=1.0, u="u", v="v", lon="x", lat="y",
                    coords="xy")


def test_land_and_off_grid_seeds_are_nan():
    lon = np.linspace(-70, -60, 41)
    lat = np.linspace(40, 45, 21)
    U = np.full((21, 41), 0.1)
    U[:, 30:] = np.nan
    ds = xr.Dataset(
        {"uo": (("latitude", "longitude"), U),
         "vo": (("latitude", "longitude"), np.where(np.isnan(U), np.nan, 0.0))},
        coords={"longitude": lon, "latitude": lat},
    )
    f = pyftle.ftle(ds, duration=86400)
    assert np.isnan(f.values[:, 30:]).all()
    assert np.isfinite(f.values[:, :30]).all()

    seeds = np.linspace(-75, -71, 5)  # entirely west of the grid
    g = pyftle.ftle(ds, duration=86400, seed_lon=seeds)
    assert np.isnan(g.values).all()


def test_non_monotonic_seeds_are_refused():
    ds = steady_xy(lambda X, Y: X, lambda X, Y: -Y)
    with pytest.raises(ValueError, match="monotonic"):
        pyftle.ftle(ds, duration=1.0, u="u", v="v", lon="x", lat="y",
                    coords="xy", seed_lon=[0.0, 0.1, 0.1, 0.2])
