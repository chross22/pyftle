# Methods

*C. H. Ross. 2026-12-01. Distributed with pyftle under the MIT licence.*

## 1. Scope

This chapter describes how FTLE fields and LCS masks are computed, the
known limitations, and the verification performed. Parameters are listed
in `docs/01-usage.md`.

## 2. Advection

Particles are advanced with fourth-order Runge–Kutta integration in
`nsteps` equal steps over the window. Velocities are interpolated linearly
in longitude, latitude, and time.

On a lon/lat grid, m/s velocities are converted to angular rates with the
spherical metric (dx = R cos φ dλ, dy = R dφ, R = 6371 km).

Missing values are set to zero velocity before interpolation. Currents
therefore taper to zero across the coastal cell, and particles do not cross
land. Particles that leave the grid hold their position.

## 3. FTLE

The flow-map gradient F is estimated by central differences on the seed
grid. On lon/lat grids it is metric-corrected at both the seed and final
latitudes. The FTLE is

  σ = ln(λmax(C)) / (2|T|),

where C = FᵀF is the Cauchy–Green strain tensor and T the integration time
(Shadden, Lekien & Marsden 2005). Seeds whose nearest grid node is land, or
that lie outside the grid, are set to NaN.

## 4. LCS mask

`lcs_mask` marks cells at or above a percentile of the FTLE. It is
threshold extraction of high-stretching regions, not ridge extraction.

## 5. Limitations

- The mask is not tested against the Hessian ridge condition. It marks
  regions that contain LCSs, not the material lines themselves.
- Particles that leave the grid are frozen, not flagged. FTLE near open
  boundaries is biased low.
- Zero velocity on land biases FTLE low in the first ocean cell off the
  coast.
- Longitude is not wrapped. Global grids do not connect across the seam.
- The time step is fixed. For strongly time-dependent fields, check
  convergence by doubling `nsteps`.
- Motion is horizontal only, at the level the velocities describe.

## 6. Verification

The test suite is analytic and runs offline (`pytest`).

| Test | Expected result |
|---|---|
| Linear saddle u = ax, v = −ay | FTLE = a within 0.01, forward and backward |
| Solid-body rotation | FTLE ≈ 0 |
| Uniform flow, lon/lat grid | Exact displacement; FTLE < 1e-6 /s |
| Double gyre (Shadden et al. 2005) | Finite, strongly structured field |
| Land block in uniform flow | Land seeds NaN; ocean seeds finite |
| Descending time axis | Same trajectories as ascending |

## 7. Planned work

- Ridge extraction by the Hessian criterion.
- Flagging of particles that leave the domain.
- Longitude wrapping for global grids.

## 8. References

Shadden, S. C., Lekien, F., & Marsden, J. E. (2005). Definition and
properties of Lagrangian coherent structures from finite-time Lyapunov
exponents in two-dimensional aperiodic flows. *Physica D*, 212, 271–304.
