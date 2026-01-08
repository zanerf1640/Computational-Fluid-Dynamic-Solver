"""
Time integration loop scaffolding for incompressible CFD.
Provides a simple projection step with advection and diffusion hooks.
"""

import numpy as np

from grid import Grid
from fields import FieldSet, clone_fields
from operators import divergence, laplacian, advect_velocity_staggered
from bc import apply_bc
from pressure_solver import jacobi_pressure


def project_velocity(fields: FieldSet, grid: Grid, dt: float, bc_config):
    """Projection step: make velocity divergence-free.

    1) Compute divergence (cell-centered)
    2) Solve Poisson for pressure
    3) Subtract pressure gradient from velocities (staggered or collocated)
    """
    # Compute divergence at cell centers
    div = divergence(fields.u, fields.v, fields.w, grid)
    rhs = div / dt

    # Pressure solve (p has ghosts; rhs assumed padded similarly)
    p, iters, res = jacobi_pressure(fields.p, rhs, grid, bc_config.get("pressure", {}))
    fields.p[...] = p

    # Apply pressure gradient correction
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    if grid.staggered:
        # u at x-faces: subtract dp/dx at faces
        fields.u[..., 1:-1] -= dt * (fields.p[..., 1:] - fields.p[..., :-1]) / dx
        # v at y-faces
        fields.v[:, 1:-1, :] -= dt * (fields.p[:, 1:, :] - fields.p[:, :-1, :]) / dy
        # w at z-faces
        fields.w[1:-1, ...] -= dt * (fields.p[1:, ...] - fields.p[:-1, ...]) / dz
    else:
        # collocated central differences (interior only)
        fields.u[..., 1:-1] -= dt * (fields.p[..., 2:] - fields.p[..., :-2]) / (2 * dx)
        fields.v[:, 1:-1, :] -= dt * (fields.p[:, 2:, :] - fields.p[:, :-2, :]) / (2 * dy)
        fields.w[1:-1, ...] -= dt * (fields.p[2:, ...] - fields.p[:-2, ...]) / (2 * dz)

    # Re-apply BCs to enforce velocity boundaries after projection
    apply_bc(fields, grid, bc_config)

    return iters, res


def diffuse_velocity(fields: FieldSet, grid: Grid, nu: float, dt: float):
    """Implicit (Jacobi) diffusion step for velocities: (I - dt*nu*L) u = u_old.

    One Jacobi sweep; can be iterated if needed. This relaxes viscous timestep restriction.
    """
    if nu == 0.0:
        return

    dx2, dy2, dz2 = grid.dx * grid.dx, grid.dy * grid.dy, grid.dz * grid.dz
    denom = 1.0 + 2.0 * dt * nu * (1.0 / dx2 + 1.0 / dy2 + 1.0 / dz2)

    def jacobi_vel(comp: np.ndarray):
        out = np.empty_like(comp)
        out[...] = comp  # start from previous
        out[1:-1, 1:-1, 1:-1] = (
            comp[1:-1, 1:-1, 1:-1]
            + dt * nu * (
                (comp[1:-1, 1:-1, 2:] + comp[1:-1, 1:-1, :-2]) / dx2
                + (comp[1:-1, 2:, 1:-1] + comp[1:-1, :-2, 1:-1]) / dy2
                + (comp[2:, 1:-1, 1:-1] + comp[:-2, 1:-1, 1:-1]) / dz2
            )
        ) / denom
        return out

    # Modify in-place to preserve ghost cell values set by BCs
    fields.u[...] = jacobi_vel(fields.u)
    fields.v[...] = jacobi_vel(fields.v)
    fields.w[...] = jacobi_vel(fields.w)


def advect_velocity(fields: FieldSet, grid: Grid, dt: float):
    """Advect velocity components using staggered upwind (donor-cell)."""
    du_dt, dv_dt, dw_dt = advect_velocity_staggered(fields.u, fields.v, fields.w, grid)
    fields.u += dt * du_dt
    fields.v += dt * dv_dt
    fields.w += dt * dw_dt


def step(fields: FieldSet, grid: Grid, dt: float, bc_config, nu: float = 0.0):
    """Advance one time step: BCs -> advection -> diffusion -> projection -> BCs."""
    # Pre-BC
    apply_bc(fields, grid, bc_config)

    # Advection (simple placeholder)
    advect_velocity(fields, grid, dt)

    # Diffusion (optional)
    diffuse_velocity(fields, grid, nu, dt)

    # Projection to enforce divergence-free
    iters, res = project_velocity(fields, grid, dt, bc_config)

    # Post-BC
    apply_bc(fields, grid, bc_config)

    return {"pressure_iters": iters, "pressure_residual": res}


def cfl_timestep(fields: FieldSet, grid: Grid, cfl: float = 0.5) -> float:
    """Compute a stable timestep based on CFL constraint for explicit parts.

    Uses max |u|/dx + |v|/dy + |w|/dz. Adds small epsilon to avoid division by zero.
    """
    eps = 1e-12
    umax = float(np.max(np.abs(fields.u)))
    vmax = float(np.max(np.abs(fields.v)))
    wmax = float(np.max(np.abs(fields.w)))

    inv_dt = (umax / grid.dx) + (vmax / grid.dy) + (wmax / grid.dz) + eps
    return cfl / inv_dt


def viscous_timestep(grid: Grid, nu: float, cfl_visc: float = 0.5) -> float:
    """Viscous stability limit for explicit diffusion."""
    if nu <= 0.0:
        return float("inf")
    h_min2 = min(grid.dx, grid.dy, grid.dz) ** 2
    return cfl_visc * h_min2 / nu
