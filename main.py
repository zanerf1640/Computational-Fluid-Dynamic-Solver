"""
Minimal driver for CFD_Solver to run a short test case.
Sets up grid/fields, applies initial conditions, runs a few steps, writes output.
"""

import os
import numpy as np

from grid import Grid
from fields import allocate_fields, set_uniform_velocity, set_uniform_pressure
from bc import apply_bc
from time_integrators import step, cfl_timestep, viscous_timestep
import output


def lid_driven_cavity_bc(u_top: float = 1.0):
    """Boundary configuration for a 3D lid-driven cavity."""
    return {
        "pressure": {
            "x-": {"type": "neumann"},
            "x+": {"type": "neumann"},
            "y-": {"type": "neumann"},
            "y+": {"type": "neumann"},
            "z-": {"type": "neumann"},
            "z+": {"type": "neumann"},
        },
        "velocity": {
            "x-": {"type": "noslip"},
            "x+": {"type": "noslip"},
            "y-": {"type": "noslip"},
            "y+": {"type": "dirichlet", "value": (u_top, 0.0, 0.0)},  # moving lid in +x
            "z-": {"type": "noslip"},
            "z+": {"type": "noslip"},
        },
    }


def main():
    # Parameters
    nx = ny = nz = 48  # 3D cavity (48×48×48 = 110K cells, manageable)
    L = 1.0
    dx = dy = dz = L / nx
    nu = 0.01
    cfl = 0.5
    cfl_visc = 0.5
    dt_max = 1e9  # cap if desired
    n_steps = 100  # Reduced from 200
    output_every = 5

    grid = Grid(nx=nx, ny=ny, nz=nz, dx=dx, dy=dy, dz=dz, staggered=True, ghost_cells=1)
    fields = allocate_fields(grid, include_ghosts=True)
    set_uniform_velocity(fields, (0.0, 0.0, 0.0))
    set_uniform_pressure(fields, 0.0)

    bc_config = lid_driven_cavity_bc(u_top=1.0)

    run_dir = output.ensure_run_dir(os.getcwd())
    print(f"Run directory: {run_dir}")

    for step_idx in range(1, n_steps + 1):
        dt_adv = cfl_timestep(fields, grid, cfl=cfl)
        dt_visc = viscous_timestep(grid, nu, cfl_visc=cfl_visc)
        dt = min(dt_adv, dt_visc, dt_max)
        stats = step(fields, grid, dt, bc_config, nu=nu)

        if step_idx % output_every == 0:
            scalars = {"step": np.full(grid.pressure_shape, step_idx)}
            output.write_fields(run_dir, step_idx, grid, fields.u, fields.v, fields.w, fields.p, scalars=scalars, fmt="vtk")
            output.write_residuals(run_dir, {
                "step": step_idx,
                "dt": dt,
                "dt_adv": dt_adv,
                "dt_visc": dt_visc,
                "pressure_residual": stats["pressure_residual"],
                "pressure_iters": stats["pressure_iters"]
            })
            print(f"Step {step_idx}: dt={dt:.4e} (adv {dt_adv:.4e}, visc {dt_visc:.4e}), res={stats['pressure_residual']:.3e}, iters={stats['pressure_iters']}")

    print("Simulation complete.")


if __name__ == "__main__":
    main()
