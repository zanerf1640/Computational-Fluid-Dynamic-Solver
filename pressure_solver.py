"""
Pressure Poisson solver for incompressible projection step.
Uses simple Jacobi iterations on a uniform Cartesian grid. Ghost cells are
managed via boundary conditions each sweep.
"""

from typing import Tuple
import numpy as np

from grid import Grid
from bc import apply_pressure_bc


def jacobi_pressure(
    p: np.ndarray,
    rhs: np.ndarray,
    grid: Grid,
    bc_config,
    max_iters: int = 100,
    tol: float = 1e-5,
) -> Tuple[np.ndarray, int, float]:
    """Solve ∇²p = rhs with Dirichlet/Neumann/periodic BCs via Jacobi.

    Parameters
    ----------
    p : ndarray
        Initial pressure guess (modified in-place and returned).
    rhs : ndarray
        Right-hand side (e.g., divergence / dt). Should be cell-centered and include ghosts.
    grid : Grid
        Grid with spacings and ghost count.
    bc_config : dict
        Boundary condition configuration (pressure faces).
    max_iters : int
        Maximum Jacobi iterations.
    tol : float
        L2 residual tolerance.

    Returns
    -------
    p : ndarray
        Updated pressure field.
    it : int
        Iterations performed.
    res : float
        Final L2 residual.
    """
    dx2, dy2, dz2 = grid.dx * grid.dx, grid.dy * grid.dy, grid.dz * grid.dz
    inv_denom = 1.0 / (2.0 * (1.0 / dx2 + 1.0 / dy2 + 1.0 / dz2))

    p_new = np.empty_like(p)

    for it in range(1, max_iters + 1):
        # Jacobi update on interior (exclude ghost layers)
        p_new[1:-1, 1:-1, 1:-1] = (
            (p[1:-1, 1:-1, 2:] + p[1:-1, 1:-1, :-2]) / dx2
            + (p[1:-1, 2:, 1:-1] + p[1:-1, :-2, 1:-1]) / dy2
            + (p[2:, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]) / dz2
            - rhs[1:-1, 1:-1, 1:-1]
        ) * inv_denom

        # swap buffers
        p, p_new = p_new, p

        # apply BCs
        apply_pressure_bc(p, grid, bc_config)

        # compute residual (L2 over interior)
        lap_p = (
            (p[1:-1, 1:-1, 2:] - 2 * p[1:-1, 1:-1, 1:-1] + p[1:-1, 1:-1, :-2]) / dx2
            + (p[1:-1, 2:, 1:-1] - 2 * p[1:-1, 1:-1, 1:-1] + p[1:-1, :-2, 1:-1]) / dy2
            + (p[2:, 1:-1, 1:-1] - 2 * p[1:-1, 1:-1, 1:-1] + p[:-2, 1:-1, 1:-1]) / dz2
        )
        res = np.linalg.norm(lap_p + rhs[1:-1, 1:-1, 1:-1])
        if res < tol:
            return p, it, res

    return p, max_iters, res
