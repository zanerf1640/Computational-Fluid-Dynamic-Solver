"""
Discrete operators for a uniform Cartesian grid (staggered or collocated).
Assumes array layout [z, y, x] with x fastest. Ghost cells are expected to be
filled by boundary-condition logic before these operators are called.
"""

from typing import Tuple
import numpy as np

from grid import Grid


def divergence(u: np.ndarray, v: np.ndarray, w: np.ndarray, grid: Grid) -> np.ndarray:
    """Compute divergence at cell centers.

    For staggered layout, expects shapes:
      u: (nz, ny, nx+1), v: (nz, ny+1, nx), w: (nz+1, ny, nx)
    For collocated, all are (nz, ny, nx).
    Ghost layers (if any) should already be populated.
    """
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    if grid.staggered:
        du_dx = (u[..., 1:] - u[..., :-1]) / dx
        dv_dy = (v[:, 1:, :] - v[:, :-1, :]) / dy
        dw_dz = (w[1:, :, :] - w[:-1, :, :]) / dz
        # All three terms already cell-centered shapes (nz, ny, nx)
        return du_dx + dv_dy + dw_dz
    else:
        # Central differences on interior, zeros at boundary (ghosts assumed)
        div = np.zeros_like(u)
        div[...] = (
            (u[..., 2:] - u[..., :-2]) / (2 * dx)
            + (v[:, 2:, :] - v[:, :-2, :]) / (2 * dy)
            + (w[2:, :, :] - w[:-2, :, :]) / (2 * dz)
        )
        return div


def gradient_p(p: np.ndarray, grid: Grid) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute pressure gradient at cell centers (returns dpdx, dpdy, dpdz).

    Assumes p has ghost layers populated if boundary accuracy is needed.
    """
    dx, dy, dz = grid.dx, grid.dy, grid.dz
    dpdx = np.zeros_like(p)
    dpdy = np.zeros_like(p)
    dpdz = np.zeros_like(p)

    dpdx[..., 1:-1] = (p[..., 2:] - p[..., :-2]) / (2 * dx)
    dpdy[:, 1:-1, :] = (p[:, 2:, :] - p[:, :-2, :]) / (2 * dy)
    dpdz[1:-1, ...] = (p[2:, ...] - p[:-2, ...]) / (2 * dz)
    return dpdx, dpdy, dpdz


def laplacian(field: np.ndarray, grid: Grid) -> np.ndarray:
    """Cell-centered Laplacian with central differences. Expects ghosts filled."""
    dx2, dy2, dz2 = grid.dx * grid.dx, grid.dy * grid.dy, grid.dz * grid.dz
    out = np.zeros_like(field)
    out[1:-1, 1:-1, 1:-1] = (
        (field[1:-1, 1:-1, 2:] - 2 * field[1:-1, 1:-1, 1:-1] + field[1:-1, 1:-1, :-2]) / dx2
        + (field[1:-1, 2:, 1:-1] - 2 * field[1:-1, 1:-1, 1:-1] + field[1:-1, :-2, 1:-1]) / dy2
        + (field[2:, 1:-1, 1:-1] - 2 * field[1:-1, 1:-1, 1:-1] + field[:-2, 1:-1, 1:-1]) / dz2
    )
    return out


def advect_scalar(phi: np.ndarray, u: np.ndarray, v: np.ndarray, w: np.ndarray, grid: Grid, scheme: str = "upwind") -> np.ndarray:
    """Advect a cell-centered scalar phi using provided velocities (assumed cell-centered).

    Simple donor-cell upwind. Ghosts should be set before calling.
    """
    if scheme != "upwind":
        raise ValueError("Only 'upwind' scheme implemented")

    dx, dy, dz = grid.dx, grid.dy, grid.dz
    out = np.zeros_like(phi)

    # X-direction upwind
    u_c = u[..., 1:-1]
    phi_xm = phi[..., :-2]
    phi_xp = phi[..., 2:]
    upwind_x = np.where(u_c >= 0.0, phi[..., 1:-1], phi_xp)
    out[..., 1:-1] -= u_c * (phi_xp - phi_xm) / (2 * dx)
    out[..., 1:-1] += np.abs(u_c) * (phi_xm - phi_xp) / (2 * dx)

    # Y-direction upwind
    v_c = v[:, 1:-1, :]
    phi_ym = phi[:, :-2, :]
    phi_yp = phi[:, 2:, :]
    out[:, 1:-1, :] -= v_c * (phi_yp - phi_ym) / (2 * dy)
    out[:, 1:-1, :] += np.abs(v_c) * (phi_ym - phi_yp) / (2 * dy)

    # Z-direction upwind
    w_c = w[1:-1, ...]
    phi_zm = phi[:-2, ...]
    phi_zp = phi[2:, ...]
    out[1:-1, ...] -= w_c * (phi_zp - phi_zm) / (2 * dz)
    out[1:-1, ...] += np.abs(w_c) * (phi_zm - phi_zp) / (2 * dz)

    return out


# --- Staggered velocity advection (simplified donor-cell upwind) ---

def _upwind_derivative(f: np.ndarray, vel: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Compute first-order upwind derivative of f along axis using velocity sign."""
    f_minus = np.roll(f, 1, axis=axis)
    f_plus = np.roll(f, -1, axis=axis)
    return np.where(vel >= 0.0, (f - f_minus) / h, (f_plus - f) / h)


def _interp_to_u(v: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate v (ny+1) and w (nz+1) to u grid (nz, ny, nx+1)."""
    # v: average in y, then pad x to match nx+1
    v_mid = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    v_on_u = np.pad(v_mid, ((0, 0), (0, 0), (1, 0)), mode="edge")
    # w: average in z, then pad x to match nx+1
    w_mid = 0.5 * (w[:-1, :, :] + w[1:, :, :])
    w_on_u = np.pad(w_mid, ((0, 0), (0, 0), (1, 0)), mode="edge")
    return v_on_u, w_on_u


def _interp_to_v(u: np.ndarray, w: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate u (nx+1) and w (nz+1) to v grid (nz, ny+1, nx)."""
    u_mid = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
    u_on_v = np.pad(u_mid, ((0, 0), (1, 0), (0, 0)), mode="edge")
    w_mid = 0.5 * (w[:-1, :, :] + w[1:, :, :])
    w_on_v = np.pad(w_mid, ((0, 0), (1, 0), (0, 0)), mode="edge")
    return u_on_v, w_on_v


def _interp_to_w(u: np.ndarray, v: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate u (nx+1) and v (ny+1) to w grid (nz+1, ny, nx)."""
    u_mid = 0.5 * (u[:, :, :-1] + u[:, :, 1:])
    u_on_w = np.pad(u_mid, ((1, 0), (0, 0), (0, 0)), mode="edge")
    v_mid = 0.5 * (v[:, :-1, :] + v[:, 1:, :])
    v_on_w = np.pad(v_mid, ((1, 0), (0, 0), (0, 0)), mode="edge")
    return u_on_w, v_on_w


def advect_velocity_staggered(u: np.ndarray, v: np.ndarray, w: np.ndarray, grid: Grid) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute advection tendencies for staggered velocities using donor-cell upwind.

    Returns (du_dt, dv_dt, dw_dt) with same shapes as u, v, w.
    Ghosts are expected to be set; derivatives use periodic roll on ghosted arrays.
    """
    dx, dy, dz = grid.dx, grid.dy, grid.dz

    # u-component advection
    v_on_u, w_on_u = _interp_to_u(v, w)
    du_dx = _upwind_derivative(u, u, dx, axis=2)
    du_dy = _upwind_derivative(u, v_on_u, dy, axis=1)
    du_dz = _upwind_derivative(u, w_on_u, dz, axis=0)
    du_dt = -(u * du_dx + v_on_u * du_dy + w_on_u * du_dz)

    # v-component advection
    u_on_v, w_on_v = _interp_to_v(u, w)
    dv_dx = _upwind_derivative(v, u_on_v, dx, axis=2)
    dv_dy = _upwind_derivative(v, v, dy, axis=1)
    dv_dz = _upwind_derivative(v, w_on_v, dz, axis=0)
    dv_dt = -(u_on_v * dv_dx + v * dv_dy + w_on_v * dv_dz)

    # w-component advection
    u_on_w, v_on_w = _interp_to_w(u, v)
    dw_dx = _upwind_derivative(w, u_on_w, dx, axis=2)
    dw_dy = _upwind_derivative(w, v_on_w, dy, axis=1)
    dw_dz = _upwind_derivative(w, w, dz, axis=0)
    dw_dt = -(u_on_w * dw_dx + v_on_w * dw_dy + w * dw_dz)

    return du_dt, dv_dt, dw_dt
