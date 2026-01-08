"""
Boundary condition helpers for filling ghost cells on a uniform Cartesian grid.
Assumes array layout [z, y, x] with x fastest. Supports collocated and staggered
layouts; ghost cells must be allocated in fields/allocations.
"""

from typing import Dict, Literal, Optional
import numpy as np

from grid import Grid
from fields import FieldSet

BCType = Literal["periodic", "dirichlet", "neumann", "noslip", "inflow", "outflow"]


def apply_bc(fields: FieldSet, grid: Grid, bc_config: Dict[str, Dict[str, Dict]]):
    """Apply boundary conditions to velocity and pressure ghost cells.

    bc_config expected structure:
    {
      "velocity": {
        "x-": {"type": "noslip" or "dirichlet" or "periodic" or "neumann", "value": ...},
        "x+": {...},
        ...
      },
      "pressure": {
        "x-": {"type": "neumann" or ...},
        ...
      }
    }
    """
    pressure_config = bc_config.get("pressure", {})
    velocity_config = bc_config.get("velocity", {})
    
    apply_pressure_bc(fields.p, grid, pressure_config)
    apply_velocity_bc(fields.u, fields.v, fields.w, grid, velocity_config)


def apply_pressure_bc(p: np.ndarray, grid: Grid, bc_config: Dict[str, Dict[str, Dict]]):
    g = grid.ghost_cells
    if g == 0:
        return
    # Helper to copy interior for Neumann-like zero-gradient
    def copy_interior(face):
        if face == "x-":
            p[..., 0:g] = p[..., g:g+1]
        elif face == "x+":
            p[..., -g:] = p[..., -g-1:-g]
        elif face == "y-":
            p[:, 0:g, :] = p[:, g:g+1, :]
        elif face == "y+":
            p[:, -g:, :] = p[:, -g-1:-g, :]
        elif face == "z-":
            p[0:g, ...] = p[g:g+1, ...]
        elif face == "z+":
            p[-g:, ...] = p[-g-1:-g, ...]

    faces = ("x-", "x+", "y-", "y+", "z-", "z+")
    for face in faces:
        cfg = bc_config.get(face, {"type": "neumann"})
        btype = cfg.get("type", "neumann")
        if btype == "periodic":
            if face == "x-":
                p[..., 0:g] = p[..., -2*g:-g]
            elif face == "x+":
                p[..., -g:] = p[..., g:2*g]
            elif face == "y-":
                p[:, 0:g, :] = p[:, -2*g:-g, :]
            elif face == "y+":
                p[:, -g:, :] = p[:, g:2*g, :]
            elif face == "z-":
                p[0:g, ...] = p[-2*g:-g, ...]
            elif face == "z+":
                p[-g:, ...] = p[g:2*g, ...]
        elif btype == "dirichlet":
            val = cfg.get("value", 0.0)
            if face == "x-":
                p[..., 0:g] = val
            elif face == "x+":
                p[..., -g:] = val
            elif face == "y-":
                p[:, 0:g, :] = val
            elif face == "y+":
                p[:, -g:, :] = val
            elif face == "z-":
                p[0:g, ...] = val
            elif face == "z+":
                p[-g:, ...] = val
        else:  # neumann or default
            copy_interior(face)


def apply_velocity_bc(u: np.ndarray, v: np.ndarray, w: np.ndarray, grid: Grid, bc_config: Dict[str, Dict[str, Dict]]):
    g = grid.ghost_cells
    if g == 0:
        return

    faces = ("x-", "x+", "y-", "y+", "z-", "z+")
    for face in faces:
        cfg = bc_config.get(face, {"type": "noslip"})
        btype = cfg.get("type", "noslip")

        if btype == "periodic":
            _velocity_periodic(u, v, w, g, face)
        elif btype in ("noslip", "dirichlet"):
            val = cfg.get("value", 0.0)
            _velocity_dirichlet(u, v, w, g, face, val, grid.staggered)
        elif btype in ("outflow", "neumann"):
            _velocity_neumann(u, v, w, g, face)
        elif btype == "inflow":
            val = cfg.get("value", (0.0, 0.0, 0.0))
            _velocity_inflow(u, v, w, g, face, val, grid.staggered)
        else:
            raise ValueError(f"Unknown BC type: {btype}")


def _velocity_periodic(u, v, w, g, face):
    if face == "x-":
        u[..., 0:g] = u[..., -2*g:-g]
        v[..., 0:g] = v[..., -2*g:-g]
        w[..., 0:g] = w[..., -2*g:-g]
    elif face == "x+":
        u[..., -g:] = u[..., g:2*g]
        v[..., -g:] = v[..., g:2*g]
        w[..., -g:] = w[..., g:2*g]
    elif face == "y-":
        u[:, 0:g, :] = u[:, -2*g:-g, :]
        v[:, 0:g, :] = v[:, -2*g:-g, :]
        w[:, 0:g, :] = w[:, -2*g:-g, :]
    elif face == "y+":
        u[:, -g:, :] = u[:, g:2*g, :]
        v[:, -g:, :] = v[:, g:2*g, :]
        w[:, -g:, :] = w[:, g:2*g, :]
    elif face == "z-":
        u[0:g, ...] = u[-2*g:-g, ...]
        v[0:g, ...] = v[-2*g:-g, ...]
        w[0:g, ...] = w[-2*g:-g, ...]
    elif face == "z+":
        u[-g:, ...] = u[g:2*g, ...]
        v[-g:, ...] = v[g:2*g, ...]
        w[-g:, ...] = w[g:2*g, ...]


def _velocity_dirichlet(u, v, w, g, face, val, staggered):
    # val can be scalar or tuple for inflow specifying components
    if isinstance(val, tuple) or isinstance(val, list):
        ux, vy, wz = val
    else:
        ux = vy = wz = val

    if face == "x-":
        u[..., 0:g] = ux
        if staggered:
            u[..., g] = ux  # enforce at face adjacent to boundary
        v[..., 0:g] = vy
        w[..., 0:g] = wz
    elif face == "x+":
        u[..., -g:] = ux
        if staggered:
            u[..., -g-1] = ux
        v[..., -g:] = vy
        w[..., -g:] = wz
    elif face == "y-":
        v[:, 0:g, :] = vy
        if staggered:
            v[:, g, :] = vy
        u[:, 0:g, :] = ux
        w[:, 0:g, :] = wz
    elif face == "y+":
        v[:, -g:, :] = vy
        if staggered:
            v[:, -g-1, :] = vy
        u[:, -g:, :] = ux
        w[:, -g:, :] = wz
    elif face == "z-":
        w[0:g, ...] = wz
        if staggered:
            w[g, ...] = wz
        u[0:g, ...] = ux
        v[0:g, ...] = vy
    elif face == "z+":
        w[-g:, ...] = wz
        if staggered:
            w[-g-1, ...] = wz
        u[-g:, ...] = ux
        v[-g:, ...] = vy


def _velocity_neumann(u, v, w, g, face):
    if face == "x-":
        u[..., 0:g] = u[..., g:g+1]
        v[..., 0:g] = v[..., g:g+1]
        w[..., 0:g] = w[..., g:g+1]
    elif face == "x+":
        u[..., -g:] = u[..., -g-1:-g]
        v[..., -g:] = v[..., -g-1:-g]
        w[..., -g:] = w[..., -g-1:-g]
    elif face == "y-":
        u[:, 0:g, :] = u[:, g:g+1, :]
        v[:, 0:g, :] = v[:, g:g+1, :]
        w[:, 0:g, :] = w[:, g:g+1, :]
    elif face == "y+":
        u[:, -g:, :] = u[:, -g-1:-g, :]
        v[:, -g:, :] = v[:, -g-1:-g, :]
        w[:, -g:, :] = w[:, -g-1:-g, :]
    elif face == "z-":
        u[0:g, ...] = u[g:g+1, ...]
        v[0:g, ...] = v[g:g+1, ...]
        w[0:g, ...] = w[g:g+1, ...]
    elif face == "z+":
        u[-g:, ...] = u[-g-1:-g, ...]
        v[-g:, ...] = v[-g-1:-g, ...]
        w[-g:, ...] = w[-g-1:-g, ...]


def _velocity_inflow(u, v, w, g, face, val, staggered):
    # Inflow is Dirichlet for velocity; reuse logic
    _velocity_dirichlet(u, v, w, g, face, val, staggered)
