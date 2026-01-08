"""
Grid representation for uniform Cartesian meshes.
Supports collocated or staggered layouts and basic geometry helpers.
"""

from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class Grid:
    nx: int
    ny: int
    nz: int = 1
    dx: float = 1.0
    dy: float = 1.0
    dz: float = 1.0
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    staggered: bool = True
    ghost_cells: int = 0

    def __post_init__(self):
        if self.nx < 1 or self.ny < 1 or self.nz < 1:
            raise ValueError("Grid dimensions must be >= 1")
        if self.dx <= 0 or self.dy <= 0 or self.dz <= 0:
            raise ValueError("Grid spacings must be > 0")
        # Normalize origin to length 3
        if len(self.origin) != 3:
            raise ValueError("origin must be a 3-tuple")
        self.origin = tuple(float(o) for o in self.origin)

    # Shapes for primary fields
    @property
    def pressure_shape(self) -> Tuple[int, int, int]:
        return (self.nz, self.ny, self.nx)

    @property
    def velocity_shapes(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
        """Return shapes for (u, v, w) based on layout and staggering.
        Layout convention: arrays indexed as [z, y, x] with x fastest.
        """
        if self.staggered:
            u_shape = (self.nz, self.ny, self.nx + 1)  # faces normal to x
            v_shape = (self.nz, self.ny + 1, self.nx)  # faces normal to y
            w_shape = (self.nz + 1, self.ny, self.nx)  # faces normal to z
        else:
            u_shape = v_shape = w_shape = (self.nz, self.ny, self.nx)
        return u_shape, v_shape, w_shape

    @property
    def pressure_shape_with_ghosts(self) -> Tuple[int, int, int]:
        g = self.ghost_cells
        return (self.nz + 2 * g, self.ny + 2 * g, self.nx + 2 * g)

    @property
    def velocity_shapes_with_ghosts(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]:
        g = self.ghost_cells
        if self.staggered:
            u_shape = (self.nz + 2 * g, self.ny + 2 * g, self.nx + 1 + 2 * g)
            v_shape = (self.nz + 2 * g, self.ny + 1 + 2 * g, self.nx + 2 * g)
            w_shape = (self.nz + 1 + 2 * g, self.ny + 2 * g, self.nx + 2 * g)
        else:
            u_shape = v_shape = w_shape = (self.nz + 2 * g, self.ny + 2 * g, self.nx + 2 * g)
        return u_shape, v_shape, w_shape

    # Coordinate helpers (1D arrays of cell-center coordinates)
    def cell_center_coords(self):
        ox, oy, oz = self.origin
        x = ox + self.dx * (0.5 + np.arange(self.nx))
        y = oy + self.dy * (0.5 + np.arange(self.ny))
        z = oz + self.dz * (0.5 + np.arange(self.nz))
        return x, y, z

    def face_coords(self):
        """Return 1D arrays for face locations along each axis (useful for staggered)."""
        ox, oy, oz = self.origin
        x_faces = ox + self.dx * np.arange(self.nx + 1)
        y_faces = oy + self.dy * np.arange(self.ny + 1)
        z_faces = oz + self.dz * np.arange(self.nz + 1)
        return x_faces, y_faces, z_faces

    def num_cells(self) -> int:
        return self.nx * self.ny * self.nz

    def cell_volume(self) -> float:
        return self.dx * self.dy * self.dz

    def bounds(self) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
        """Return ((x0, x1), (y0, y1), (z0, z1)) for the physical domain (cell-centered)."""
        x = self.cell_center_coords()[0]
        y = self.cell_center_coords()[1]
        z = self.cell_center_coords()[2]
        return (x[0] - 0.5 * self.dx, x[-1] + 0.5 * self.dx), \
               (y[0] - 0.5 * self.dy, y[-1] + 0.5 * self.dy), \
               (z[0] - 0.5 * self.dz, z[-1] + 0.5 * self.dz)
