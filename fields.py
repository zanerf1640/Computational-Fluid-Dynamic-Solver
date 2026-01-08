"""
Field allocation and simple initializers for CFD solver arrays.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Callable, Tuple
import numpy as np
from grid import Grid


@dataclass
class FieldSet:
	u: np.ndarray
	v: np.ndarray
	w: np.ndarray
	p: np.ndarray
	scalars: Dict[str, np.ndarray] = field(default_factory=dict)


def allocate_fields(
	grid: Grid,
	with_scalars: Optional[Dict[str, float]] = None,
	dtype=float,
	include_ghosts: bool = True,
) -> FieldSet:
	"""Allocate velocity, pressure, and optional scalar fields.

	with_scalars: dict mapping name -> initial value (default 0.0 if None).
	include_ghosts: use ghost-aware shapes when True.
	"""
	if include_ghosts:
		p_shape = grid.pressure_shape_with_ghosts
		u_shape, v_shape, w_shape = grid.velocity_shapes_with_ghosts
	else:
		p_shape = grid.pressure_shape
		u_shape, v_shape, w_shape = grid.velocity_shapes

	u = np.zeros(u_shape, dtype=dtype)
	v = np.zeros(v_shape, dtype=dtype)
	w = np.zeros(w_shape, dtype=dtype)
	p = np.zeros(p_shape, dtype=dtype)

	scalars = {}
	if with_scalars:
		for name, init_val in with_scalars.items():
			scalars[name] = np.full(p_shape, init_val if init_val is not None else 0.0, dtype=dtype)

	return FieldSet(u=u, v=v, w=w, p=p, scalars=scalars)


def zero_fields(fields: FieldSet):
	fields.u.fill(0.0)
	fields.v.fill(0.0)
	fields.w.fill(0.0)
	fields.p.fill(0.0)
	for arr in fields.scalars.values():
		arr.fill(0.0)


def set_uniform_velocity(fields: FieldSet, values: Tuple[float, float, float]):
	ux, vy, wz = values
	fields.u.fill(ux)
	fields.v.fill(vy)
	fields.w.fill(wz)


def set_uniform_pressure(fields: FieldSet, value: float):
	fields.p.fill(value)


def set_scalar(fields: FieldSet, name: str, value: float):
	if name not in fields.scalars:
		raise KeyError(f"Scalar '{name}' not allocated")
	fields.scalars[name].fill(value)


def clone_fields(fields: FieldSet) -> FieldSet:
	return FieldSet(
		u=np.copy(fields.u),
		v=np.copy(fields.v),
		w=np.copy(fields.w),
		p=np.copy(fields.p),
		scalars={k: np.copy(v) for k, v in fields.scalars.items()},
	)


def apply_initial_velocity(fields: FieldSet, fn: Callable[[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]], grid: Grid):
	"""Apply an initializer function over cell-centered coordinates.

	fn should accept (X, Y, Z) meshgrids and return (u0, v0, w0) arrays broadcastable to p shape.
	"""
	x, y, z = grid.cell_center_coords()
	Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
	u0, v0, w0 = fn(X, Y, Z)
	fields.u[...] = u0
	fields.v[...] = v0
	fields.w[...] = w0


def apply_initial_pressure(fields: FieldSet, fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray], grid: Grid):
	x, y, z = grid.cell_center_coords()
	Z, Y, X = np.meshgrid(z, y, x, indexing='ij')
	p0 = fn(X, Y, Z)
	fields.p[...] = p0

