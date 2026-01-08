"""
VTK utilities for CFD_Solver visualizations.
Reads legacy ASCII VTK with DIMENSIONS / VECTORS velocity.
"""
from __future__ import annotations
import os
from typing import Tuple, Optional
import numpy as np


def read_vtk_simple(filepath: str) -> Tuple[Tuple[int, int, int], Optional[np.ndarray]]:
    """Parse a simple legacy ASCII VTK file and return ((ny, nx, nz), velocity[ny,nx,nz,3])."""
    with open(filepath, 'r', encoding='latin1') as f:
        lines = f.readlines()

    nx = ny = nz = 1
    for line in lines:
        if line.startswith('DIMENSIONS'):
            parts = line.split()
            nx, ny, nz = int(parts[1]), int(parts[2]), int(parts[3])
            break

    velocity = None
    for i, line in enumerate(lines):
        if 'velocity' in line.lower() and 'VECTORS' in line:
            data_start = i + 1
            n_values = nx * ny * nz
            values = []
            j = data_start
            while len(values) < n_values * 3 and j < len(lines):
                parts = lines[j].split()
                try:
                    values.extend([float(x) for x in parts])
                except Exception:
                    break
                j += 1
            if len(values) >= n_values * 3:
                arr = np.array(values[:n_values*3], dtype=np.float32)
                velocity = arr.reshape((ny, nx, nz, 3))
            break

    return (ny, nx, nz), velocity


def latest_run_folder(root: str = '.') -> str:
    runs = [d for d in os.listdir(root) if d.startswith('run_') and os.path.isdir(os.path.join(root, d))]
    if not runs:
        raise FileNotFoundError('No run_* folders found')
    runs.sort(key=lambda d: os.path.getctime(os.path.join(root, d)))
    return runs[-1]


def last_vtk_in_run(run_dir: str) -> str:
    from glob import glob
    files = glob(os.path.join(run_dir, 'fields', '*.vtk'))
    if not files:
        raise FileNotFoundError(f'No VTK files in {run_dir}/fields')
    files.sort(key=lambda p: int(os.path.basename(p).split('.')[0]))
    return files[-1]
