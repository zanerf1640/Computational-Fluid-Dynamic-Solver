"""
This file contains utility functions for managing simulation run directories
and saving metadata for a CFD solver project.

Functions:
    - ensure_run_dir(base_dir): Creates a timestamped run directory with subdirectories.
    - write_metadata(run_dir, grid, params): Saves simulation configuration to a JSON file.
"""

import os
import json
import sys
import csv
import numpy as np
from datetime import datetime




def ensure_run_dir(base_dir):
    """
    Generates a folder with current timestamp
    Creates subdirectories fields, probes, logs, metadata
    Returns the absolute path to the created run directory
    Handle the case where the directory already exists
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base_dir, f"run_{timestamp}")
    
    # Ensure unique directory name
    counter = 1
    unique_run_dir = run_dir
    while os.path.exists(unique_run_dir):
        unique_run_dir = f"{run_dir}_{counter}"
        counter += 1
    
    # Create the main run directory
    os.makedirs(unique_run_dir)
    
    # Create subdirectories
    subdirs = ['fields', 'probes', 'logs', 'metadata']
    for subdir in subdirs:
        os.makedirs(os.path.join(unique_run_dir, subdir))
    
    return os.path.abspath(unique_run_dir)


def write_metadata(run_dir, grid, params):
    """
    Save simulation configuration to a human-readable file for reproducibility
    Extracts grid properties 
    Combine with params dict into a single metadata structure
    Write to run_dir/metadata/config.json
    Include timestamp, Python version, NumPy for full reproducibility
    """
    
    # Build grid metadata - handle 2D vs 3D
    grid_data = {
        "nx": grid.nx,
        "ny": grid.ny,
        "dx": grid.dx,
        "dy": grid.dy
    }
    
    # Add 3D parameters if they exist
    if hasattr(grid, 'nz') and grid.nz is not None:
        grid_data["nz"] = grid.nz
        grid_data["dz"] = grid.dz
    
    # Add optional grid parameters
    for attr in ['origin', 'periodic', 'ghost_cells']:
        if hasattr(grid, attr):
            grid_data[attr] = getattr(grid, attr)
    
    # Build solver metadata with optional parameters
    solver_data = {
        "dt": getattr(params, 'dt', None),
        "cfl_target": getattr(params, 'cfl_target', None),
        "max_steps": getattr(params, 'max_steps', None)
    }
    
    for attr in ['output_interval', 'probe_interval', 'tolerance', 'max_iterations', 'relaxation_factor']:
        if hasattr(params, attr):
            solver_data[attr] = getattr(params, attr)
    
    # Build physics metadata with optional parameters
    physics_data = {
        "Re": getattr(params, 'Re', None),
        "viscosity": getattr(params, 'viscosity', None)
    }
    
    for attr in ['density', 'body_force', 'turbulence_model', 'turbulence_params', 
                 'boundary_conditions', 'initial_conditions', 'gravity']:
        if hasattr(params, attr):
            physics_data[attr] = getattr(params, attr)
    
    # Add thermal parameters only if thermal effects are enabled
    if hasattr(params, 'thermal_effects') and params.thermal_effects:
        thermal_attrs = ['thermal_conductivity', 'specific_heat', 'thermal_expansion_coefficient',
                        'temperature_initial', 'temperature_boundary_conditions']
        for attr in thermal_attrs:
            if hasattr(params, attr):
                physics_data[attr] = getattr(params, attr)
    
    # Build schemes metadata - get actual scheme names from params
    schemes_data = {
        "advection": getattr(params, 'advection_scheme', 'upwind'),
        "pressure_solver": getattr(params, 'pressure_solver_type', 'jacobi'),
        "time_integration": getattr(params, 'time_integration_scheme', 'euler')
    }
    
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "grid": grid_data,
        "solver": solver_data,
        "physics": physics_data,
        "schemes": schemes_data
    }

    # Add Python and NumPy versions
    metadata["environment"] = {
        "python_version": sys.version,
        "numpy_version": np.__version__
    }

    # Write metadata to JSON file
    metadata_path = os.path.join(run_dir, 'metadata', 'config.json')
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=4, default=_numpy_to_python)
    
    return metadata_path


def write_fields(run_dir, step, grid, u, v, w, p, scalars=None, fmt="vtk"):
    """
    This function generates a filename with zero-padded step number,
    chooses an output format based on fmt parameters,
    writes field data in chosen format, and
    Handles different grid types (collocated vs staggered)
    """
    # Generate the filename
    filename = _pad_step_number(step)
    # For numpy archive we prefer .npz to avoid double extensions
    ext = 'npz' if fmt == 'npy' else fmt
    filepath = os.path.join(run_dir, 'fields', f'{filename}.{ext}')

    # Prepare data for output
    data = {
        "u": u,
        "v": v,
        "w": w,
        "p": p,
        "scalars": scalars or {}
    }

    if hasattr(grid, 'staggered') and grid.staggered:
        u, v, w = _interpolate_to_centers(u, v, w, grid)
        data["u"] = u
        data["v"] = v
        data["w"] = w
    
    if fmt == "vtk":
        _write_vtk(filepath, grid, data)
    elif fmt == "csv":
        _write_csv(filepath, grid, data)
    elif fmt == "npy":
        _write_npy(filepath, data)
    else:
        raise ValueError(f"Unsupported format: {fmt}")








# Function to convert NumPy types to native Python types (handles nested structures)
def _numpy_to_python(obj):
    """Recursively convert NumPy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: _numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_numpy_to_python(item) for item in obj]
    else:
        return obj

# Helper function to generate zero-padded step number strings
def _pad_step_number(step, width=8):
    return str(step).zfill(width)

# Placeholder function for interpolating staggered grid data to cell centers
def _interpolate_to_centers(u, v, w, grid):
    """
    Interpolate staggered velocity components to cell centers.
    Inputs have ghosts; we strip them first, then interpolate to centers.
    """
    gh = grid.ghost_cells
    
    # Strip ghosts from staggered arrays
    # u: (nz+2*gh, ny+2*gh, nx+1+2*gh) => (nz, ny, nx+1)
    # v: (nz+2*gh, ny+1+2*gh, nx+2*gh) => (nz, ny+1, nx)
    # w: (nz+1+2*gh, ny+2*gh, nx+2*gh) => (nz+1, ny, nx)
    u_no_ghost = u[gh:-gh, gh:-gh, gh:-gh]  # (nz, ny, nx+1)
    v_no_ghost = v[gh:-gh, gh:-gh, gh:-gh]  # (nz, ny+1, nx)
    w_no_ghost = w[gh:-gh, gh:-gh, gh:-gh]  # (nz+1, ny, nx)
    
    # Interpolate to cell centers (nz, ny, nx)
    # u is at x-faces, average in x to get centers
    u_centered = 0.5 * (u_no_ghost[:, :, :-1] + u_no_ghost[:, :, 1:])
    # v is at y-faces, average in y to get centers
    v_centered = 0.5 * (v_no_ghost[:, :-1, :] + v_no_ghost[:, 1:, :])
    # w is at z-faces, average in z to get centers
    w_centered = 0.5 * (w_no_ghost[:-1, :, :] + w_no_ghost[1:, :, :])
    
    return u_centered, v_centered, w_centered


def write_line_probe(run_dir, step, grid, fields, x_idx=None, y_idx=None, z_idx=None):
    """Extract a line (or point) probe and write to CSV.

    Exactly one of x_idx, y_idx, z_idx may be a slice(None) to form a line; the others must be ints.
    If all are ints, a single point is written.
    """
    # Validate selection
    selectors = {"x": x_idx, "y": y_idx, "z": z_idx}
    n_slices = sum(1 for v in selectors.values() if isinstance(v, slice))
    n_ints = sum(1 for v in selectors.values() if isinstance(v, int))
    if not (n_slices in (0, 1) and n_slices + n_ints == 3):
        raise ValueError("Provide exactly one slice(None) and two ints, or three ints for a point probe")

    nx = getattr(grid, 'nx')
    ny = getattr(grid, 'ny')
    nz = getattr(grid, 'nz', 1) or 1
    dx = getattr(grid, 'dx')
    dy = getattr(grid, 'dy')
    dz = getattr(grid, 'dz', 1.0)
    origin = getattr(grid, 'origin', (0.0, 0.0, 0.0))
    ox, oy, oz = origin if len(origin) == 3 else (0.0, 0.0, 0.0)

    x_coords = ox + dx * np.arange(nx)
    y_coords = oy + dy * np.arange(ny)
    z_coords = oz + dz * np.arange(nz)

    # Build slicing tuple
    idx_tuple = (
        slice(None) if isinstance(z_idx, slice) else z_idx,
        slice(None) if isinstance(y_idx, slice) else y_idx,
        slice(None) if isinstance(x_idx, slice) else x_idx,
    )

    # Extract coordinates for the selection
    Z = z_coords[idx_tuple[0]]
    Y = y_coords[idx_tuple[1]]
    X = x_coords[idx_tuple[2]]

    # Normalize to 1D arrays for output
    def _to_1d(arr):
        a = np.asarray(arr)
        return a.reshape(-1)

    out_rows = []
    x_flat = _to_1d(np.broadcast_to(X, np.shape(fields['p'][idx_tuple])))
    y_flat = _to_1d(np.broadcast_to(Y, np.shape(fields['p'][idx_tuple])))
    z_flat = _to_1d(np.broadcast_to(Z, np.shape(fields['p'][idx_tuple])))

    header = ["x", "y", "z"]
    data_cols = {}
    for name, arr in fields.items():
        sel = np.asarray(arr)[idx_tuple]
        data_cols[name] = _to_1d(sel)
        header.append(name)

    for i in range(len(x_flat)):
        row = [x_flat[i], y_flat[i], z_flat[i]] + [data_cols[name][i] for name in fields.keys()]
        out_rows.append(row)

    probe_dir = os.path.join(run_dir, 'probes')
    os.makedirs(probe_dir, exist_ok=True)
    filename = _pad_step_number(step)
    filepath = os.path.join(probe_dir, f"probe_{filename}.csv")
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(out_rows)
    return filepath


def write_residuals(run_dir, history):
    """Append residual/convergence metrics to logs/residuals.csv.

    history: dict with consistent keys across calls.
    """
    logs_dir = os.path.join(run_dir, 'logs')
    os.makedirs(logs_dir, exist_ok=True)
    filepath = os.path.join(logs_dir, 'residuals.csv')

    # Determine header from keys
    if isinstance(history, dict):
        records = [history]
    else:
        records = list(history)
    if not records:
        return filepath
    header = list(records[0].keys())

    file_exists = os.path.exists(filepath)
    with open(filepath, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not file_exists:
            writer.writeheader()
        for rec in records:
            writer.writerow(rec)
    return filepath

def _write_vtk(filepath, grid, data):
    """Write field data to a VTK legacy ASCII STRUCTURED_POINTS file."""
    nx = getattr(grid, 'nx')
    ny = getattr(grid, 'ny')
    nz = getattr(grid, 'nz', 1) or 1  # default to 2D slab if not provided
    dx = getattr(grid, 'dx')
    dy = getattr(grid, 'dy')
    dz = getattr(grid, 'dz', 1.0)

    origin = getattr(grid, 'origin', (0.0, 0.0, 0.0))
    ox, oy, oz = origin if len(origin) == 3 else (0.0, 0.0, 0.0)

    u = data["u"]
    v = data["v"]
    w = data["w"]
    p = data["p"]
    scalars = data.get("scalars") or {}

    # Flatten in C-order (x fastest) matching array layout [z, y, x]
    u_flat = np.asarray(u).ravel(order='C')
    v_flat = np.asarray(v).ravel(order='C')
    w_flat = np.asarray(w).ravel(order='C')
    p_flat = np.asarray(p).ravel(order='C')

    npoints = nx * ny * nz

    with open(filepath, 'w') as f:
        f.write("# vtk DataFile Version 3.0\n")
        f.write("CFD Solver Output\n")
        f.write("ASCII\n")
        f.write("DATASET STRUCTURED_POINTS\n")
        f.write(f"DIMENSIONS {nx} {ny} {nz}\n")
        f.write(f"ORIGIN {ox} {oy} {oz}\n")
        f.write(f"SPACING {dx} {dy} {dz}\n")
        f.write(f"POINT_DATA {npoints}\n")

        # Velocity vector field
        f.write("VECTORS velocity float\n")
        for i in range(npoints):
            f.write(f"{u_flat[i]} {v_flat[i]} {w_flat[i]}\n")

        # Pressure scalar field
        f.write("SCALARS pressure float 1\n")
        f.write("LOOKUP_TABLE default\n")
        for val in p_flat:
            f.write(f"{val}\n")

        # Additional scalar fields
        for name, arr in scalars.items():
            arr_flat = np.asarray(arr).ravel(order='C')
            if arr_flat.size != npoints:
                raise ValueError(f"Scalar field '{name}' size {arr_flat.size} does not match grid points {npoints}")
            f.write(f"SCALARS {name} float 1\n")
            f.write("LOOKUP_TABLE default\n")
            for val in arr_flat:
                f.write(f"{val}\n")


def _write_csv(filepath, grid, data):
    """Write field data to CSV (small grids/testing)."""
    nx = getattr(grid, 'nx')
    ny = getattr(grid, 'ny')
    nz = getattr(grid, 'nz', 1) or 1
    dx = getattr(grid, 'dx')
    dy = getattr(grid, 'dy')
    dz = getattr(grid, 'dz', 1.0)

    origin = getattr(grid, 'origin', (0.0, 0.0, 0.0))
    ox, oy, oz = origin if len(origin) == 3 else (0.0, 0.0, 0.0)

    x = ox + dx * np.arange(nx)
    y = oy + dy * np.arange(ny)
    z = oz + dz * np.arange(nz)
    zz, yy, xx = np.meshgrid(z, y, x, indexing='ij')

    u = np.asarray(data["u"]).ravel(order='C')
    v = np.asarray(data["v"]).ravel(order='C')
    w = np.asarray(data["w"]).ravel(order='C')
    p = np.asarray(data["p"]).ravel(order='C')

    scalars = data.get("scalars") or {}
    scalar_items = list(scalars.items())

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ["x", "y", "z", "u", "v", "w", "p"] + [name for name, _ in scalar_items]
        writer.writerow(header)
        npoints = nx * ny * nz
        for i in range(npoints):
            row = [xx.ravel(order='C')[i], yy.ravel(order='C')[i], zz.ravel(order='C')[i],
                   u[i], v[i], w[i], p[i]]
            for _, arr in scalar_items:
                arr_flat = np.asarray(arr).ravel(order='C')
                if arr_flat.size != npoints:
                    raise ValueError(f"Scalar field size {arr_flat.size} does not match grid points {npoints}")
                row.append(arr_flat[i])
            writer.writerow(row)


def _write_npy(filepath, data):
    """Write field data to a NumPy .npz archive."""
    arrays = {"u": data["u"], "v": data["v"], "w": data["w"], "p": data["p"]}
    for name, arr in (data.get("scalars") or {}).items():
        arrays[name] = arr
    np.savez(filepath, **arrays)