"""
Static 3D visualizations for the latest run:
- Mid-plane 3D surface of velocity magnitude
- 3D isosurface of velocity magnitude (full volume)
Outputs HTML files into the run folder.
"""
from __future__ import annotations
import os
import numpy as np
import plotly.graph_objects as go
from visualize_vtk import read_vtk_simple, latest_run_folder, last_vtk_in_run


def compute_mag_slices(velocity: np.ndarray):
    u = velocity[:, :, :, 0]
    v = velocity[:, :, :, 1]
    w = velocity[:, :, :, 2]
    mag = np.sqrt(u*u + v*v + w*w)
    return mag


def midplane_surface(mag: np.ndarray) -> go.Figure:
    ny, nx, nz = mag.shape
    z_mid = nz // 2
    surf = mag[:, :, z_mid]
    fig = go.Figure(data=[go.Surface(z=surf, colorscale='Viridis', cmin=0, cmax=float(np.percentile(surf, 98)))])
    fig.update_layout(
        title='Velocity Magnitude (Mid-plane Surface)',
        scene=dict(xaxis_title='X', yaxis_title='Y', zaxis_title='|u|'),
        height=700
    )
    return fig


def volume_isosurface(mag: np.ndarray) -> go.Figure:
    # Use a few isovalues around the upper range percentiles
    vmax = float(np.max(mag))
    v98 = float(np.percentile(mag, 98))
    levels = [0.3*v98, 0.6*v98, 0.9*v98]
    fig = go.Figure(data=[
        go.Isosurface(
            value=mag.flatten(),
            x=np.repeat(np.arange(mag.shape[1]), mag.shape[0]*mag.shape[2]),
            y=np.tile(np.repeat(np.arange(mag.shape[0]), mag.shape[2]), mag.shape[1]),
            z=np.tile(np.arange(mag.shape[2]), mag.shape[0]*mag.shape[1]),
            isomin=levels[0], isomax=levels[-1], surface_count=len(levels),
            caps=dict(x_show=False, y_show=False, z_show=False),
            colorscale='Plasma'
        )
    ])
    fig.update_layout(title='Velocity Magnitude Isosurface', height=700)
    return fig


def main():
    run_dir = latest_run_folder('.')
    vtk_path = last_vtk_in_run(run_dir)
    dims, vel = read_vtk_simple(vtk_path)
    if vel is None:
        raise RuntimeError('No velocity data in VTK file')

    mag = compute_mag_slices(vel)

    # Mid-plane surface
    fig_surface = midplane_surface(mag)
    out_surface = os.path.join(run_dir, 'viz_surface_midplane.html')
    fig_surface.write_html(out_surface)
    print(f'Saved: {out_surface}')

    # 3D isosurface volume
    fig_iso = volume_isosurface(mag)
    out_iso = os.path.join(run_dir, 'viz_isosurface.html')
    fig_iso.write_html(out_iso)
    print(f'Saved: {out_iso}')


if __name__ == '__main__':
    main()
