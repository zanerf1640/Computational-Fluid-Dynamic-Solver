"""
Animated 3D Water Flow Visualization
Shows velocity magnitude evolving over all timesteps with animation
"""

import os
import numpy as np
import plotly.graph_objects as go
from glob import glob

# Interpolation factor: 1 = original frames, 2 = double frames (insert 1 between each pair)
INTERP_FACTOR = 2
# Dynamic scaling to highlight subtle motion
DYNAMIC_SCALE = True
# Percentile for per-frame scaling (ignore outliers)
SCALE_PERCENTILE = 98.0
# Generate additional delta-from-initial animation
GENERATE_DELTA = True


def read_vtk_simple(filepath):
    """Simple VTK parser using structured data reading."""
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
                except:
                    break
                j += 1
            
            if len(values) >= n_values * 3:
                velocity = np.array(values[:n_values*3], dtype=np.float32).reshape((ny, nx, nz, 3))
            break
    
    return (ny, nx, nz), velocity


def create_animated_surface(run_dir, interp_factor: int = INTERP_FACTOR,
                            dynamic_scale: bool = DYNAMIC_SCALE,
                            scale_percentile: float = SCALE_PERCENTILE):
    """Create animated surface plot showing velocity magnitude evolution.

    If interp_factor > 1, insert (interp_factor-1) interpolated frames between each
    pair of timesteps to increase temporal resolution.
    """

    vtk_files = sorted(
        glob(os.path.join(run_dir, 'fields', '*.vtk')),
        key=lambda p: int(os.path.basename(p).split('.')[0])
    )
    print(f"Found {len(vtk_files)} timesteps")

    # Load magnitudes for each timestep first
    mags = []
    step_nums = []
    max_val = 0.0

    dims = None
    for vtk_file in vtk_files:
        dims, velocity = read_vtk_simple(vtk_file)
        if velocity is None:
            continue

        ny, nx, nz = dims
        z_mid = nz // 2
        u = velocity[:, :, :, 0]
        v = velocity[:, :, :, 1]
        mag = np.sqrt(u[:, :, z_mid]**2 + v[:, :, z_mid]**2)
        mags.append(mag)
        max_val = max(max_val, float(mag.max()))
        step_nums.append(int(os.path.basename(vtk_file).split('.')[0]))

    # Compute per-frame cmax if dynamic scaling
    if dynamic_scale:
        frame_cmax = [float(np.percentile(m, scale_percentile)) for m in mags]
    else:
        frame_cmax = [max_val] * len(mags)

    # Build frames including optional interpolated frames
    frames = []
    for i in range(len(mags)):
        # Original frame
        frames.append(
            go.Frame(
                data=[go.Surface(
                    z=mags[i],
                    colorscale='Viridis',
                    cmin=0,
                    cmax=frame_cmax[i],
                    colorbar=dict(title='Speed'),
                )],
                name=str(step_nums[i])
            )
        )

        # Interpolated frames between i and i+1
        if interp_factor > 1 and i < len(mags) - 1:
            for k in range(1, interp_factor):
                alpha = k / interp_factor
                mag_interp = (1.0 - alpha) * mags[i] + alpha * mags[i+1]
                cmax_interp = (1.0 - alpha) * frame_cmax[i] + alpha * frame_cmax[i+1]
                label = f"{step_nums[i]}+{k}/{interp_factor}"
                frames.append(
                    go.Frame(
                        data=[go.Surface(
                            z=mag_interp,
                            colorscale='Viridis',
                            cmin=0,
                            cmax=cmax_interp,
                            showscale=False,
                        )],
                        name=label
                    )
                )

    # Initial figure from first original frame
    mag_initial = mags[0]
    fig = go.Figure(
        data=[go.Surface(
            z=mag_initial,
            colorscale='Viridis',
            cmin=0,
            cmax=frame_cmax[0],
            colorbar=dict(title='Velocity Speed'),
        )],
        frames=frames
    )

    # Build slider steps from frame names
    steps = [
        dict(
            args=[[f.name], {
                'frame': {'duration': 0, 'redraw': True},
                'mode': 'immediate'
            }],
            method='animate',
            label=f"Step {f.name}"
        ) for f in frames
    ]

    fig.update_layout(
        title='Animated Water Flow - Velocity Magnitude (Mid-Plane)',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='Velocity Magnitude',
            aspectmode='auto'
        ),
        updatemenus=[
            dict(
                type='buttons',
                showactive=False,
                buttons=[
                    dict(
                        label='Play',
                        method='animate',
                        args=[None, {
                            'frame': {'duration': 180, 'redraw': True},
                            'fromcurrent': True,
                            'transition': {'duration': 80}
                        }]
                    ),
                    dict(
                        label='Pause',
                        method='animate',
                        args=[[None], {
                            'frame': {'duration': 0, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    )
                ]
            )
        ],
        sliders=[
            dict(
                active=0,
                steps=steps,
                transition={'duration': 0},
                x=0.1,
                len=0.9,
                y=0,
                currentvalue=dict(
                    prefix='Timestep: ',
                    visible=True,
                    xanchor='center'
                )
            )
        ],
        height=800,
        margin=dict(b=100)
    )

    return fig


def create_delta_animation(run_dir, interp_factor: int = INTERP_FACTOR,
                           dynamic_scale: bool = DYNAMIC_SCALE,
                           scale_percentile: float = SCALE_PERCENTILE):
    """Animate absolute change |mag_t - mag_0| to emphasize motion over time."""

    vtk_files = sorted(
        glob(os.path.join(run_dir, 'fields', '*.vtk')),
        key=lambda p: int(os.path.basename(p).split('.')[0])
    )
    print(f"Found {len(vtk_files)} timesteps for delta animation")

    mags = []
    step_nums = []

    dims = None
    for vtk_file in vtk_files:
        dims, velocity = read_vtk_simple(vtk_file)
        if velocity is None:
            continue
        ny, nx, nz = dims
        z_mid = nz // 2
        u = velocity[:, :, :, 0]
        v = velocity[:, :, :, 1]
        mag = np.sqrt(u[:, :, z_mid]**2 + v[:, :, z_mid]**2)
        mags.append(mag)
        step_nums.append(int(os.path.basename(vtk_file).split('.')[0]))

    base = mags[0]
    deltas = [np.abs(m - base) for m in mags]

    if dynamic_scale:
        frame_cmax = [float(np.percentile(d, scale_percentile)) for d in deltas]
    else:
        gmax = float(np.max([d.max() for d in deltas]))
        frame_cmax = [gmax] * len(deltas)

    frames = []
    for i in range(len(deltas)):
        frames.append(
            go.Frame(
                data=[go.Surface(
                    z=deltas[i],
                    colorscale='Plasma',
                    cmin=0,
                    cmax=frame_cmax[i],
                    colorbar=dict(title='|ΔSpeed|'),
                )],
                name=str(step_nums[i])
            )
        )

        if interp_factor > 1 and i < len(deltas) - 1:
            for k in range(1, interp_factor):
                alpha = k / interp_factor
                delta_interp = (1.0 - alpha) * deltas[i] + alpha * deltas[i+1]
                cmax_interp = (1.0 - alpha) * frame_cmax[i] + alpha * frame_cmax[i+1]
                label = f"{step_nums[i]}+{k}/{interp_factor}"
                frames.append(
                    go.Frame(
                        data=[go.Surface(
                            z=delta_interp,
                            colorscale='Plasma',
                            cmin=0,
                            cmax=cmax_interp,
                            showscale=False,
                        )],
                        name=label
                    )
                )

    fig = go.Figure(
        data=[go.Surface(
            z=deltas[0],
            colorscale='Plasma',
            cmin=0,
            cmax=frame_cmax[0],
            colorbar=dict(title='|ΔSpeed|'),
        )],
        frames=frames
    )

    steps = [
        dict(
            args=[[f.name], {
                'frame': {'duration': 0, 'redraw': True},
                'mode': 'immediate'
            }],
            method='animate',
            label=f"Step {f.name}"
        ) for f in frames
    ]

    fig.update_layout(
        title='Velocity Change |ΔSpeed| - Mid-Plane',
        scene=dict(
            xaxis_title='X',
            yaxis_title='Y',
            zaxis_title='|ΔSpeed|',
            aspectmode='auto'
        ),
        updatemenus=[
            dict(
                type='buttons',
                showactive=False,
                buttons=[
                    dict(
                        label='Play',
                        method='animate',
                        args=[None, {
                            'frame': {'duration': 180, 'redraw': True},
                            'fromcurrent': True,
                            'transition': {'duration': 80}
                        }]
                    ),
                    dict(
                        label='Pause',
                        method='animate',
                        args=[[None], {
                            'frame': {'duration': 0, 'redraw': True},
                            'mode': 'immediate',
                            'transition': {'duration': 0}
                        }]
                    )
                ]
            )
        ],
        sliders=[
            dict(
                active=0,
                steps=steps,
                transition={'duration': 0},
                x=0.1,
                len=0.9,
                y=0,
                currentvalue=dict(
                    prefix='Timestep: ',
                    visible=True,
                    xanchor='center'
                )
            )
        ],
        height=800,
        margin=dict(b=100)
    )

    return fig


def main():
    run_dir = max([d for d in os.listdir('.') if d.startswith('run_')], 
                  key=lambda x: os.path.getctime(os.path.join('.', x)))
    
    print(f"Using run directory: {run_dir}")
    
    print("\nGenerating animated surface plot (dynamic scaling)...")
    fig_surface = create_animated_surface(run_dir,
                                          interp_factor=INTERP_FACTOR,
                                          dynamic_scale=DYNAMIC_SCALE,
                                          scale_percentile=SCALE_PERCENTILE)
    out_name = f"animation_surface_x{INTERP_FACTOR}.html" if INTERP_FACTOR > 1 else "animation_surface.html"
    if DYNAMIC_SCALE:
        out_name = out_name.replace('.html', '_dynamic.html')
    fig_surface.write_html(os.path.join(run_dir, out_name))
    print(f"Saved: {out_name}")

    if GENERATE_DELTA:
        print("\nGenerating delta-from-initial animation...")
        fig_delta = create_delta_animation(run_dir,
                                           interp_factor=INTERP_FACTOR,
                                           dynamic_scale=DYNAMIC_SCALE,
                                           scale_percentile=SCALE_PERCENTILE)
        out_delta = f"animation_delta_x{INTERP_FACTOR}.html" if INTERP_FACTOR > 1 else "animation_delta.html"
        if DYNAMIC_SCALE:
            out_delta = out_delta.replace('.html', '_dynamic.html')
        fig_delta.write_html(os.path.join(run_dir, out_delta))
        print(f"Saved: {out_delta}")
    
    print("\n" + "="*60)
    print("Animations created! Open the new HTML files in your browser:")
    print(" - Surface (dynamic): animation_surface_x2_dynamic.html")
    if GENERATE_DELTA:
        print(" - Delta from initial: animation_delta_x2_dynamic.html")
    print("Use Play/slider to observe motion more clearly.")
    print("="*60)


if __name__ == '__main__':
    main()
