"""
Combined visualization launcher: builds a simple HTML page with iframes to
view multiple static outputs from the latest run.
"""
from __future__ import annotations
import os
from visualize_vtk import latest_run_folder

# Use double braces for CSS to avoid str.format parsing
HTML_TEMPLATE = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>3D CFD Visualizations</title>
  <style>
    body {{ font-family: system-ui, Arial, sans-serif; margin: 0; padding: 16px; }}
    h1 {{ margin: 0 0 12px 0; font-size: 20px; }}
    .grid {{ display: grid; grid-template-columns: 1fr; gap: 16px; }}
    iframe {{ width: 100%; height: 720px; border: 1px solid #ddd; border-radius: 8px; }}
    .card {{ padding: 4px; border: 1px solid #eee; border-radius: 8px; }}
    .title {{ font-weight: 600; margin: 8px 4px; }}
  </style>
</head>
<body>
  <h1>3D CFD Visualizations - Latest Run</h1>
  <div class="grid">
    <div class="card">
      <div class="title">Mid-plane Surface (Velocity Magnitude)</div>
      <iframe src="{surf}"></iframe>
    </div>
    <div class="card">
      <div class="title">3D Isosurface (Velocity Magnitude)</div>
      <iframe src="{iso}"></iframe>
    </div>
  </div>
</body>
</html>
"""


def main():
    run_dir = latest_run_folder('.')
    surf = os.path.join(run_dir, 'viz_surface_midplane.html').replace('\\', '/')
    iso = os.path.join(run_dir, 'viz_isosurface.html').replace('\\', '/')

    out = os.path.join(run_dir, 'visualization_3d_combined.html')
    with open(out, 'w', encoding='utf-8') as f:
        f.write(HTML_TEMPLATE.format(surf=surf, iso=iso))
    print(f'Saved: {out}')


if __name__ == '__main__':
    main()
