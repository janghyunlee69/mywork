"""
Synthetic LiDAR data generator for fillet weld detection testing.

Generates point clouds simulating a T-joint or lap-joint with a fillet weld bead.
"""

import numpy as np
import open3d as o3d


def generate_fillet_weld_scene(
    plate_length: float = 1.0,
    plate_width: float = 0.5,
    weld_length: float = 0.8,
    weld_radius: float = 0.008,
    noise_std: float = 0.0005,
    point_density: int = 5000,
    num_frames: int = 10,
    sensor_standoff: float = 0.15,
) -> list[o3d.geometry.PointCloud]:
    """
    Generate synthetic LiDAR scans of a T-joint fillet weld scene.

    The scene consists of:
      - A horizontal base plate (XZ plane at y=0)
      - A vertical web plate (XY plane at z=0)
      - A fillet weld bead (cylindrical arc) at their junction

    Args:
        plate_length:    Length of plates along X axis (m)
        plate_width:     Width of plates (m)
        weld_length:     Length of weld along X axis (m)
        weld_radius:     Radius of the fillet weld bead cross-section (m)
        noise_std:       Gaussian noise std dev (m)
        point_density:   Total points per full scene
        num_frames:      Number of LiDAR scan frames along the weld
        sensor_standoff: Distance from sensor to weld (m)

    Returns:
        List of Open3D PointCloud objects (one per frame).
    """
    rng = np.random.default_rng(42)

    x_start = (plate_length - weld_length) / 2.0
    x_end = x_start + weld_length

    frames: list[o3d.geometry.PointCloud] = []

    # Sensor moves along X from x_start to x_end, looking down-and-inward
    x_positions = np.linspace(x_start, x_end, num_frames)

    for frame_idx, sensor_x in enumerate(x_positions):
        # Local scan window: ±(weld_length / num_frames) around sensor_x
        half_win = weld_length / num_frames * 1.5
        x_lo = max(x_start, sensor_x - half_win)
        x_hi = min(x_end, sensor_x + half_win)

        pts_list: list[np.ndarray] = []

        # --- Base plate (horizontal, z=0, y in [-plate_width, 0]) ---
        n_base = point_density // 3
        x_b = rng.uniform(x_lo, x_hi, n_base)
        y_b = rng.uniform(-plate_width, -weld_radius * 0.9, n_base)
        z_b = np.zeros(n_base)
        pts_list.append(np.stack([x_b, y_b, z_b], axis=1))

        # --- Web plate (vertical, y=0, z in [0, plate_width]) ---
        n_web = point_density // 3
        x_w = rng.uniform(x_lo, x_hi, n_web)
        y_w = np.zeros(n_web)
        z_w = rng.uniform(weld_radius * 0.9, plate_width, n_web)
        pts_list.append(np.stack([x_w, y_w, z_w], axis=1))

        # --- Fillet weld bead (quarter-circle cross-section) ---
        # Center of curvature sits at (x, -weld_radius, weld_radius)
        n_weld = point_density // 3
        x_wld = rng.uniform(x_lo, x_hi, n_weld)
        # Angle sweeps from 0 (touching base) to pi/2 (touching web)
        theta = rng.uniform(0.0, np.pi / 2.0, n_weld)
        y_wld = -weld_radius + weld_radius * np.cos(theta)   # in [-weld_r, 0]
        z_wld = weld_radius - weld_radius * np.sin(theta)    # in [0, weld_r]
        pts_list.append(np.stack([x_wld, y_wld, z_wld], axis=1))

        pts = np.vstack(pts_list)

        # Add sensor Gaussian noise
        pts += rng.normal(0, noise_std, pts.shape)

        # Simulate sensor FOV: only keep points visible from sensor position
        # Sensor is at (sensor_x, -sensor_standoff, sensor_standoff), looking toward origin
        sensor_pos = np.array([sensor_x, -sensor_standoff, sensor_standoff])
        dirs = pts - sensor_pos
        norms = np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
        dirs_unit = dirs / norms

        # Keep points within a ±40° cone
        fwd = np.array([0.0, sensor_standoff, -sensor_standoff])
        fwd /= np.linalg.norm(fwd)
        cos_angle = dirs_unit @ fwd
        visible = cos_angle > np.cos(np.radians(40))
        pts = pts[visible]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts)
        frames.append(pcd)

    return frames


def load_or_generate(pcd_path: str | None, **kwargs) -> list[o3d.geometry.PointCloud]:
    """
    Load PCD/PLY files from disk, or generate synthetic data if path is None.

    For real data, `pcd_path` can be:
      - A glob pattern:  "scans/frame_*.pcd"
      - A single file:   "scan.pcd"  (treated as one frame)

    Args:
        pcd_path: Path or glob pattern to real LiDAR files, or None for synthetic.
        **kwargs: Passed to generate_fillet_weld_scene() if synthetic.

    Returns:
        List of Open3D PointCloud objects.
    """
    if pcd_path is None:
        print("[DataGen] No path provided – using synthetic fillet weld data.")
        return generate_fillet_weld_scene(**kwargs)

    import glob
    import os

    paths = sorted(glob.glob(pcd_path))
    if not paths:
        raise FileNotFoundError(f"No files matched pattern: {pcd_path}")

    frames = []
    for p in paths:
        ext = os.path.splitext(p)[1].lower()
        if ext in (".pcd", ".ply", ".pts", ".xyz"):
            pcd = o3d.io.read_point_cloud(p)
            if len(pcd.points) == 0:
                print(f"[DataGen] Warning: {p} is empty, skipping.")
                continue
            frames.append(pcd)
            print(f"[DataGen] Loaded {p}: {len(pcd.points)} points")
        else:
            print(f"[DataGen] Unsupported format {ext}, skipping {p}")

    if not frames:
        raise ValueError("No valid point clouds loaded.")

    return frames
