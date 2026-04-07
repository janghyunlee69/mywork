"""
Visualization utilities for fillet weld path detection results.

Provides both:
  - Interactive 3-D viewer using Open3D (open3d_visualize)
  - Static matplotlib plots for reports / headless environments (plot_results)
"""

from __future__ import annotations

import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3-D projection)

from weld_detector import WeldPath, PlaneModel


# ---------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------

_PLANE_A_COLOR    = np.array([0.7, 0.7, 0.7])   # light grey  – base plate
_PLANE_B_COLOR    = np.array([0.5, 0.6, 0.8])   # steel blue  – web plate
_WELD_RAW_COLOR   = np.array([1.0, 0.6, 0.1])   # orange      – raw weld candidates
_WELD_PATH_COLOR  = np.array([1.0, 0.1, 0.1])   # red         – fitted weld path
_BACKGROUND_COLOR = np.array([0.1, 0.1, 0.1])   # dark grey


def _make_plane_mesh(
    model: PlaneModel,
    pts: np.ndarray,
    color: np.ndarray,
    margin: float = 0.02,
) -> o3d.geometry.TriangleMesh:
    """Create a thin rectangular mesh representing a plane patch."""
    if len(pts) == 0:
        return o3d.geometry.TriangleMesh()

    # Project inlier points onto the plane to get bounding box
    center = pts.mean(axis=0)
    n = model.normal
    _, _, Vt = np.linalg.svd(pts - center, full_matrices=True)
    u1 = Vt[1]   # first in-plane direction
    u2 = Vt[2]   # second in-plane direction

    p1 = (pts - center) @ u1
    p2 = (pts - center) @ u2
    corners_2d = np.array([
        [p1.min() - margin, p2.min() - margin],
        [p1.max() + margin, p2.min() - margin],
        [p1.max() + margin, p2.max() + margin],
        [p1.min() - margin, p2.max() + margin],
    ])
    corners_3d = center + corners_2d[:, 0:1] * u1 + corners_2d[:, 1:2] * u2

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(corners_3d)
    mesh.triangles = o3d.utility.Vector3iVector([[0, 1, 2], [0, 2, 3]])
    mesh.paint_uniform_color(color)
    mesh.compute_vertex_normals()
    return mesh


def _path_to_lineset(
    path: np.ndarray,
    color: np.ndarray,
) -> o3d.geometry.LineSet:
    """Convert ordered path points to an Open3D LineSet."""
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(path)
    lines = [[i, i + 1] for i in range(len(path) - 1)]
    ls.lines = o3d.utility.Vector2iVector(lines)
    ls.paint_uniform_color(color)
    return ls


def _sphere_at(center: np.ndarray, radius: float, color: np.ndarray) -> o3d.geometry.TriangleMesh:
    s = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    s.translate(center)
    s.paint_uniform_color(color)
    return s


# ---------------------------------------------------------------------------
# Open3D interactive viewer
# ---------------------------------------------------------------------------

def open3d_visualize(
    global_map: o3d.geometry.PointCloud,
    welds: list[WeldPath],
    window_title: str = "Fillet Weld Path Detection",
    point_size: float = 2.0,
    show_planes: bool = True,
    show_raw_weld: bool = True,
    show_path: bool = True,
) -> None:
    """
    Launch an interactive Open3D visualisation window.

    Controls (Open3D defaults):
      - Left drag: rotate
      - Right drag / scroll: zoom
      - Middle drag: pan
      - Q / Escape: quit

    Args:
        global_map:   Full registered point cloud.
        welds:        List of detected WeldPath objects.
        window_title: Window title string.
        point_size:   Point render size.
        show_planes:  Render semi-transparent plane patches.
        show_raw_weld: Render raw weld candidate points.
        show_path:    Render the fitted weld path line.
    """
    geometries: list[o3d.geometry.Geometry3D] = []

    # --- Global map (coloured by height) ---
    map_pcd = o3d.geometry.PointCloud(global_map.points)
    pts_arr = np.asarray(global_map.points)
    if len(pts_arr) > 0:
        z = pts_arr[:, 2]
        z_norm = (z - z.min()) / (z.ptp() + 1e-9)
        colors = plt.cm.viridis(z_norm)[:, :3]
        map_pcd.colors = o3d.utility.Vector3dVector(colors)
    geometries.append(map_pcd)

    for weld_idx, weld in enumerate(welds):
        all_pts = np.asarray(global_map.points)

        # --- Plane patches ---
        if show_planes:
            pts_a = all_pts[weld.plane_a.inlier_indices] if len(all_pts) > 0 else np.zeros((0, 3))
            pts_b = all_pts[weld.plane_b.inlier_indices] if len(all_pts) > 0 else np.zeros((0, 3))
            mesh_a = _make_plane_mesh(weld.plane_a, pts_a, _PLANE_A_COLOR)
            mesh_b = _make_plane_mesh(weld.plane_b, pts_b, _PLANE_B_COLOR)
            geometries += [mesh_a, mesh_b]

        # --- Raw weld candidate points ---
        if show_raw_weld and len(weld.raw_points) > 0:
            raw_pcd = o3d.geometry.PointCloud()
            raw_pcd.points = o3d.utility.Vector3dVector(weld.raw_points)
            raw_pcd.paint_uniform_color(_WELD_RAW_COLOR)
            geometries.append(raw_pcd)

        # --- Fitted weld path ---
        if show_path and len(weld.path_points) > 1:
            path_ls = _path_to_lineset(weld.path_points, _WELD_PATH_COLOR)
            geometries.append(path_ls)

            # Mark start/end with spheres
            r = max(0.001, weld.throat_estimate * 0.3)
            geometries.append(_sphere_at(weld.path_points[0],  r, np.array([0.0, 1.0, 0.0])))
            geometries.append(_sphere_at(weld.path_points[-1], r, np.array([0.0, 0.0, 1.0])))

    # --- Coordinate frame ---
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    geometries.append(frame)

    # --- Render ---
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name=window_title, width=1280, height=800)
    for g in geometries:
        vis.add_geometry(g)

    opt = vis.get_render_option()
    opt.background_color = _BACKGROUND_COLOR
    opt.point_size = point_size
    opt.light_on = True

    vis.run()
    vis.destroy_window()


# ---------------------------------------------------------------------------
# Matplotlib static plots
# ---------------------------------------------------------------------------

def plot_results(
    global_map: o3d.geometry.PointCloud,
    welds: list[WeldPath],
    save_path: str | None = None,
) -> None:
    """
    Create a 2×2 matplotlib figure showing:
      [0,0] 3-D overview (XY-plane projection)
      [0,1] Cross-section view (YZ plane through weld midpoint)
      [1,0] Weld path length bar chart
      [1,1] Throat size estimation

    Args:
        global_map: Registered point cloud.
        welds:      Detected weld paths.
        save_path:  If given, save the figure to this path instead of showing.
    """
    pts = np.asarray(global_map.points)
    if len(pts) == 0:
        print("[Visualizer] Empty point cloud – nothing to plot.")
        return

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("LiDAR Fillet Weld Path Detection Results", fontsize=14, fontweight="bold")

    # ---- [0,0] 3-D overview ----
    ax3d: Axes3D = fig.add_subplot(2, 2, 1, projection="3d")  # type: ignore[assignment]
    _plot_3d_overview(ax3d, pts, welds)

    # ---- [0,1] YZ cross-section ----
    ax_yz = fig.add_subplot(2, 2, 2)
    _plot_cross_section(ax_yz, pts, welds)

    # ---- [1,0] Path lengths ----
    ax_len = fig.add_subplot(2, 2, 3)
    _plot_path_lengths(ax_len, welds)

    # ---- [1,1] Throat sizes ----
    ax_thr = fig.add_subplot(2, 2, 4)
    _plot_throat_sizes(ax_thr, welds)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"[Visualizer] Saved figure to {save_path}")
    else:
        plt.show()


def _plot_3d_overview(ax: "Axes3D", pts: np.ndarray, welds: list[WeldPath]) -> None:
    """Scatter the point cloud and overlay weld paths in 3-D."""
    # Sub-sample for speed
    idx = np.random.choice(len(pts), min(len(pts), 5000), replace=False)
    sub = pts[idx]
    z_norm = (sub[:, 2] - sub[:, 2].min()) / (sub[:, 2].ptp() + 1e-9)
    ax.scatter(sub[:, 0], sub[:, 1], sub[:, 2],
               c=z_norm, cmap="viridis", s=0.5, alpha=0.4, rasterized=True)

    for i, weld in enumerate(welds):
        p = weld.path_points
        ax.plot(p[:, 0], p[:, 1], p[:, 2],
                color="red", linewidth=2.5, label=f"Weld {i+1}")
        ax.scatter(p[0, 0], p[0, 1], p[0, 2], color="lime",   s=40, zorder=5)
        ax.scatter(p[-1, 0], p[-1, 1], p[-1, 2], color="cyan", s=40, zorder=5)

    ax.set_title("3-D Point Cloud & Weld Paths")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)"); ax.set_zlabel("Z (m)")
    if welds:
        ax.legend(fontsize=8)


def _plot_cross_section(ax: plt.Axes, pts: np.ndarray, welds: list[WeldPath]) -> None:
    """YZ cross-section through weld midpoint."""
    ax.set_title("Cross-section (Y-Z plane at weld mid-X)")
    ax.set_xlabel("Y (m)"); ax.set_ylabel("Z (m)")
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.3)

    if not welds:
        ax.text(0.5, 0.5, "No welds detected", ha="center", va="center",
                transform=ax.transAxes)
        return

    # Use midpoint X of first weld
    mid_x = welds[0].path_points[len(welds[0].path_points) // 2, 0]
    tol = 0.01
    mask = np.abs(pts[:, 0] - mid_x) < tol
    if mask.sum() > 0:
        ax.scatter(pts[mask, 1], pts[mask, 2],
                   s=1.5, alpha=0.4, color="steelblue", label="Point cloud slice")

    for i, weld in enumerate(welds):
        # Find path point closest to mid_x
        mid_idx = np.argmin(np.abs(weld.path_points[:, 0] - mid_x))
        py, pz = weld.path_points[mid_idx, 1], weld.path_points[mid_idx, 2]
        ax.scatter(py, pz, color="red", s=80, zorder=5,
                   label=f"Weld {i+1} centre")

        # Draw throat vector
        r = weld.throat_estimate
        circle = plt.Circle((py, pz), r, color="red", fill=False,
                             linestyle="--", linewidth=1.5, alpha=0.7)
        ax.add_patch(circle)

        # Annotate throat
        ax.annotate(
            f"throat≈{r*1000:.1f} mm",
            xy=(py, pz), xytext=(py + r * 2, pz + r * 2),
            arrowprops=dict(arrowstyle="->", color="red"),
            fontsize=8, color="red",
        )

    ax.legend(fontsize=8)


def _plot_path_lengths(ax: plt.Axes, welds: list[WeldPath]) -> None:
    ax.set_title("Detected Weld Path Lengths")
    ax.set_xlabel("Weld index")
    ax.set_ylabel("Length (mm)")
    ax.grid(True, alpha=0.3, axis="y")

    if not welds:
        ax.text(0.5, 0.5, "No welds detected", ha="center", va="center",
                transform=ax.transAxes)
        return

    lengths_mm = [w.path_length * 1000 for w in welds]
    x = np.arange(len(lengths_mm))
    bars = ax.bar(x, lengths_mm, color="steelblue", alpha=0.8, edgecolor="k", linewidth=0.8)

    for bar, val in zip(bars, lengths_mm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Weld {i+1}" for i in x])


def _plot_throat_sizes(ax: plt.Axes, welds: list[WeldPath]) -> None:
    ax.set_title("Estimated Weld Throat Sizes")
    ax.set_xlabel("Weld index")
    ax.set_ylabel("Throat (mm)")
    ax.grid(True, alpha=0.3, axis="y")

    if not welds:
        ax.text(0.5, 0.5, "No welds detected", ha="center", va="center",
                transform=ax.transAxes)
        return

    throats_mm = [w.throat_estimate * 1000 for w in welds]
    x = np.arange(len(throats_mm))
    bars = ax.bar(x, throats_mm, color="darkorange", alpha=0.8, edgecolor="k", linewidth=0.8)

    for bar, val in zip(bars, throats_mm):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([f"Weld {i+1}" for i in x])
