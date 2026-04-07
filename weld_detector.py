"""
Fillet weld path detection from a registered (global) point cloud.

Algorithm overview
------------------
1. Pre-process: voxel down-sample + statistical outlier removal.
2. Normal estimation.
3. Multi-plane RANSAC: iteratively extract the two dominant planar regions
   (base plate & web plate of the T-joint).
4. Classify each remaining point as belonging to neither plane (candidate
   weld region).
5. Curvature / concavity filter: keep only high-curvature points that lie
   in the concave region between the two planes.
6. DBSCAN clustering: group the candidate points into individual weld beads.
7. Path extraction: for each cluster, project the centroid cloud onto the
   dominant direction and fit an ordered 3-D spine using PCA + spline.
8. Return structured WeldPath objects.
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev
from sklearn.cluster import DBSCAN


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PlaneModel:
    """Ax + By + Cz + D = 0"""
    normal: np.ndarray   # unit vector (A, B, C)
    d: float             # D coefficient
    inlier_indices: np.ndarray

    def distance(self, pts: np.ndarray) -> np.ndarray:
        """Signed distance of each point to the plane."""
        return pts @ self.normal + self.d


@dataclasses.dataclass
class WeldPath:
    """
    Detected fillet weld path.

    Attributes:
        path_points:     Ordered (N, 3) array along the weld direction.
        raw_points:      Unordered weld-region point cloud.
        direction:       Unit vector along the weld axis.
        plane_a:         First adjacent plane (e.g. base plate).
        plane_b:         Second adjacent plane (e.g. web plate).
        path_length:     Arc length of the path (m).
        throat_estimate: Estimated weld throat size (m), i.e., the
                         perpendicular distance from root to weld face.
    """
    path_points: np.ndarray
    raw_points: np.ndarray
    direction: np.ndarray
    plane_a: PlaneModel
    plane_b: PlaneModel
    path_length: float
    throat_estimate: float


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _ransac_plane(
    pts: np.ndarray,
    dist_threshold: float = 0.003,
    max_iter: int = 1000,
) -> tuple[PlaneModel | None, np.ndarray]:
    """
    Fit one plane to `pts` using Open3D RANSAC.

    Returns:
        (PlaneModel, inlier_mask) — inlier_mask is a bool array of len(pts).
        Returns (None, all-False) if fewer than 3 points.
    """
    if len(pts) < 3:
        return None, np.zeros(len(pts), dtype=bool)

    tmp_pcd = o3d.geometry.PointCloud()
    tmp_pcd.points = o3d.utility.Vector3dVector(pts)
    plane_eq, inlier_idx = tmp_pcd.segment_plane(
        distance_threshold=dist_threshold,
        ransac_n=3,
        num_iterations=max_iter,
    )
    a, b, c, d = plane_eq
    normal = np.array([a, b, c])
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-9:
        return None, np.zeros(len(pts), dtype=bool)
    normal /= norm_len
    d /= norm_len

    mask = np.zeros(len(pts), dtype=bool)
    mask[inlier_idx] = True

    return PlaneModel(normal=normal, d=d, inlier_indices=np.asarray(inlier_idx)), mask


def _estimate_curvature(
    pcd: o3d.geometry.PointCloud,
    radius: float,
) -> np.ndarray:
    """
    Estimate per-point surface curvature via PCA on local neighbourhoods.

    The curvature proxy is λ_min / (λ_min + λ_mid + λ_max), where λ are
    eigenvalues of the local covariance matrix.

    Returns:
        Array of shape (N,) with curvature values in [0, 0.333].
    """
    pts = np.asarray(pcd.points)
    tree = cKDTree(pts)
    curvatures = np.zeros(len(pts))

    for i, p in enumerate(pts):
        idxs = tree.query_ball_point(p, radius)
        if len(idxs) < 4:
            continue
        neighbours = pts[idxs]
        cov = np.cov(neighbours.T)
        eigvals = np.linalg.eigvalsh(cov)
        eigvals = np.maximum(eigvals, 0)
        total = eigvals.sum()
        if total > 1e-12:
            curvatures[i] = eigvals[0] / total   # smallest eigenvalue → curvature

    return curvatures


def _fit_path_spline(
    pts: np.ndarray,
    n_output: int = 200,
    smoothing: float = 0.0,
) -> tuple[np.ndarray, float]:
    """
    Fit a 3-D parametric spline to an unordered point set.

    Steps:
      1. PCA to find the principal direction.
      2. Project & sort along that axis.
      3. Fit a cubic spline.

    Returns:
        (path_points, arc_length)
    """
    if len(pts) < 4:
        return pts, 0.0

    # PCA
    center = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - center, full_matrices=False)
    axis = Vt[0]   # dominant direction

    # Sort along principal axis
    proj = (pts - center) @ axis
    order = np.argsort(proj)
    pts_sorted = pts[order]

    # Parametric spline (s=0 → interpolate, s>0 → smooth)
    try:
        tck, _ = splprep(pts_sorted.T, s=smoothing, k=min(3, len(pts_sorted) - 1))
        u_fine = np.linspace(0, 1, n_output)
        coords = splev(u_fine, tck)
        path = np.stack(coords, axis=1)
    except Exception:
        path = pts_sorted

    # Arc length
    diffs = np.diff(path, axis=0)
    arc_length = float(np.linalg.norm(diffs, axis=1).sum())

    return path, arc_length


# ---------------------------------------------------------------------------
# Main detector
# ---------------------------------------------------------------------------

class FilletWeldDetector:
    """
    Detect fillet weld paths in a registered point cloud.

    Typical usage::

        detector = FilletWeldDetector()
        welds = detector.detect(global_map_pcd)
        for w in welds:
            print(f"Weld length: {w.path_length:.3f} m")
    """

    def __init__(
        self,
        voxel_size: float = 0.001,
        plane_dist_threshold: float = 0.003,
        plane_min_inlier_ratio: float = 0.10,
        max_planes: int = 2,
        weld_search_radius: float = 0.015,
        curvature_threshold: float = 0.08,
        dbscan_eps: float = 0.005,
        dbscan_min_samples: int = 10,
        spline_smoothing: float = 1e-6,
        min_weld_points: int = 30,
    ) -> None:
        """
        Args:
            voxel_size:              Down-sample voxel size (m).
            plane_dist_threshold:    RANSAC inlier threshold (m).
            plane_min_inlier_ratio:  Minimum fraction of current points for a
                                     plane to be accepted.
            max_planes:              Number of planes to extract (usually 2 for
                                     a T-joint).
            weld_search_radius:      Radius around the plane intersection line
                                     to search for weld candidates (m).
            curvature_threshold:     Minimum curvature to be considered a weld
                                     candidate.
            dbscan_eps:              DBSCAN neighbourhood radius (m).
            dbscan_min_samples:      DBSCAN min samples.
            spline_smoothing:        Spline smoothing factor (0 = interpolate).
            min_weld_points:         Discard clusters with fewer than this many
                                     points.
        """
        self.voxel_size = voxel_size
        self.plane_dist_threshold = plane_dist_threshold
        self.plane_min_inlier_ratio = plane_min_inlier_ratio
        self.max_planes = max_planes
        self.weld_search_radius = weld_search_radius
        self.curvature_threshold = curvature_threshold
        self.dbscan_eps = dbscan_eps
        self.dbscan_min_samples = dbscan_min_samples
        self.spline_smoothing = spline_smoothing
        self.min_weld_points = min_weld_points

    # ------------------------------------------------------------------
    def detect(
        self, pcd: o3d.geometry.PointCloud
    ) -> list[WeldPath]:
        """
        Run the full detection pipeline.

        Args:
            pcd: Input point cloud (global map from SLAM processor).

        Returns:
            List of WeldPath objects (may be empty if no weld found).
        """
        print(f"[Detector] Input: {len(pcd.points)} points")

        # 1. Pre-process
        pcd_proc = self._preprocess(pcd)
        pts = np.asarray(pcd_proc.points)
        print(f"[Detector] After pre-process: {len(pts)} points")

        if len(pts) < 50:
            print("[Detector] Too few points after pre-processing.")
            return []

        # 2. Multi-plane RANSAC
        planes, remaining_mask = self._extract_planes(pts)
        if len(planes) < 2:
            print(f"[Detector] Only {len(planes)} plane(s) found – need ≥ 2.")
            return []

        plane_a, plane_b = planes[0], planes[1]
        print(
            f"[Detector] Plane A normal: {plane_a.normal.round(3)}, "
            f"Plane B normal: {plane_b.normal.round(3)}"
        )

        # 3. Find intersection line of the two planes
        weld_axis, root_point = self._plane_intersection(plane_a, plane_b)
        print(f"[Detector] Weld axis direction: {weld_axis.round(3)}")

        # 4. Candidate weld region = remaining points close to intersection line
        remaining_pts = pts[remaining_mask]
        candidate_mask = self._filter_near_intersection(
            remaining_pts, root_point, weld_axis
        )
        candidate_pts = remaining_pts[candidate_mask]
        print(f"[Detector] Weld candidates near intersection: {len(candidate_pts)}")

        if len(candidate_pts) < self.min_weld_points:
            # Fall-back: use all remaining (non-planar) points
            candidate_pts = remaining_pts
            print("[Detector] Falling back to all non-planar points.")

        # 5. Curvature filter
        if len(candidate_pts) > 100:
            candidate_pts = self._curvature_filter(candidate_pts)
            print(f"[Detector] After curvature filter: {len(candidate_pts)}")

        if len(candidate_pts) < self.min_weld_points:
            print("[Detector] Not enough candidate points after curvature filter.")
            return []

        # 6. DBSCAN clustering
        clusters = self._cluster(candidate_pts)
        print(f"[Detector] DBSCAN clusters: {len(clusters)}")

        # 7. Build WeldPath for each cluster
        welds: list[WeldPath] = []
        for cluster_pts in clusters:
            path, arc_len = _fit_path_spline(cluster_pts, smoothing=self.spline_smoothing)
            throat = self._estimate_throat(cluster_pts, plane_a, plane_b)

            welds.append(
                WeldPath(
                    path_points=path,
                    raw_points=cluster_pts,
                    direction=weld_axis,
                    plane_a=plane_a,
                    plane_b=plane_b,
                    path_length=arc_len,
                    throat_estimate=throat,
                )
            )
            print(
                f"[Detector]   Weld: {len(cluster_pts)} pts, "
                f"length={arc_len*1000:.1f} mm, "
                f"throat≈{throat*1000:.2f} mm"
            )

        return welds

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _preprocess(self, pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        pcd_down = pcd.voxel_down_sample(self.voxel_size)
        pcd_clean, _ = pcd_down.remove_statistical_outlier(
            nb_neighbors=20, std_ratio=2.0
        )
        pcd_clean.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.voxel_size * 3, max_nn=30
            )
        )
        return pcd_clean

    def _extract_planes(
        self, pts: np.ndarray
    ) -> tuple[list[PlaneModel], np.ndarray]:
        """Iteratively extract up to self.max_planes dominant planes."""
        planes: list[PlaneModel] = []
        remaining_mask = np.ones(len(pts), dtype=bool)
        min_inliers = int(len(pts) * self.plane_min_inlier_ratio)

        for _ in range(self.max_planes):
            current_pts = pts[remaining_mask]
            if len(current_pts) < max(min_inliers, 10):
                break

            plane, local_mask = _ransac_plane(current_pts, self.plane_dist_threshold)
            if plane is None:
                break

            n_inliers = local_mask.sum()
            if n_inliers < min_inliers:
                break

            # Map local inlier mask back to global indices
            global_indices = np.where(remaining_mask)[0]
            inlier_global = global_indices[local_mask]
            remaining_mask[inlier_global] = False
            plane.inlier_indices = inlier_global
            planes.append(plane)

        return planes, remaining_mask

    def _plane_intersection(
        self, pa: PlaneModel, pb: PlaneModel
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Compute the intersection line of two planes.

        Returns:
            (direction, point_on_line)
        """
        direction = np.cross(pa.normal, pb.normal)
        norm = np.linalg.norm(direction)
        if norm < 1e-9:
            # Parallel planes – use pa's in-plane direction as fallback
            direction = np.array([1.0, 0.0, 0.0])
        else:
            direction /= norm

        # Find a point on the intersection line by solving the 2×3 system
        # na·x = -da, nb·x = -db  with the constraint that the component
        # along `direction` is zero.
        A = np.stack([pa.normal, pb.normal, direction])
        b = np.array([-pa.d, -pb.d, 0.0])
        try:
            point = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            point = np.zeros(3)

        return direction, point

    def _filter_near_intersection(
        self,
        pts: np.ndarray,
        root_point: np.ndarray,
        axis: np.ndarray,
    ) -> np.ndarray:
        """Return bool mask for points within weld_search_radius of the intersection line."""
        v = pts - root_point
        proj = v @ axis
        closest = root_point + np.outer(proj, axis)
        dist = np.linalg.norm(pts - closest, axis=1)
        return dist < self.weld_search_radius

    def _curvature_filter(self, pts: np.ndarray) -> np.ndarray:
        """Keep high-curvature points (weld toe / bead surface)."""
        tmp_pcd = o3d.geometry.PointCloud()
        tmp_pcd.points = o3d.utility.Vector3dVector(pts)
        curv = _estimate_curvature(tmp_pcd, radius=self.voxel_size * 4)
        return pts[curv >= self.curvature_threshold]

    def _cluster(self, pts: np.ndarray) -> list[np.ndarray]:
        """DBSCAN clustering; return list of per-cluster point arrays."""
        labels = DBSCAN(
            eps=self.dbscan_eps, min_samples=self.dbscan_min_samples
        ).fit_predict(pts)

        clusters = []
        for lbl in set(labels):
            if lbl == -1:
                continue
            cluster_pts = pts[labels == lbl]
            if len(cluster_pts) >= self.min_weld_points:
                clusters.append(cluster_pts)

        return clusters

    @staticmethod
    def _estimate_throat(
        weld_pts: np.ndarray, pa: PlaneModel, pb: PlaneModel
    ) -> float:
        """
        Estimate the weld throat as the minimum distance from each weld point
        to the intersection line, averaged over all points.
        """
        d_a = np.abs(weld_pts @ pa.normal + pa.d)
        d_b = np.abs(weld_pts @ pb.normal + pb.d)
        # Throat ≈ min(distance to each plane) for each weld point
        throat_per_pt = np.minimum(d_a, d_b)
        return float(np.median(throat_per_pt))
