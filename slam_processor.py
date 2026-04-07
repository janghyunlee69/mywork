"""
SLAM processor for multi-frame LiDAR registration.

Uses Open3D ICP (point-to-plane) as the primary backend.
If kiss-icp is installed, it can be used as an alternative via KissICPProcessor.

The processor accumulates frames into a single global map aligned by odometry.
"""

import numpy as np
import open3d as o3d
from typing import Optional


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _preprocess_frame(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    """Downsample, estimate normals, and compute FPFH features."""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    pcd_down.orient_normals_consistent_tangent_plane(30)
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100),
    )
    return pcd_down, fpfh


def _icp_refine(
    source: o3d.geometry.PointCloud,
    target: o3d.geometry.PointCloud,
    init_transform: np.ndarray,
    voxel_size: float,
    max_iter: int = 100,
) -> np.ndarray:
    """Point-to-plane ICP refinement."""
    threshold = voxel_size * 1.5
    result = o3d.pipelines.registration.registration_icp(
        source,
        target,
        threshold,
        init_transform,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=max_iter, relative_fitness=1e-6, relative_rmse=1e-6
        ),
    )
    return result.transformation


# ---------------------------------------------------------------------------
# Open3D ICP-based SLAM
# ---------------------------------------------------------------------------

class Open3DSLAMProcessor:
    """
    Frame-to-map LiDAR odometry using FPFH + ICP.

    Workflow:
      1. Downsample & compute FPFH for each incoming frame.
      2. Coarse registration via RANSAC feature matching against the
         previous frame (or the growing global map if use_map_matching=True).
      3. Fine registration via point-to-plane ICP.
      4. Accumulate aligned frames into a global map.
    """

    def __init__(
        self,
        voxel_size: float = 0.002,
        use_map_matching: bool = False,
        global_map_voxel_size: Optional[float] = None,
    ) -> None:
        """
        Args:
            voxel_size:            Voxel size for downsampling (m).
            use_map_matching:      If True, match each frame against the
                                   accumulated global map instead of just
                                   the previous frame.
            global_map_voxel_size: Voxel size for the global map (defaults
                                   to 2× voxel_size).
        """
        self.voxel_size = voxel_size
        self.use_map_matching = use_map_matching
        self.map_voxel = global_map_voxel_size or voxel_size * 2

        self._global_map: Optional[o3d.geometry.PointCloud] = None
        self._prev_pcd_down: Optional[o3d.geometry.PointCloud] = None
        self._prev_fpfh: Optional[o3d.pipelines.registration.Feature] = None
        self._pose: np.ndarray = np.eye(4)          # cumulative transform

        self.poses: list[np.ndarray] = []           # one 4×4 per frame
        self.aligned_frames: list[o3d.geometry.PointCloud] = []

    # ------------------------------------------------------------------
    def process_frame(self, pcd: o3d.geometry.PointCloud) -> np.ndarray:
        """
        Register one frame and integrate it into the global map.

        Returns:
            4×4 pose matrix (world ← sensor) for this frame.
        """
        pcd_down, fpfh = _preprocess_frame(pcd, self.voxel_size)

        if self._prev_pcd_down is None:
            # First frame – initialise map
            self._prev_pcd_down = pcd_down
            self._prev_fpfh = fpfh
            self._global_map = pcd_down
            self.poses.append(self._pose.copy())
            aligned = o3d.geometry.PointCloud(pcd.points)
            self.aligned_frames.append(aligned)
            return self._pose.copy()

        # Choose reference for matching
        if self.use_map_matching and self._global_map is not None:
            ref_pcd, ref_fpfh = _preprocess_frame(self._global_map, self.voxel_size)
        else:
            ref_pcd, ref_fpfh = self._prev_pcd_down, self._prev_fpfh

        # --- Coarse: RANSAC feature matching ---
        dist_thresh = self.voxel_size * 1.5
        ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            pcd_down,
            ref_pcd,
            fpfh,
            ref_fpfh,
            mutual_filter=True,
            max_correspondence_distance=dist_thresh,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=4,
            checkers=[
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
            ],
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(
                max_iteration=200000, confidence=0.999
            ),
        )
        coarse_T = ransac_result.transformation

        # --- Fine: ICP ---
        fine_T = _icp_refine(pcd_down, ref_pcd, coarse_T, self.voxel_size)

        # Accumulate pose (fine_T maps source→ref, ref is in world coords)
        self._pose = fine_T @ self._pose

        # Align full-resolution frame
        aligned = o3d.geometry.PointCloud(pcd.points)
        aligned.transform(self._pose)
        self.aligned_frames.append(aligned)
        self.poses.append(self._pose.copy())

        # Update global map
        pcd_down_world = o3d.geometry.PointCloud(pcd_down.points)
        pcd_down_world.transform(self._pose)
        self._global_map += pcd_down_world
        self._global_map = self._global_map.voxel_down_sample(self.map_voxel)

        self._prev_pcd_down = pcd_down
        self._prev_fpfh = fpfh

        return self._pose.copy()

    # ------------------------------------------------------------------
    def get_global_map(self) -> o3d.geometry.PointCloud:
        """Return the accumulated, voxel-downsampled global map."""
        if self._global_map is None:
            return o3d.geometry.PointCloud()

        # Merge all full-res aligned frames for dense output
        merged = o3d.geometry.PointCloud()
        for af in self.aligned_frames:
            merged += af
        merged = merged.voxel_down_sample(self.voxel_size)

        # Remove statistical outliers
        merged, _ = merged.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        return merged


# ---------------------------------------------------------------------------
# KISS-ICP SLAM (optional, requires: pip install kiss-icp)
# ---------------------------------------------------------------------------

class KissICPProcessor:
    """
    Thin wrapper around KISS-ICP for LiDAR odometry.

    KISS-ICP (Keep It Small and Simple ICP) is a robust, real-time
    LiDAR odometry pipeline.  See: https://github.com/PRBonn/kiss-icp

    Install:  pip install kiss-icp
    """

    def __init__(self, voxel_size: float = 0.002) -> None:
        try:
            from kiss_icp.pipeline import OdometryPipeline  # type: ignore
            from kiss_icp.config import KISSConfig           # type: ignore
        except ImportError as exc:
            raise ImportError(
                "kiss-icp is not installed. Run:  pip install kiss-icp"
            ) from exc

        cfg = KISSConfig()
        cfg.data.max_range = 5.0
        cfg.data.min_range = 0.01
        cfg.mapping.voxel_size = voxel_size

        self._pipeline = OdometryPipeline(config=cfg)
        self.poses: list[np.ndarray] = []
        self.aligned_frames: list[o3d.geometry.PointCloud] = []

    def process_frame(self, pcd: o3d.geometry.PointCloud) -> np.ndarray:
        pts = np.asarray(pcd.points)
        timestamps = np.linspace(0, 1, len(pts))
        self._pipeline.run(pts, timestamps)
        pose = self._pipeline.poses[-1]
        self.poses.append(pose.copy())

        aligned = o3d.geometry.PointCloud(pcd.points)
        aligned.transform(pose)
        self.aligned_frames.append(aligned)
        return pose.copy()

    def get_global_map(self) -> o3d.geometry.PointCloud:
        merged = o3d.geometry.PointCloud()
        for af in self.aligned_frames:
            merged += af
        return merged


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_slam_processor(
    backend: str = "open3d",
    voxel_size: float = 0.002,
    **kwargs,
) -> Open3DSLAMProcessor | KissICPProcessor:
    """
    Create a SLAM processor.

    Args:
        backend:    "open3d" (default) or "kiss_icp".
        voxel_size: Voxel size for downsampling (m).
        **kwargs:   Passed to the chosen processor class.

    Returns:
        SLAM processor instance.
    """
    if backend == "kiss_icp":
        return KissICPProcessor(voxel_size=voxel_size, **kwargs)
    return Open3DSLAMProcessor(voxel_size=voxel_size, **kwargs)
