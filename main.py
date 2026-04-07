"""
LiDAR Fillet Weld Path Detection
=================================
Main entry point.

Usage examples
--------------
# Run with synthetic data (no real sensor needed):
    python main.py

# Run with real LiDAR PCD files (one file per scan frame):
    python main.py --input "scans/frame_*.pcd"

# Run with a single point cloud (no SLAM, just detection):
    python main.py --input scan.pcd --no-slam

# Use KISS-ICP backend (requires: pip install kiss-icp):
    python main.py --slam-backend kiss_icp

# Save matplotlib report instead of interactive 3-D viewer:
    python main.py --save-fig result.png --no-open3d
"""

import argparse
import sys
import time

import numpy as np
import open3d as o3d

from data_generator import load_or_generate
from slam_processor import create_slam_processor
from weld_detector import FilletWeldDetector
from visualizer import open3d_visualize, plot_results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="LiDAR fillet weld path detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--input", "-i",
        type=str,
        default=None,
        metavar="PATH_OR_GLOB",
        help="Path or glob pattern to PCD/PLY files. "
             "Omit to use synthetic test data.",
    )
    p.add_argument(
        "--no-slam",
        action="store_true",
        help="Skip SLAM; treat the first (or only) file as the global map.",
    )
    p.add_argument(
        "--slam-backend",
        choices=["open3d", "kiss_icp"],
        default="open3d",
        help="SLAM backend to use.",
    )
    p.add_argument(
        "--voxel-size",
        type=float,
        default=0.001,
        metavar="M",
        help="Voxel down-sample size for SLAM and detection (metres).",
    )
    p.add_argument(
        "--no-open3d",
        action="store_true",
        help="Disable interactive Open3D viewer.",
    )
    p.add_argument(
        "--save-fig",
        type=str,
        default=None,
        metavar="PATH.png",
        help="Save matplotlib report to this file instead of displaying.",
    )
    p.add_argument(
        "--num-frames",
        type=int,
        default=10,
        help="(Synthetic only) Number of simulated scan frames.",
    )
    p.add_argument(
        "--noise-std",
        type=float,
        default=0.0005,
        metavar="M",
        help="(Synthetic only) Gaussian noise std dev (metres).",
    )
    p.add_argument(
        "--weld-radius",
        type=float,
        default=0.008,
        metavar="M",
        help="(Synthetic only) Fillet weld bead radius (metres).",
    )
    return p


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()

    # 1. Load / generate data
    print("=" * 60)
    print("  STEP 1: Load / Generate LiDAR Data")
    print("=" * 60)
    frames = load_or_generate(
        args.input,
        num_frames=args.num_frames,
        noise_std=args.noise_std,
        weld_radius=args.weld_radius,
    )
    print(f"  {len(frames)} frame(s) ready.\n")

    # 2. SLAM registration
    print("=" * 60)
    print("  STEP 2: SLAM – Multi-frame Registration")
    print("=" * 60)

    if args.no_slam or len(frames) == 1:
        print("  Skipping SLAM (single frame or --no-slam).")
        global_map = frames[0]
    else:
        slam = create_slam_processor(
            backend=args.slam_backend,
            voxel_size=args.voxel_size * 2,
            use_map_matching=False,
        )
        for idx, frame in enumerate(frames):
            pose = slam.process_frame(frame)
            print(
                f"  Frame {idx+1:3d}/{len(frames)}: "
                f"t=[{pose[0,3]:.4f}, {pose[1,3]:.4f}, {pose[2,3]:.4f}]"
            )
        global_map = slam.get_global_map()

    print(f"\n  Global map: {len(global_map.points)} points\n")

    # 3. Fillet weld detection
    print("=" * 60)
    print("  STEP 3: Fillet Weld Path Detection")
    print("=" * 60)
    detector = FilletWeldDetector(
        voxel_size=args.voxel_size,
        plane_dist_threshold=args.voxel_size * 3,
        weld_search_radius=args.weld_radius * 2,
        dbscan_eps=args.voxel_size * 5,
    )
    welds = detector.detect(global_map)
    print()

    # 4. Report
    print("=" * 60)
    print("  DETECTION RESULTS")
    print("=" * 60)
    if not welds:
        print("  No fillet welds detected.")
    else:
        for i, w in enumerate(welds):
            angle_deg = float(
                np.degrees(np.arccos(np.clip(abs(w.plane_a.normal @ w.plane_b.normal), 0, 1)))
            )
            print(
                f"  Weld {i+1}:\n"
                f"    Path length  : {w.path_length * 1000:.2f} mm\n"
                f"    Throat size  : {w.throat_estimate * 1000:.3f} mm\n"
                f"    Weld axis    : {w.direction.round(4)}\n"
                f"    Included angle between plates: {angle_deg:.1f}°\n"
                f"    Raw points   : {len(w.raw_points)}\n"
                f"    Path points  : {len(w.path_points)}"
            )
            print()

    elapsed = time.perf_counter() - t0
    print(f"  Total time: {elapsed:.2f} s\n")

    # 5. Visualisation
    print("=" * 60)
    print("  STEP 4: Visualisation")
    print("=" * 60)

    # Always produce the matplotlib report
    plot_results(global_map, welds, save_path=args.save_fig)

    # Launch interactive viewer unless disabled
    if not args.no_open3d:
        print("  Launching Open3D viewer … (press Q to exit)")
        open3d_visualize(global_map, welds)
    else:
        print("  Open3D viewer disabled (--no-open3d).")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        run_pipeline(args)
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        sys.exit(0)
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
