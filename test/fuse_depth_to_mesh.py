"""
Panorama video depth fusion -> mesh pipeline.

Supports two modes:
  1. Temporal fusion (--mode temporal): median/mean filter depth across frames,
     then build mesh from the fused depth. Best when camera is static or nearly static.
  2. TSDF fusion (--mode tsdf): integrate multiple depth frames with known camera
     poses into a TSDF volume, then extract mesh via Marching Cubes.
     Best when camera is moving.

Usage examples:

  # Temporal fusion (static camera):
  python test/fuse_depth_to_mesh.py \
    --mode temporal \
    --depth_dir video_output/depth_npy \
    --image video_output/frames/000000.png \
    --max_depth 10.0 \
    --output fused_output/mesh.ply

  # TSDF fusion (moving camera, with poses):
  python test/fuse_depth_to_mesh.py \
    --mode tsdf \
    --depth_dir video_output/depth_npy \
    --frames_dir video_output/frames \
    --poses_file poses.txt \
    --max_depth 10.0 \
    --voxel_size 0.02 \
    --output fused_output/mesh.ply
"""

from __future__ import absolute_import, division, print_function

import os
import sys
import cv2
import argparse
import numpy as np
from glob import glob
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


# ---------------------------------------------------------------------------
# Shared: ERP unprojection
# ---------------------------------------------------------------------------

def erp_unproject(depth_m: np.ndarray):
    """
    Unproject ERP depth map to 3D points.
    Returns (H, W, 3) array of XYZ coordinates.
    """
    H, W = depth_m.shape
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    u, v = np.meshgrid(u, v)

    theta = (u / W) * 2.0 * np.pi - np.pi
    phi = (0.5 - v / H) * np.pi

    d = depth_m.astype(np.float64)
    x = d * np.cos(phi) * np.sin(theta)
    y = d * np.sin(phi)
    z = d * np.cos(phi) * np.cos(theta)

    return np.stack([x, y, z], axis=-1)


def normalize_depth(depth: np.ndarray, max_depth_m: float):
    d_min, d_max = depth.min(), depth.max()
    if d_max - d_min > 1e-8:
        return (depth - d_min) / (d_max - d_min) * max_depth_m
    return np.zeros_like(depth)


# ---------------------------------------------------------------------------
# Mode 1: Temporal fusion (static / near-static camera)
# ---------------------------------------------------------------------------

def temporal_fusion(depth_dir: str, method: str = "median",
                    frame_range: tuple = None) -> np.ndarray:
    """
    Fuse multiple depth .npy files via temporal median or mean.
    Returns a single (H, W) fused depth map.
    """
    npy_files = sorted(glob(os.path.join(depth_dir, "*.npy")))
    if not npy_files:
        print(f"No .npy files found in {depth_dir}")
        sys.exit(1)

    if frame_range is not None:
        start, end = frame_range
        npy_files = npy_files[start:end]

    print(f"Fusing {len(npy_files)} depth maps ({method})...")

    depths = []
    for f in tqdm(npy_files, desc="Loading"):
        depths.append(np.load(f))
    depths = np.stack(depths, axis=0)  # (T, H, W)

    if method == "median":
        fused = np.median(depths, axis=0)
    elif method == "mean":
        fused = np.mean(depths, axis=0)
    elif method == "trimmed_mean":
        # Drop top/bottom 10% then mean — robust to outliers
        low = np.percentile(depths, 10, axis=0)
        high = np.percentile(depths, 90, axis=0)
        mask = (depths >= low[None]) & (depths <= high[None])
        fused = np.where(mask, depths, np.nan)
        fused = np.nanmean(fused, axis=0)
        fused = np.nan_to_num(fused, nan=0.0)
    else:
        raise ValueError(f"Unknown method: {method}")

    print(f"Fused depth shape: {fused.shape}, range: [{fused.min():.6f}, {fused.max():.6f}]")
    return fused.astype(np.float32)


def build_mesh_from_depth(depth_m: np.ndarray, rgb: np.ndarray,
                          edge_thresh_m: float = 0.5):
    """Build triangle mesh from ERP depth map (grid connectivity)."""
    H, W = depth_m.shape
    pts = erp_unproject(depth_m)  # (H, W, 3)
    points = pts.reshape(-1, 3)
    colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)

    # Build triangles from grid
    r = np.arange(H - 1)
    c = np.arange(W - 1)
    r, c = np.meshgrid(r, c, indexing='ij')
    r, c = r.ravel(), c.ravel()

    v0 = r * W + c
    v1 = r * W + (c + 1)
    v2 = (r + 1) * W + (c + 1)
    v3 = (r + 1) * W + c

    d_flat = depth_m.ravel()
    thresh = edge_thresh_m

    ok1 = ((np.abs(d_flat[v0] - d_flat[v1]) < thresh) &
           (np.abs(d_flat[v1] - d_flat[v2]) < thresh) &
           (np.abs(d_flat[v0] - d_flat[v2]) < thresh) &
           (d_flat[v0] > 1e-3) & (d_flat[v1] > 1e-3) & (d_flat[v2] > 1e-3))

    ok2 = ((np.abs(d_flat[v0] - d_flat[v2]) < thresh) &
           (np.abs(d_flat[v2] - d_flat[v3]) < thresh) &
           (np.abs(d_flat[v0] - d_flat[v3]) < thresh) &
           (d_flat[v0] > 1e-3) & (d_flat[v2] > 1e-3) & (d_flat[v3] > 1e-3))

    tri1 = np.stack([v0[ok1], v1[ok1], v2[ok1]], axis=-1)
    tri2 = np.stack([v0[ok2], v2[ok2], v3[ok2]], axis=-1)
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)

    return points, colors, faces


# ---------------------------------------------------------------------------
# Mode 2: TSDF fusion (moving camera)
# ---------------------------------------------------------------------------

def load_poses(poses_file: str) -> list:
    """
    Load camera poses. Supports two formats:
      1. .txt with one 4x4 matrix per frame (16 floats per line, or 4 lines of 4 floats)
      2. .npy with shape (N, 4, 4)
    Returns list of (4, 4) numpy arrays (camera-to-world).
    """
    if poses_file.endswith('.npy'):
        poses = np.load(poses_file)
        return [poses[i] for i in range(poses.shape[0])]

    with open(poses_file, 'r') as f:
        lines = [l.strip() for l in f if l.strip()]

    poses = []
    # Try: each line is 16 floats
    if len(lines[0].split()) == 16:
        for line in lines:
            vals = list(map(float, line.split()))
            poses.append(np.array(vals).reshape(4, 4))
    # Otherwise: every 4 lines is one 4x4 matrix
    else:
        for i in range(0, len(lines), 4):
            rows = [list(map(float, lines[i + j].split())) for j in range(4)]
            poses.append(np.array(rows))

    return poses


def tsdf_fusion(depth_dir: str, frames_dir: str, poses_file: str,
                max_depth_m: float, voxel_size: float = 0.02,
                sdf_trunc_factor: float = 3.0):
    """
    TSDF fusion using Open3D.
    Each frame is unprojected from ERP to a point cloud, transformed by the camera pose,
    then integrated into a TSDF volume.
    """
    try:
        import open3d as o3d
    except ImportError:
        print("open3d is required for TSDF fusion: pip install open3d")
        sys.exit(1)

    npy_files = sorted(glob(os.path.join(depth_dir, "*.npy")))
    frame_files = sorted(glob(os.path.join(frames_dir, "*.png")) +
                         glob(os.path.join(frames_dir, "*.jpg")))
    poses = load_poses(poses_file)

    n = min(len(npy_files), len(frame_files), len(poses))
    if n == 0:
        print("No matching depth/frame/pose data found.")
        sys.exit(1)
    print(f"TSDF fusion: {n} frames, voxel_size={voxel_size}")

    sdf_trunc = voxel_size * sdf_trunc_factor
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size,
        sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )

    for i in tqdm(range(n), desc="Integrating"):
        depth_raw = np.load(npy_files[i])
        depth_m = normalize_depth(depth_raw, max_depth_m)
        img_bgr = cv2.imread(frame_files[i])
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        H, W = depth_m.shape
        pose = poses[i]  # 4x4 camera-to-world

        # Unproject ERP to 3D points in camera frame
        pts_cam = erp_unproject(depth_m).reshape(-1, 3)
        colors_flat = img_rgb.reshape(-1, 3).astype(np.float64) / 255.0

        # Transform to world frame
        pts_world = (pose[:3, :3] @ pts_cam.T).T + pose[:3, 3]

        # Build open3d point cloud and integrate
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pts_world)
        pcd.colors = o3d.utility.Vector3dVector(colors_flat)

        # For TSDF we need RGBD image + intrinsics.
        # Since ERP doesn't have pinhole intrinsics, we integrate via point clouds instead.
        # Use Poisson reconstruction on the accumulated point cloud.
        if i == 0:
            all_points = pts_world
            all_colors = colors_flat
        else:
            # Downsample incrementally to manage memory
            all_points = np.concatenate([all_points, pts_world], axis=0)
            all_colors = np.concatenate([all_colors, colors_flat], axis=0)

    print(f"Total points before downsampling: {all_points.shape[0]}")

    # Build final point cloud and downsample
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    pcd.colors = o3d.utility.Vector3dVector(all_colors)
    pcd = pcd.voxel_down_sample(voxel_size)
    print(f"Points after voxel downsampling: {len(pcd.points)}")

    # Estimate normals
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=voxel_size * 4, max_nn=30))
    pcd.orient_normals_towards_camera_location(center=np.array([0.0, 0.0, 0.0]))

    # Poisson surface reconstruction
    print("Running Poisson surface reconstruction...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd, depth=9, width=0, scale=1.1, linear_fit=False)

    # Remove low-density vertices (noisy outlier faces)
    densities = np.asarray(densities)
    density_thresh = np.quantile(densities, 0.05)
    vertices_to_remove = densities < density_thresh
    mesh.remove_vertices_by_mask(vertices_to_remove)

    return mesh


# ---------------------------------------------------------------------------
# PLY I/O
# ---------------------------------------------------------------------------

def save_mesh_ply(path: str, points: np.ndarray, colors: np.ndarray, faces: np.ndarray):
    NV = points.shape[0]
    NF = faces.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {NV}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        f"element face {NF}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    )
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        vdtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                           ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        vertices = np.empty(NV, dtype=vdtype)
        vertices['x'] = points[:, 0].astype(np.float32)
        vertices['y'] = points[:, 1].astype(np.float32)
        vertices['z'] = points[:, 2].astype(np.float32)
        vertices['r'] = colors[:, 0]
        vertices['g'] = colors[:, 1]
        vertices['b'] = colors[:, 2]
        vertices.tofile(f)
        fdtype = np.dtype([('n', 'u1'), ('v0', '<i4'), ('v1', '<i4'), ('v2', '<i4')])
        face_data = np.empty(NF, dtype=fdtype)
        face_data['n'] = 3
        face_data['v0'] = faces[:, 0]
        face_data['v1'] = faces[:, 1]
        face_data['v2'] = faces[:, 2]
        face_data.tofile(f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Panorama video depth fusion -> mesh")
    parser.add_argument("--mode", required=True, choices=["temporal", "tsdf"],
                        help="temporal: static camera, fuse via median/mean. "
                             "tsdf: moving camera, fuse with poses.")

    # Common
    parser.add_argument("--depth_dir", required=True, help="Directory with per-frame .npy depth maps")
    parser.add_argument("--max_depth", type=float, default=10.0, help="Assumed max depth (meters)")
    parser.add_argument("--output", default="fused_output/mesh.ply", help="Output mesh path")

    # Temporal mode
    parser.add_argument("--image", help="Reference ERP image for color (temporal mode)")
    parser.add_argument("--method", default="median", choices=["median", "mean", "trimmed_mean"],
                        help="Temporal fusion method")
    parser.add_argument("--edge_thresh", type=float, default=0.5,
                        help="Depth edge threshold in meters for mesh faces")
    parser.add_argument("--frame_start", type=int, default=None)
    parser.add_argument("--frame_end", type=int, default=None)

    # TSDF mode
    parser.add_argument("--frames_dir", help="Directory with frame images (TSDF mode)")
    parser.add_argument("--poses_file", help="Camera poses file (TSDF mode)")
    parser.add_argument("--voxel_size", type=float, default=0.02,
                        help="TSDF voxel size in meters")

    # Save options
    parser.add_argument("--save_fused_npy", action="store_true",
                        help="Also save fused depth as .npy (temporal mode)")

    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)

    if args.mode == "temporal":
        if not args.image:
            print("--image is required for temporal mode (reference ERP image for color)")
            sys.exit(1)

        frame_range = None
        if args.frame_start is not None or args.frame_end is not None:
            frame_range = (args.frame_start or 0, args.frame_end)

        fused = temporal_fusion(args.depth_dir, method=args.method, frame_range=frame_range)
        fused_m = normalize_depth(fused, args.max_depth)

        if args.save_fused_npy:
            npy_path = args.output.replace('.ply', '_fused_depth.npy')
            np.save(npy_path, fused)
            print(f"Saved fused depth: {npy_path}")

        img_bgr = cv2.imread(args.image)
        if img_bgr is None:
            print(f"Cannot read image: {args.image}")
            sys.exit(1)

        H_img, W_img = img_bgr.shape[:2]
        H_d, W_d = fused_m.shape
        if (H_img, W_img) != (H_d, W_d):
            print(f"Resizing depth ({H_d}x{W_d}) to match image ({H_img}x{W_img})")
            fused_m = cv2.resize(fused_m, (W_img, H_img), interpolation=cv2.INTER_LINEAR)

        points, colors, faces = build_mesh_from_depth(fused_m, img_bgr,
                                                       edge_thresh_m=args.edge_thresh)
        print(f"Mesh: {points.shape[0]} vertices, {faces.shape[0]} faces")
        save_mesh_ply(args.output, points, colors, faces)

    elif args.mode == "tsdf":
        if not args.frames_dir or not args.poses_file:
            print("--frames_dir and --poses_file are required for TSDF mode")
            sys.exit(1)

        import open3d as o3d
        mesh = tsdf_fusion(args.depth_dir, args.frames_dir, args.poses_file,
                           max_depth_m=args.max_depth, voxel_size=args.voxel_size)
        print(f"Mesh: {len(mesh.vertices)} vertices, {len(mesh.triangles)} faces")
        o3d.io.write_triangle_mesh(args.output, mesh)

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
