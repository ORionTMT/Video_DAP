from __future__ import absolute_import, division, print_function

import os
import sys
import cv2
import argparse
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


def erp_depth_to_pointcloud(depth: np.ndarray, rgb: np.ndarray, max_depth_m: float = 10.0, clip_depth: float = None, minmax_norm: bool = False):
    """
    Convert ERP depth map to 3D point cloud.

    ERP pixel (u, v) -> spherical (theta, phi) -> cartesian (x, y, z):
      theta (longitude) = (u / W) * 2pi - pi       [-pi, pi]
      phi   (latitude)  = (0.5 - v / H) * pi       [-pi/2, pi/2]

    Args:
        depth: (H, W) float32, normalized relative depth in [0, 1]
        rgb: (H, W, 3) uint8 BGR
        max_depth_m: assumed max depth in meters
    Returns:
        points: (N, 3) float64x
        colors: (N, 3) uint8 RGB
    """
    H, W = depth.shape

    d = depth.astype(np.float64)
    if minmax_norm:
        d_min, d_max = d.min(), d.max()
        depth_m = (d - d_min) / (d_max - d_min) * max_depth_m if d_max - d_min > 1e-8 else np.zeros_like(d)
    else:
        # DAP output is in [0, 1] representing depth / 100m.
        depth_m = d * max_depth_m

    # Build pixel grid
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    u, v = np.meshgrid(u, v)

    # ERP -> spherical (standard convention)
    # theta: u=0 -> -pi, u=W/2 -> 0, u=W -> pi  (longitude, left-to-right)
    # phi:   v=0 (top) -> +pi/2 (sky/up),  v=H (bottom) -> -pi/2 (ground/down)
    theta = (u / W) * 2.0 * np.pi - np.pi
    phi = (0.5 - v / H) * np.pi  # standard ERP: top(v=0)=+pi/2 (sky/up), bottom(v=H)=-pi/2 (ground/down)

    # Spherical -> cartesian: X=right, Y=up, Z=forward (ERP center at +Z).
    # x is negated to correct inside-out left-right flip of panoramic capture.
    x = -depth_m * np.cos(phi) * np.sin(theta)
    y = depth_m * np.sin(phi)
    z = depth_m * np.cos(phi) * np.cos(theta)

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)

    # Colors: BGR -> RGB
    colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)

    # Clip far-away points
    if clip_depth is not None and clip_depth > 0:
        depth_m[depth_m > clip_depth] = 0.0

    # Filter out zero/near-zero depth points
    mask = depth_m.reshape(-1) > 1e-3
    points = points[mask]
    colors = colors[mask]

    return points, colors


def erp_depth_to_mesh(depth: np.ndarray, rgb: np.ndarray, max_depth_m: float = 10.0,
                      depth_edge_thresh: float = 0.3, clip_depth: float = None, minmax_norm: bool = False):
    """
    Convert ERP depth map to a triangle mesh by connecting adjacent pixels.

    Args:
        depth: (H, W) float32, relative depth
        rgb: (H, W, 3) uint8 BGR
        max_depth_m: assumed max depth in meters
        depth_edge_thresh: skip triangle if depth jump between vertices exceeds
                           this fraction of max_depth_m (avoids stretchy faces at edges)
    Returns:
        points: (H*W, 3) float64
        colors: (H*W, 3) uint8 RGB
        faces: (M, 3) int32, triangle vertex indices
    """
    H, W = depth.shape

    d = depth.astype(np.float64)
    if minmax_norm:
        d_min, d_max = d.min(), d.max()
        depth_m = (d - d_min) / (d_max - d_min) * max_depth_m if d_max - d_min > 1e-8 else np.zeros_like(d)
    else:
        # DAP output is in [0, 1] representing depth / 100m.
        depth_m = d * max_depth_m

    # Clip far-away points (set to 0 so they get filtered by the d > 1e-3 check)
    if clip_depth is not None and clip_depth > 0:
        depth_m[depth_m > clip_depth] = 0.0

    # Build pixel grid
    u = np.arange(W, dtype=np.float64)
    v = np.arange(H, dtype=np.float64)
    u, v = np.meshgrid(u, v)

    # ERP -> cartesian matching equilib convention:
    #   theta: u=0 -> -pi, u=W/2 -> 0, u=W -> pi
    #   phi: v=0 (top) -> -pi/2 (DOWN/ground), v=H (bottom) -> +pi/2 (UP/sky)
    #   right ERP (u=3W/4, theta=+pi/2) -> x = +d (right in standard viewer)
    theta = (u / W) * 2.0 * np.pi - np.pi
    phi = (0.5 - v / H) * np.pi  # standard ERP: top(v=0)=+pi/2 (sky/up), bottom(v=H)=-pi/2 (ground/down)
    d = depth_m.astype(np.float64)
    # x is negated to correct inside-out left-right flip of panoramic capture.
    x = -d * np.cos(phi) * np.sin(theta)
    y = d * np.sin(phi)
    z = d * np.cos(phi) * np.cos(theta)

    points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    colors = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB).reshape(-1, 3)

    # Build faces from pixel grid: each quad (r,c)-(r,c+1)-(r+1,c+1)-(r+1,c) -> 2 triangles
    # Vertex index at (r, c) = r * W + c
    r = np.arange(H - 1)
    c = np.arange(W - 1)
    r, c = np.meshgrid(r, c, indexing='ij')
    r = r.ravel()
    c = c.ravel()

    v0 = r * W + c
    v1 = r * W + (c + 1)
    v2 = (r + 1) * W + (c + 1)
    v3 = (r + 1) * W + c

    # Filter out faces with large depth discontinuities (stretched triangles at object edges).
    # depth_edge_thresh is an absolute threshold in meters.
    thresh = depth_edge_thresh
    d_flat = depth_m.ravel()

    # Triangle 1: v0-v1-v2
    ok1 = ((np.abs(d_flat[v0] - d_flat[v1]) < thresh) &
           (np.abs(d_flat[v1] - d_flat[v2]) < thresh) &
           (np.abs(d_flat[v0] - d_flat[v2]) < thresh) &
           (d_flat[v0] > 1e-3) & (d_flat[v1] > 1e-3) & (d_flat[v2] > 1e-3))

    # Triangle 2: v0-v2-v3
    ok2 = ((np.abs(d_flat[v0] - d_flat[v2]) < thresh) &
           (np.abs(d_flat[v2] - d_flat[v3]) < thresh) &
           (np.abs(d_flat[v0] - d_flat[v3]) < thresh) &
           (d_flat[v0] > 1e-3) & (d_flat[v2] > 1e-3) & (d_flat[v3] > 1e-3))

    tri1 = np.stack([v0[ok1], v2[ok1], v1[ok1]], axis=-1)
    tri2 = np.stack([v0[ok2], v3[ok2], v2[ok2]], axis=-1)
    faces = np.concatenate([tri1, tri2], axis=0).astype(np.int32)

    return points, colors, faces


def save_mesh_ply(path: str, points: np.ndarray, colors: np.ndarray, faces: np.ndarray):
    """Save triangle mesh as binary PLY."""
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
        # Vertices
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
        # Faces: each face is (uchar 3, int i0, int i1, int i2)
        fdtype = np.dtype([('n', 'u1'), ('v0', '<i4'), ('v1', '<i4'), ('v2', '<i4')])
        face_data = np.empty(NF, dtype=fdtype)
        face_data['n'] = 3
        face_data['v0'] = faces[:, 0]
        face_data['v1'] = faces[:, 1]
        face_data['v2'] = faces[:, 2]
        face_data.tofile(f)


def save_ply(path: str, points: np.ndarray, colors: np.ndarray):
    """Save point cloud as PLY file."""
    N = points.shape[0]
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(path, 'w') as f:
        f.write(header)
        for i in range(N):
            f.write(f"{points[i,0]:.6f} {points[i,1]:.6f} {points[i,2]:.6f} "
                    f"{colors[i,0]} {colors[i,1]} {colors[i,2]}\n")


def save_ply_binary(path: str, points: np.ndarray, colors: np.ndarray):
    """Save point cloud as binary PLY (much faster for large clouds)."""
    N = points.shape[0]
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    )
    with open(path, 'wb') as f:
        f.write(header.encode('ascii'))
        # Pack: 3 floats + 3 bytes per vertex
        dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                          ('r', 'u1'), ('g', 'u1'), ('b', 'u1')])
        vertices = np.empty(N, dtype=dtype)
        vertices['x'] = points[:, 0].astype(np.float32)
        vertices['y'] = points[:, 1].astype(np.float32)
        vertices['z'] = points[:, 2].astype(np.float32)
        vertices['r'] = colors[:, 0]
        vertices['g'] = colors[:, 1]
        vertices['b'] = colors[:, 2]
        vertices.tofile(f)


def main():
    parser = argparse.ArgumentParser(description="ERP depth map -> 3D point cloud")
    parser.add_argument("--image", required=True, help="Original ERP image (for color)")
    parser.add_argument("--depth_npy", required=True, help="Depth .npy file from inference")
    parser.add_argument("--max_depth", type=float, default=10.0, help="Assumed max depth in meters")
    parser.add_argument("--output", default="pointcloud.ply", help="Output PLY path")
    parser.add_argument("--ascii", action="store_true", help="Save as ASCII PLY (default: binary)")
    parser.add_argument("--mesh", action="store_true", help="Output triangle mesh instead of point cloud")
    parser.add_argument("--edge_thresh", type=float, default=1.0,
                        help="Depth edge threshold in meters: skip faces where adjacent depth diff exceeds this value")
    parser.add_argument("--clip_depth", type=float, default=None,
                        help="Optional max depth to clip (set to 0 to disable, default: no clipping)")
    parser.add_argument("--minmax_norm", action="store_true",
                        help="Use min-max normalization instead of direct scaling (for comparison)")
    args = parser.parse_args()

    # Load data
    depth = np.load(args.depth_npy)
    img_bgr = cv2.imread(args.image)
    if img_bgr is None:
        print(f"Cannot read image: {args.image}")
        sys.exit(1)

    # Resize depth to match image if needed
    H_img, W_img = img_bgr.shape[:2]
    H_dep, W_dep = depth.shape
    if (H_img, W_img) != (H_dep, W_dep):
        print(f"Resizing depth ({H_dep}x{W_dep}) to match image ({H_img}x{W_img})")
        depth = cv2.resize(depth, (W_img, H_img), interpolation=cv2.INTER_LINEAR)

    print(f"Image: {W_img}x{H_img}")
    print(f"Depth range: [{depth.min():.6f}, {depth.max():.6f}] -> scaled to [0, {args.max_depth}m]")

    os.makedirs(os.path.dirname(args.output) if os.path.dirname(args.output) else '.', exist_ok=True)

    if args.mesh:
        points, colors, faces = erp_depth_to_mesh(
            depth, img_bgr, max_depth_m=args.max_depth, depth_edge_thresh=args.edge_thresh,
            clip_depth=args.clip_depth, minmax_norm=args.minmax_norm)
        print(f"Mesh: {points.shape[0]} vertices, {faces.shape[0]} faces")
        save_mesh_ply(args.output, points, colors, faces)
    else:
        points, colors = erp_depth_to_pointcloud(depth, img_bgr, max_depth_m=args.max_depth,
                                                  clip_depth=args.clip_depth, minmax_norm=args.minmax_norm)
        print(f"Point cloud: {points.shape[0]} points")
        if args.ascii:
            save_ply(args.output, points, colors)
        else:
            save_ply_binary(args.output, points, colors)

    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
