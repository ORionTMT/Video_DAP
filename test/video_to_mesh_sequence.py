from __future__ import absolute_import, division, print_function

"""
One-click pipeline: ERP panorama video → per-frame depth → per-frame 3D mesh/point cloud.

Usage:
    # Mesh sequence
    python test/video_to_mesh_sequence.py \
        --video path/to/panorama.mp4 \
        --output_dir output/ \
        --max_depth 10 --clip_depth 8 --edge_thresh 0.5 --mesh

    # Point cloud sequence
    python test/video_to_mesh_sequence.py \
        --video path/to/panorama.mp4 \
        --output_dir output/ \
        --max_depth 10
"""

import os
import sys
import cv2
import torch
import yaml
import argparse
import numpy as np
import torch.nn as nn
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from networks.models import make
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from erp_to_pointcloud import (
    erp_depth_to_mesh,
    erp_depth_to_pointcloud,
    save_mesh_ply,
    save_ply_binary,
)


# ---------------------------------------------------------------
# Model
# ---------------------------------------------------------------

def load_model(config):
    model_path = os.path.join(config["load_weights_dir"], "model.pth")
    print(f"Loading model: {model_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(model_path, map_location=device)
    m = make(config["model"])
    if any(k.startswith("module") for k in state.keys()):
        m = nn.DataParallel(m)
    m = m.to(device)
    m.load_state_dict({k: v for k, v in state.items() if k in m.state_dict()}, strict=False)
    m.eval()
    print("Model loaded.\n")
    return m, device


def infer_raw(model, device, img_bgr_u8):
    m = model.module if isinstance(model, nn.DataParallel) else model
    return m.infer_image(img_bgr_u8).astype(np.float32)


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ERP panorama video → per-frame 3D mesh/point cloud")
    parser.add_argument("--video",       required=True,            help="Input ERP panorama video")
    parser.add_argument("--output_dir",  default="mesh_output",    help="Output directory")
    parser.add_argument("--config",      default="config/infer.yaml")
    parser.add_argument("--gpu",         default="0")

    # Depth inference
    parser.add_argument("--vis",         default="10m", choices=["10m", "100m"],
                        help="Visualization range for depth preview video")

    # 3D reconstruction
    parser.add_argument("--mesh",        action="store_true",
                        help="Output triangle mesh PLY (default: point cloud)")
    parser.add_argument("--max_depth",   type=float, default=10.0,
                        help="Scale factor: relative depth [0,1] → [0, max_depth] meters")
    parser.add_argument("--clip_depth",  type=float, default=None,
                        help="Discard points farther than this (meters). Default: no clip")
    parser.add_argument("--edge_thresh", type=float, default=1.0,
                        help="(Mesh only) Skip faces where adjacent depth difference exceeds this value in meters")

    # Frame selection
    parser.add_argument("--max_frames",  type=int,   default=None,
                        help="Process only first N frames (default: all)")
    parser.add_argument("--frame_step",  type=int,   default=1,
                        help="Process every Nth frame (default: 1 = every frame)")

    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"]    = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Load config + model
    with open(args.config) as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    model, device = load_model(config)

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open video: {args.video}")
        sys.exit(1)

    fps          = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video: {args.video}")
    print(f"  {W}x{H}, {fps:.1f} fps, {total_frames} frames")

    # Output dirs
    ply_dir      = os.path.join(args.output_dir, "meshes" if args.mesh else "pointclouds")
    npy_dir      = os.path.join(args.output_dir, "depth_npy")
    depth_vis_dir = os.path.join(args.output_dir, "depth_color")
    for d in [ply_dir, npy_dir, depth_vis_dir]:
        os.makedirs(d, exist_ok=True)

    # Depth preview video writer
    import matplotlib
    depth_video_path = os.path.join(args.output_dir, "depth_color.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(depth_video_path, fourcc, fps / args.frame_step, (W, H))

    processed = 0
    frame_idx = 0

    pbar = tqdm(total=total_frames, desc="Processing")
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        if frame_idx % args.frame_step == 0:
            # --- Depth inference ---
            pred = infer_raw(model, device, frame_bgr)

            # Save depth npy
            npy_path = os.path.join(npy_dir, f"{processed:06d}.npy")
            np.save(npy_path, pred)

            # Depth colorization for preview
            if args.vis == "10m":
                gray = np.clip(pred, 0, 0.1) * 10.0 * 255
            else:
                gray = np.clip(pred, 0, 1.0) * 255
            gray = gray.astype(np.uint8)
            colored = matplotlib.colormaps["Spectral"](gray.astype(np.float32) / 255.0)[..., :3]
            colored_bgr = cv2.cvtColor((colored * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            writer.write(colored_bgr)
            cv2.imwrite(os.path.join(depth_vis_dir, f"{processed:06d}.png"), colored_bgr)

            # --- 3D reconstruction ---
            ply_path = os.path.join(ply_dir, f"{processed:06d}.ply")
            if args.mesh:
                points, colors, faces = erp_depth_to_mesh(
                    pred, frame_bgr,
                    max_depth_m=args.max_depth,
                    depth_edge_thresh=args.edge_thresh,
                    clip_depth=args.clip_depth,
                )
                save_mesh_ply(ply_path, points, colors, faces)
            else:
                points, colors = erp_depth_to_pointcloud(
                    pred, frame_bgr,
                    max_depth_m=args.max_depth,
                    clip_depth=args.clip_depth,
                )
                save_ply_binary(ply_path, points, colors)

            processed += 1
            if args.max_frames and processed >= args.max_frames:
                break

        frame_idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer.release()

    kind = "meshes" if args.mesh else "point clouds"
    print(f"\nDone! {processed} {kind} saved.")
    print(f"  PLY files:    {ply_dir}/")
    print(f"  Depth NPYs:   {npy_dir}/")
    print(f"  Depth video:  {depth_video_path}")


if __name__ == "__main__":
    main()
