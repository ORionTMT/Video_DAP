from __future__ import absolute_import, division, print_function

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
import matplotlib


def colorize_depth_fixed(depth_u8: np.ndarray, cmap: str = "Spectral") -> np.ndarray:
    disp = depth_u8.astype(np.float32) / 255.0
    colored = matplotlib.colormaps[cmap](disp)[..., :3]
    colored = (colored * 255).astype(np.uint8)
    return np.ascontiguousarray(colored)


def load_model(config):
    model_path = os.path.join(config["load_weights_dir"], "model.pth")
    print(f"Loading model weights from: {model_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    state = torch.load(model_path, map_location=device)

    m = make(config["model"])
    if any(k.startswith("module") for k in state.keys()):
        m = nn.DataParallel(m)

    m = m.to(device)
    m_state = m.state_dict()
    m.load_state_dict({k: v for k, v in state.items() if k in m_state}, strict=False)
    m.eval()

    print("Model loaded successfully.\n")
    return m, device


def infer_raw(model, device, img_bgr_u8: np.ndarray) -> np.ndarray:
    """
    img_bgr_u8: HWC uint8 BGR (as read by cv2.imread / VideoCapture)
    return: pred float32 (H,W), metric depth
    """
    m = model.module if isinstance(model, nn.DataParallel) else model
    pred = m.infer_image(img_bgr_u8)
    return pred.astype(np.float32)


def pred_to_vis(pred: np.ndarray, vis_range: str = "100m", cmap: str = "Spectral"):
    if vis_range == "100m":
        pred_clip = np.clip(pred, 0.0, 1.0)
        depth_gray = (pred_clip * 255).astype(np.uint8)
    elif vis_range == "10m":
        pred_clip = np.clip(pred, 0.0, 0.1)
        depth_gray = (pred_clip * 10.0 * 255).astype(np.uint8)
    else:
        raise ValueError(f"Unknown vis_range: {vis_range} (use '100m' or '10m')")

    depth_color = colorize_depth_fixed(depth_gray, cmap=cmap)
    return depth_gray, depth_color


def main():
    parser = argparse.ArgumentParser(description="Video panorama depth inference")
    parser.add_argument("--config", default="config/infer.yaml")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output", default="video_output", help="Output directory")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--vis", default="100m", choices=["100m", "10m"])
    parser.add_argument("--cmap", default="Spectral")
    parser.add_argument("--save_frames", action="store_true", help="Also save individual frame PNGs and NPYs")
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Load config and model
    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    print("Config loaded.")

    model, device = load_model(config)

    # Open input video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Cannot open video: {args.video}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Input video: {args.video}")
    print(f"  Resolution: {width}x{height}, FPS: {fps}, Frames: {total_frames}")

    os.makedirs(args.output, exist_ok=True)

    # Setup output video writers
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    gray_video_path = os.path.join(args.output, f"{video_name}_depth_gray.mp4")
    color_video_path = os.path.join(args.output, f"{video_name}_depth_color.mp4")
    sidebyside_video_path = os.path.join(args.output, f"{video_name}_sidebyside.mp4")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer_gray = cv2.VideoWriter(gray_video_path, fourcc, fps, (width, height), isColor=False)
    writer_color = cv2.VideoWriter(color_video_path, fourcc, fps, (width, height), isColor=True)
    writer_sbs = cv2.VideoWriter(sidebyside_video_path, fourcc, fps, (width * 2, height), isColor=True)

    if args.save_frames:
        frames_dir = os.path.join(args.output, "frames")
        npy_dir = os.path.join(args.output, "depth_npy")
        gray_dir = os.path.join(args.output, "depth_gray")
        color_dir = os.path.join(args.output, "depth_color")
        for d in [frames_dir, npy_dir, gray_dir, color_dir]:
            os.makedirs(d, exist_ok=True)

    # Process frames
    idx = 0
    pbar = tqdm(total=total_frames, desc="Processing video")
    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        pred = infer_raw(model, device, frame_bgr)
        depth_gray, depth_color_rgb = pred_to_vis(pred, vis_range=args.vis, cmap=args.cmap)
        depth_color_bgr = cv2.cvtColor(depth_color_rgb, cv2.COLOR_RGB2BGR)

        # Write to video
        writer_gray.write(depth_gray)
        writer_color.write(depth_color_bgr)

        # Side-by-side: original | depth color
        sbs = np.concatenate([frame_bgr, depth_color_bgr], axis=1)
        writer_sbs.write(sbs)

        # Optionally save individual frames
        if args.save_frames:
            fname = f"{idx:06d}"
            cv2.imwrite(os.path.join(frames_dir, f"{fname}.png"), frame_bgr)
            np.save(os.path.join(npy_dir, f"{fname}.npy"), pred)
            cv2.imwrite(os.path.join(gray_dir, f"{fname}.png"), depth_gray)
            cv2.imwrite(os.path.join(color_dir, f"{fname}.png"), depth_color_bgr)

        idx += 1
        pbar.update(1)

    pbar.close()
    cap.release()
    writer_gray.release()
    writer_color.release()
    writer_sbs.release()

    print(f"\nDone! Processed {idx} frames.")
    print(f"  Gray depth video:      {gray_video_path}")
    print(f"  Color depth video:     {color_video_path}")
    print(f"  Side-by-side video:    {sidebyside_video_path}")
    if args.save_frames:
        print(f"  Frame PNGs:            {frames_dir}/")
        print(f"  Depth NPYs:           {npy_dir}/")


if __name__ == "__main__":
    main()
