<h1 align="center">
[CVPR 2026] Depth Any Panoramas:<br>
A Foundation Model for Panoramic Depth Estimation
</h1>


<p align="center">
  <a href="https://linxin0.github.io"><b>Xin Lin</b></a> ·
  <a href="#"><b>Meixi Song</b></a> ·
  <a href="#"><b>Dizhe Zhang</b></a> ·
  <a href="#"><b>Wenxuan Lu</b></a> ·
  <a href="https://haodong2000.github.io"><b>Haodong Li</b></a>
  <br>
  <a href="#"><b>Bo Du</b></a> ·
  <a href="#"><b>Ming-Hsuan Yang</b></a> ·
  <a href="#"><b>Truong Nguyen</b></a> ·
  <a href="http://luqi.info"><b>Lu Qi</b></a>
</p>


<p align="center">
  <a href='https://arxiv.org/abs/2512.16913'><img src='https://img.shields.io/badge/arXiv-Paper-red?logo=arxiv&logoColor=white' alt='arXiv'></a>
  <a href='https://insta360-research-team.github.io/DAP_website/'><img src='https://img.shields.io/badge/Project_Page-Website-green?logo=insta360&logoColor=white' alt='Project Page'></a>
  <a href=''><img src='https://img.shields.io/badge/%F0%9F%93%88%20Hugging%20Face-Dataset-yellow'></a>
  <a href='https://huggingface.co/spaces/Insta360-Research/DAP'><img src='https://img.shields.io/badge/🚀%20Hugging%20Face-Demo-orange'></a>
</p>

![teaser](assets/depth_teaser2_00.png)



## 🔨 Installation

Clone the repo first:

```Bash
git clone https://github.com/Insta360-Research-Team/DAP
cd DAP
```

(Optional) Create a fresh conda env:

```Bash
conda create -n dap python=3.12
conda activate dap
```

Install necessary packages (torch > 2):

```Bash
# pytorch (select correct CUDA version, we test our code on torch==2.7.1 and torchvision==0.22.1)
pip install torch==2.7.1 torchvision==0.22.1

# other dependencies
pip install -r requirements.txt
```

## 🖼️ Dataset

The training dataset will be open soon.


## 🤝 Pre-trained model

Please download the pretrained model: https://huggingface.co/Insta360-Research/DAP-weights


## 📒 Inference

### Single image

```bash
# Create a text file listing image paths (one per line)
echo "path/to/your/image.png" > datasets/test.txt

python test/infer.py --txt datasets/test.txt --output output/ --vis 10m
```

Output: `output/depth_npy/`, `output/depth_vis_gray_10m/`, `output/depth_vis_color_10m/`

### Panorama video

Run depth estimation on every frame of an ERP panorama video:

```bash
python test/infer_video.py \
  --video path/to/panorama.mp4 \
  --output video_depth_output \
  --vis 10m
```

Output:
- `video_depth_output/depth_npy/` — per-frame `.npy` depth arrays
- `video_depth_output/depth_video_gray.mp4` — grayscale depth video
- `video_depth_output/depth_video_color.mp4` — colorized depth video
- `video_depth_output/side_by_side.mp4` — RGB + depth side-by-side

Add `--save_frames` to also save per-frame PNGs.

### Panorama video → per-frame 3D mesh/point cloud sequence

One-click pipeline: runs depth inference on every frame and outputs a `.ply` file per frame.

```bash
# Outdoor scene (recommended)
python test/video_to_mesh_sequence.py \
    --video path/to/panorama.mp4 \
    --output_dir mesh_output \
    --max_depth 100 \
    --clip_depth 10 \
    --edge_thresh 1.0 \
    --mesh

# Point cloud instead of mesh (faster, no --mesh flag)
python test/video_to_mesh_sequence.py \
    --video path/to/panorama.mp4 \
    --output_dir pc_output \
    --max_depth 100 \
    --clip_depth 10
```

Key arguments:
- `--max_depth`: depth scale in meters. The model outputs values in `[0, 1]` representing `depth / 100 m`, so use `100` to recover metric depth. Reduce for indoor scenes (e.g. `10`).
- `--clip_depth`: discard points farther than this distance in meters. Recommended: `10` for outdoor, `3`–`5` for indoor.
- `--edge_thresh`: absolute depth difference threshold in **meters**. Mesh faces whose vertices differ by more than this value are discarded to avoid stretched "flying pixel" artifacts at depth edges. Default `1.0` m; use `0.3`–`0.5` for indoor scenes.
- `--mesh`: output triangle mesh PLY. Without this flag, outputs binary point cloud PLY.
- `--max_frames N`: process only the first N frames.
- `--frame_step N`: process every Nth frame (e.g. `2` = half the frames, twice as fast).

Output structure:
```
mesh_output/
  meshes/           ← 000000.ply, 000001.ply, ... (one per frame)
  depth_npy/        ← 000000.npy, 000001.npy, ... (raw depth arrays)
  depth_color/      ← per-frame colorized depth PNGs
  depth_color.mp4   ← colorized depth preview video
```

### Single image → 3D point cloud or mesh

Extract a single frame and convert to a 3D mesh:

```bash
# Step 1: extract frame (e.g. frame 10, 0-indexed)
ffmpeg -i panorama.mp4 -vf "select=eq(n\,9)" -vframes 1 frame_010.png

# Step 2: estimate depth
echo "$(pwd)/frame_010.png" > /tmp/frame_list.txt
python test/infer.py --txt /tmp/frame_list.txt --output frame_depth --vis 100m

# Step 3: convert to mesh
python test/erp_to_pointcloud.py \
  --image frame_010.png \
  --depth_npy frame_depth/depth_npy/000001.npy \
  --max_depth 100 \
  --clip_depth 10 \
  --mesh \
  --edge_thresh 1.0 \
  --output frame_mesh.ply

# Point cloud only (no --mesh)
python test/erp_to_pointcloud.py \
  --image frame_010.png \
  --depth_npy frame_depth/depth_npy/000001.npy \
  --max_depth 100 \
  --clip_depth 10 \
  --output frame_pointcloud.ply
```

Key arguments:
- `--max_depth`: depth scale in meters (`100` recovers metric depth from the model's `[0,1]` output)
- `--clip_depth`: discard points farther than this distance in meters
- `--edge_thresh`: absolute depth edge threshold in **meters** — skip mesh triangles where adjacent pixels differ by more than this value (reduces "flying pixel" artifacts at object boundaries)
- `--minmax_norm`: use per-frame min-max normalization instead of direct scaling (stretches the depth range to fill `[0, max_depth]`; useful for comparison or when metric scale is not needed)


## 🚀 Evaluation


```Bash
python test/eval.py 
```




## 🤝 Acknowledgement

We appreciate the open source of the following projects:

* [PanDA](https://caozidong.github.io/PanDA_Depth/)
* [Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2)


## Citation
```
@article{lin2025dap,
          title={Depth Any Panoramas: A Foundation Model for Panoramic Depth Estimation},
          author={Lin, Xin and Song, Meixi and Zhang, Dizhe and Lu, Wenxuan and Li, Haodong and Du, Bo and Yang, Ming-Hsuan and Nguyen, Truong and Qi, Lu},
          journal={arXiv},
          year={2025}
        }
```

