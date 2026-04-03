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
    --edge_thresh 0.5 \
    --mesh

# Point cloud instead of mesh (faster, no --mesh flag)
python test/video_to_mesh_sequence.py \
    --video path/to/panorama.mp4 \
    --output_dir pc_output \
    --max_depth 100 \
    --clip_depth 10
```

Key arguments:
- `--max_depth`: scale factor mapping relative depth [0,1] to meters. Use `100` for outdoor, adjust for indoor.
- `--clip_depth`: discard points farther than this (meters). `10` works well for most outdoor scenes.
- `--edge_thresh`: skip mesh faces where adjacent vertices differ by more than `edge_thresh × max_depth` (reduces stretched faces at depth edges). Default `0.5`.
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

Convert a single ERP image + its depth map to a 3D point cloud (`.ply`):

```bash
# Point cloud
python test/erp_to_pointcloud.py \
  --image path/to/image.png \
  --depth_npy output/depth_npy/000001.npy \
  --max_depth 10 \
  --output output/pointcloud.ply

# Triangle mesh (add --mesh)
python test/erp_to_pointcloud.py \
  --image path/to/image.png \
  --depth_npy output/depth_npy/000001.npy \
  --max_depth 10 \
  --mesh \
  --edge_thresh 0.5 \
  --clip_depth 8 \
  --output output/mesh.ply
```

Key arguments:
- `--max_depth`: scale factor mapping relative depth [0,1] to meters (e.g. `10` → 0–10 m)
- `--clip_depth`: discard points farther than this distance in meters (removes noisy far background)
- `--edge_thresh`: skip triangles where adjacent depth values differ by more than this fraction of `max_depth` (reduces stretched faces at object edges)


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

