# NSPAR-NCST

NSPAR-NCST estimates camera poses and reconstructs a non-cooperative spacecraft from a calibrated RGB-D sequence. A mapping process fits a hash-encoded neural radiance field using RGB and depth. A tracking process estimates poses from direct photometric constraints and the learned color field. The tracker starts from the first ground-truth pose. [Paper](https://doi.org/10.1016/j.ast.2025.111010) · [Project](https://dazhuang-yang.github.io/) · [SPARD](https://github.com/DazhuangYang/SPARD)

Welcome to fork and star it! :tada: :tada: :tada:

This release candidate uses the recovered feature-conditioned CUDA implementation. Its saved configuration differs from the paper in several settings, including the tracking schedule and hash-table size. The original runs lack the information needed to associate a source revision and complete configuration with each paper table.

## Requirements and installation

The reference runtime for this checkout is Linux x86-64, Python 3.8.20, PyTorch 2.1.2+cu118, torchvision 0.16.2+cu118, CUDA Toolkit 11.8 and GCC/G++ 9.4. Validation used Ubuntu 20.04, driver 535.54.03 and a 24 GiB RTX 4090. Use a single visible GPU with a CUDA development toolkit, a C++ compiler and Ninja. The mapper places its occupancy grid and projected keyframe features on the GPU. Host memory and shared memory also grow with resolution and sequence length. A minimum memory specification has not been measured.

From the repository root, with a CUDA 11.8 toolkit on your path, run the following in Bash. The first command creates an isolated Python environment. The native extensions need the installed PyTorch headers when they build.

```bash
conda create -n nspar python=3.8.20 pip -y
conda activate nspar
export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
nvcc --version
python -m pip install setuptools==75.1.0 wheel==0.45.1 ninja==1.11.1.3
python -m pip install --index-url https://download.pytorch.org/whl/cu118 \
    --extra-index-url https://pypi.org/simple torch==2.1.2+cu118 torchvision==0.16.2+cu118
python -m pip install --no-build-isolation \
    -f https://data.pyg.org/whl/torch-2.1.0+cu118.html -r requirements.txt
python -m pip install --no-build-isolation \
    'git+https://github.com/NVlabs/tiny-cuda-nn.git@c91138bcd4c6877c8d5e60e483c0581aafc70cce#subdirectory=bindings/torch'
python -m pip install --no-build-isolation ./src/cuda
python -c 'import torch, tinycudann, ydz_vren; print(torch.__version__, torch.cuda.get_device_name())'
```

The build needs Git for tiny-cuda-nn and its submodules. The bindings detect the visible GPU by default. The reference build used `TCNN_CUDA_ARCHITECTURES=86` for tiny-cuda-nn on the RTX 4090. OpenCV and Open3D on a headless Linux installation may also need the system GL and GLib libraries. Set `CUDA_VISIBLE_DEVICES` before launching to select a GPU. The CUDA wrappers default to synchronous launches (`CUDA_LAUNCH_BLOCKING=1`), as in the source. Only the optional RepViT encoder needs `python -m pip install timm==1.0.19`. [tiny-cuda-nn bindings](https://github.com/NVlabs/tiny-cuda-nn/tree/c91138bcd4c6877c8d5e60e483c0581aafc70cce/bindings/torch) · [torch-scatter wheels](https://data.pyg.org/whl/torch-2.1.0%2Bcu118.html)

## Quick start

This example generates 12 small RGB-D frames, a known trajectory and a short optimization schedule. All files go into a new temporary directory. The example uses torchvision's ImageNet ResNet-34 weights, which torchvision downloads on first use. The default research model requires the separate fine-tuned weights described below. [torchvision ResNet-34](https://docs.pytorch.org/vision/0.16/models/generated/torchvision.models.resnet34.html)

```bash
work_dir="$(mktemp -d)"
python examples/make_synthetic.py "$work_dir/sequence"
python main.py --config "$work_dir/sequence/smoke.yaml" --prepare-only --output "$work_dir/prepared"
MPLBACKEND=Agg python main.py --config "$work_dir/sequence/smoke.yaml" --output "$work_dir/run"
python -m src.evaluate "$work_dir/run"
```

The preparation command reads the raw frames, transforms the trajectory and fuses a reference cloud on CPU. The GPU run also writes pose CSVs, initial and final decoder states, RGB-D comparisons and the mapped point cloud. Each invocation requires a new output directory. The original stopping conditions process a prefix of the sequence. For the 12-frame example with mapping every five frames, the exported trajectory covers frames 0–7 and the mapper visits frames 0 and 5.

## Data and weights

Obtain SPARD from the authors' dataset page or render a sequence using their Unreal Engine project. Supply the calibrated bounds and trajectory for the chosen scene. Data and weights have separate distribution terms. [SPARD dataset](https://drive.google.com/drive/folders/1w16AACVh-1RRXbIkOZE7XNZL1KqBN9GN) · [SPARD UE project](https://github.com/DazhuangYang/SPARD)

```text
sequence/
  cam_info.yaml
  traj.txt
  color/0000.jpg   ...
  depth/0000.exr   ...
```

Synthetic data uses JPEG color and the EXR float channel `FinalImageMovieRenderQueue_WorldDepth.R`. EXR depth is divided by `cam.depth_scale` to obtain metres. Real data uses PNG color and single-channel float32 TIFF depth already in metres. Select it with `real: true` in the camera file or `--format real`. Colors and depths are paired in lexicographic order. Zero-pad filenames and provide one pose row per pair. The loader resizes color to the depth image and expects the calibrated resolution to match depth.

Each line of `traj.txt` contains values in the order X, Y, Z, pitch, yaw and roll. The loader reads by position, including Unreal logs labelled `X Y Z P Y R`. Translations are in centimetres and angles are in degrees. The loader applies the Unreal-to-camera axis conversion, subtracts the centre of the scene bounds and divides translations and metric depth by the largest side of the bounding box.

Use scene-specific intrinsics and axis-aligned bounds in metres. The loader builds the reference cloud from clean raw frames. With the default configuration it uses clean RGB for a fresh sequence and the recorded `color_blur50.pth` when the original sequence also contains `color.pth`. Use `--blur-length 0` for clean RGB. For a positive length the loader uses a matching cache if present, or applies horizontal motion blur to the raw frames. The run configuration records which source was used.

The feature-conditioned configuration uses a complete five-class torchvision ResNet-34 state dictionary. The expected filename in the research workspace was `finetune34-1.pth`. Its SHA-256 is `30dc8601ae0539b858bb21da0efecc0e9831f5501b646f5d672ab9519b14d11b`. Supply an authorized copy with `--encoder-weights`. A public distribution for this file has not been verified. The paper describes ImageNet initialization followed by spacecraft-domain fine-tuning. The ImageNet-only option is an explicit comparison with different features. [Paper, section 3.3.2](https://doi.org/10.1016/j.ast.2025.111010)

## Run on your data

From the repository root, set the paths to your RGB-D sequence and encoder weights. Use a new output directory for each run.

```bash
MPLBACKEND=Agg python main.py --input /path/to/sequence \
    --encoder-weights /path/to/finetune34-1.pth --blur-length 0 --output output/clean
python -m src.evaluate output/clean
```

To track and map through the last input frame with lower learning rates, add `--config configs/both-full.yaml` to the run command. Use `configs/map-full.yaml` to lower only the mapping rate, or `configs/depth-full.yaml` to also check each tracking proposal against consecutive measured depth maps. The depth-assisted run records the selected pose source per frame in `csv_data/depth_tracking.csv`.

The run saves the estimated trajectory in `output/clean/csv_data/estimate_c2w.csv` and the point cloud in `output/clean/mapped_scene.ply`. To render frame 3, load the saved checkpoint.

```bash
MPLBACKEND=Agg python main.py --config output/clean/config.yaml \
    --render-checkpoint output/clean/scene_end.pkl --view-frame 3 --output output/view-3
```

## Citation

```citation
@article{Yang2026NeRF,
  title={NeRF-based simultaneous pose estimation and 3D reconstruction for non-cooperative space target},
  author={Yang, Dazhuang and Zhang, Yizhai and Yu, Ge and Jiao, Jiafu and Huang, Panfeng and Wang, Binglu},
  journal={Aerospace Science and Technology},
  volume={168},
  pages={111010},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.ast.2025.111010}
}   
```

The destination repository carries the Apache License 2.0. 
