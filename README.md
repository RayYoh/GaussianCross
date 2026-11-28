<div align="center">

# GaussianCross: Cross-modal Self-supervised 3D Representation Learning via Gaussian Splatting
ACM MM2025

[Lei Yao](https://rayyoh.github.io/), [Yi Wang](https://wangyintu.github.io/), [Yi Zhang](https://cindy0725.github.io/), [Moyun Liu](https://lmomoy.github.io/), [Lap-Pui Chau](https://www.eie.polyu.edu.hk/~lpchau/)

<a href="https://arxiv.org/abs/2508.02172"><img src='https://img.shields.io/badge/arXiv-2508.02172-b31b1b.svg'></a>
<a href="https://rayyoh.github.io/GaussianCross/"><img src='https://img.shields.io/badge/Project-Page-Green'></a>
<a href="https://github.com/pre-commit/pre-commit"><img src="https://img.shields.io/badge/-Python_3.8-blue?logo=python&logoColor=white">
<a href="https://huggingface.co/RayYoh/GaussianCross"><img src="https://img.shields.io/badge/Weights-grey?style=plastic&logo=huggingface&logoColor=yellow">
<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray">

![image](./assets/teaser.png)

</div>

**We have released the full GaussianCross training code. We will release a PTv3-based version of GaussianCross soon.**

## :memo: To-Do List
- [x] Environment installation instructions.
- [x] Instructions for processing (pretraining) dataset.
- [x] Processing (pretraining part) code.
- [x] Release downstream training configs.
- [x] Release trained weights and experiment record.
- [x] Release pretraining code.

## 🌟 Pipeline
![image](./assets/pepeline.png)


## Installation

Run these commands from the repository root with Conda and `nvcc` available.

```bash
conda create -n GaussianCross --override-channels -c conda-forge python=3.10 pip sparsehash
conda activate GaussianCross

python -m pip install -r requirements.txt
```

Build the CUDA extensions.

```bash
cuda_nvcc="$(command -v nvcc)"
export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$cuda_nvcc")")")"
export CPATH="$CONDA_PREFIX/include${CPATH:+:$CPATH}"

python -m pip install --no-build-isolation --no-deps ./libs/pointops ./libs/pointgroup_ops
```

## Data Preprocessing

### ScanNet V2 and ScanNet200

Place the raw `scans/` and `scans_test/` directories under `data/scannet_raw/`, including the meshes, available annotations, and `.sens` recordings. Run the commands from the repository root. [ScanNet download](https://github.com/ScanNet/ScanNet#scannet-data)

```bash
SCANNET_TOOLS=pointcept/datasets/preprocessing/scannet

# Process point clouds and labels.
python "$SCANNET_TOOLS/preprocess_scannet.py" \
    --dataset_root data/scannet_raw --output_root data/scannet

# Export RGB-D frames, camera poses, and intrinsics.
mkdir -p data/scannet/rgbd
PYTHONPATH=. python "$SCANNET_TOOLS/reader.py" \
    --dataset_root data/scannet_raw --output_root data/scannet/rgbd \
    --export_color --export_depth --export_pose --export_intrinsic

# Generate the pretraining metadata.
python "$SCANNET_TOOLS/generate_metadata_sub.py" \
    --dataset_root data/scannet --rgbd_root data/scannet/rgbd
```

Point clouds are saved in `data/scannet/{train,val,test}/`, RGB-D frames in `data/scannet/rgbd/`, and metadata in `data/scannet/metadata/{train,val,test}/`.

### S3DIS

Place the preprocessed S3DIS dataset in `data/s3dis/`. [Pointcept preprocessing](https://github.com/Pointcept/Pointcept#s3dis)

## 🚀 Training
Same to [Pointcept](https://github.com/Pointcept/Pointcept), the training process is based on configs in `configs` folder. The training scripts will create an experiment folder in `exp` and backup essential code in the experiment folder. Training config, log file, tensorboard, and checkpoints will also be saved during the training process.

### ScanNet pretraining

Run the paper configuration after preparing the ScanNet point clouds and RGB-D metadata.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet -c pretrain-gaussiancross-spunet -n gaussiancross-pretrain
```

### Downstream tasks

Download the pretrained backbone to the repository root. [GaussianCross SpUNet weights](https://huggingface.co/RayYoh/GaussianCross/resolve/main/gaussiancross-spunet.pth)

**ScanNet V2**
```bash
# Load the pretrained model
WEIGHT="gaussiancross-spunet.pth"

# Linear Probing
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet -c semseg-spunet-base-lin -n semseg-spunet-base-lin -w "$WEIGHT"
# Semantic Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet -c semseg-spunet-base -n semseg-spunet-base -w "$WEIGHT"
# Instance Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet -c insseg-pg-spunet-base -n insseg-pg-spunet-base -w "$WEIGHT"
# Limited-annotation evaluation
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet -c semseg-spunet-efficient-la20 -n semseg-spunet-efficient-la20 -w "$WEIGHT"
```

**ScanNet200**
```bash
# Linear Probing
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet200 -c semseg-spunet-base-lin -n semseg-spunet-base-lin -w "$WEIGHT"
# Semantic Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet200 -c semseg-spunet-base -n semseg-spunet-base -w "$WEIGHT"
# Instance Segmentation
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d scannet200 -c insseg-pg-spunet-base -n insseg-pg-spunet-base -w "$WEIGHT"
```

**S3DIS**
```bash
# Linear Probing (Area 5)
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d s3dis -c semseg-spunet-base-lin -n semseg-spunet-base-lin -w "$WEIGHT"
# Semantic Segmentation (Area 5)
CUDA_VISIBLE_DEVICES=0,1,2,3 sh scripts/train.sh -g 4 -d s3dis -c semseg-spunet-base -n semseg-spunet-base -w "$WEIGHT"
```

## :books: License

This repository is released under the [MIT license](LICENSE).

## :clap: Acknowledgement
The research work was conducted in the JC STEM Lab of Machine Learning and Computer Vision funded by The Hong Kong Jockey Club Charities Trust.

Our code is primarily built upon [Pointcept](https://github.com/Pointcept/Pointcept), [Ponder V2](https://github.com/OpenGVLab/PonderV2) and [gsplat](https://github.com/nerfstudio-project/gsplat).

## Citation

```bibtex
@inproceedings{yao2025gaussiancross,
  author = {Yao, Lei and Wang, Yi and Zhang, Yi and Liu, Moyun and Chau, Lap-Pui},
  title = {{GaussianCross}: Cross-modal Self-supervised {3D} Representation Learning via Gaussian Splatting},
  booktitle = {Proceedings of the 33rd ACM International Conference on Multimedia},
  year = {2025},
  pages = {6500--6509},
  doi = {10.1145/3746027.3754773}
}
```