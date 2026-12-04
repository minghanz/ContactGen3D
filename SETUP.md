# Setup

## Requirements

- NVIDIA GPU (tested on an NVIDIA A40)
- CUDA 12.1 with `nvcc`
- GCC 9 to 12
- conda

## Installation

```bash
conda create -n contactgen3d python=3.10 -y
conda activate contactgen3d
pip install -r requirements.txt
pip install --no-build-isolation "git+https://github.com/graphdeco-inria/diff-gaussian-rasterization.git@59f5f77e3ddbac3ed9db93ec2cfe99ed6c5d121d"
```

## Checkpoints

Model weights are downloaded automatically on the first run.

## Repository Layout

```text
.
|-- README.md
|-- SETUP.md
|-- LICENSE
|-- inference_gso.py            entry point
|-- contactgen3d/               modules used by inference_gso.py
|-- amodal3r/                   Amodal3R / TRELLIS model code
|-- scripts/
|   |-- run_baseline.sh
|   |-- run_feature_guidance.sh
|   `-- run_demo.sh
|-- demo/
|   |-- DEMO.md
|   |-- image_list.csv
|   |-- image_list_oracle.csv
|   |-- gso/                    input images, masks, and camera metadata
|   |-- contact_points/         contact point JSON files
|   `-- tools/                  script for generating the augmented input
|-- internal_methods/
`-- outputs/
```

## Smoke Test

```bash
bash scripts/run_demo.sh
```

Expected output directories:

```text
outputs/baseline
outputs/baseline_imgs
outputs/feature_guidance
outputs/feature_guidance_imgs
```
