# Object Reconstruction under Occlusion with Generative Priors and Contact-induced Constraints

**ContactGen3D (IROS 2026)**

Minghan Zhu\*, Zhiyi Wang\*, Qihang Sun, Maani Ghaffari, Michael Posa

\* Equal contribution

[arXiv](https://arxiv.org/abs/2512.05079) | [Project page](https://contactgen3d.github.io/)

<p align="center">
  <img src="asset/overview.png" width="480">
</p>

## Abstract

Object geometry is key information for robot manipulation. Yet, object
reconstruction is a challenging task because camera observations are partial due
to occlusions. The scene may not offer the flexibility for a robot to alter its
viewpoint to obtain a full observation of the object of interest. In this paper,
we leverage two extra sources of information to reduce the ambiguity of vision
signals under occlusion. First, generative models learn priors of the shapes of
commonly seen objects, allowing us to make reasonable guesses of the unseen part
of geometry. Second, contact information, which can be obtained from videos and
physical interactions, provides sparse constraints on the boundary of the
geometry. We combine the two sources of information through contact-guided 3D
generation. The guidance formulation is inspired by drag-based generative image
editing. We explore different guidance strategies and highlight the importance
of short gradient paths for guided generation. Experiments on synthetic and
real-world data show that our approach improves the object reconstruction
compared to pure 3D generation and contact-based optimization methods.

## This Repository

This repository is a self-contained ContactGen3D demo workspace. It exposes the public inference path for:

- baseline generation (unguided Amodal3R)
- feature-space contact guidance

## Demo Data

The demo uses one object from the Google Scanned Objects (GSO) dataset,
`Wilton_PreCut_Parchment_Sheets_10_x_15_24_sheets`. The image list is
`demo/image_list.csv` and the data is under `demo/`.

## Quick Start

Set up the environment and checkpoints as described in `SETUP.md`.

Run the baseline:

```bash
bash scripts/run_baseline.sh
```

Run feature-space guidance:

```bash
bash scripts/run_feature_guidance.sh
```

Run both:

```bash
bash scripts/run_demo.sh
```

Outputs are written under:

- `outputs/baseline`
- `outputs/baseline_imgs`
- `outputs/feature_guidance`
- `outputs/feature_guidance_imgs`

## Documentation

- `SETUP.md`: environment, dependencies, checkpoints, and smoke tests.
- `demo/DEMO.md`: demo data, file formats, and script parameters.
- `internal_methods/REPRODUCE.md`: scripts for the voxel-space and latent-space
  guidance compared in the paper.

## Citation

```bibtex
@inproceedings{zhu2026contactgen3d,
  title     = {Object Reconstruction under Occlusion with Generative Priors and Contact-induced Constraints},
  author    = {Zhu, Minghan and Wang, Zhiyi and Sun, Qihang and Ghaffari, Maani and Posa, Michael},
  booktitle = {2026 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)},
  year      = {2026}
}
```

## License

This repository is released for non-commercial use only. See `LICENSE`.

The code builds on [Amodal3R](https://github.com/Sm0kyWu/Amodal3R),
[TRELLIS](https://github.com/microsoft/TRELLIS), and
[Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
among others. The licenses of all third-party code, data, and pretrained models
are listed in `LICENSE`, with full texts under `licenses/`.
