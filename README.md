<div align="center">

# SUV: Future Scene Understanding as Video Generation for End-to-End Driving

<p>
  <a href="https://arxiv.org/abs/2608.03084"><img src="assets/arxiv_logo.png" alt="arXiv" height="18"> arXiv</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="https://huggingface.co/ASH-2046/SUV">🤗 Model Zoo</a>
  &nbsp;&nbsp;•&nbsp;&nbsp;
  <a href="#evaluation">🚗 Evaluation</a>
</p>

</div>

## 🔥 News

- **[2026.12.14]** 🚗 In a new [HUGSIM closed-loop evaluation](#hugsim), SUV achieved an **HD-Score of 0.439** across all **436 scenarios** using one front camera.
- **[2026.12.13]** 🚀 We released the [NAVSIM training code and configurations](#training) and the [SAM 3 and DA3 labeling pipeline](experiments/labeling/README.md).
- **[2026.11]** 🎉 SUV was accepted at **AAAI 2027**!
- **[2026.08]** We released the [paper](https://arxiv.org/abs/2608.03084), [pretrained checkpoint](https://huggingface.co/ASH-2046/SUV), inference code, and [NAVSIM v1/v2 evaluation scripts](#evaluation).

<p align="center">
  <img src="assets/suv_teaser.png" alt="SUV overview" width="82%">
</p>

SUV formulates future scene understanding as video generation for end-to-end
driving. A shared video expert generates future RGB, segmentation, relative
depth, and instance-track streams, while an action expert attends to their
latent tokens to predict the ego trajectory. The model uses one front camera
and does not rely on candidate-trajectory selection.

## Authors

> - [Yibo Yuan](https://scholar.google.com/citations?user=ZimfkbYAAAAJ), [Jiacheng Fu](https://scholar.google.com/citations?user=-xnJpxsAAAAJ), [Jiangtong Zhu](https://scholar.google.com/citations?user=23Sy-mAAAAAJ), [Yi Li](https://scholar.google.com/citations?user=qGsK180AAAAJ), [Jianhua Han](https://scholar.google.com/citations?user=OEPMQEMAAAAJ), [Meng Tian](https://scholar.google.com/citations?user=btzoGAQAAAAJ), Zhuohan Liu, [Zhiwei Xiong](https://scholar.google.com/citations?user=Snl0HPEAAAAJ), [Hang Xu](https://scholar.google.com/citations?user=J_8TX6sAAAAJ), [Jianwu Fang](https://scholar.google.com/citations?user=hr8eDYsAAAAJ), and [Jianru Xue](https://scholar.google.com/citations?user=-qenJysAAAAJ)
> - **Paper:** [arXiv:2608.03084](https://arxiv.org/abs/2608.03084) | [PDF](https://arxiv.org/pdf/2608.03084)
> - If you have any questions, please feel free to contact: *Yibo Yuan* ([Yyb_XJTU@stu.xjtu.edu.cn](mailto:Yyb_XJTU@stu.xjtu.edu.cn)).

## Table of Contents

- [Method](#method)
- [Qualitative Demos](#qualitative-demos)
- [Results](#results)
- [Getting Started](#getting-started)
- [Citation](#citation)

## Highlights

- **One video expert, four future streams.** SUV represents future appearance,
  semantic layout, scene geometry, and instance dynamics as native video
  streams without stream-specific visual prediction heads.
- **Future-aware trajectory planning.** Masked joint video-action attention
  lets the action expert read every future stream in latent space while
  preserving directed information flow.
- **Strong NAVSIM-v2 performance.** SUV reaches **91.0 EPDMS** on `navtest` and
  **36.9 EPDMS** on `navhard` with a single front camera.
- **Native multi-GPU evaluation.** Text-embedding preparation and NAVSIM v1/v2
  scoring shard work across the selected GPUs and merge results automatically.

## Method

<p align="center">
  <img src="assets/suv_framework.png" alt="SUV framework" width="95%">
</p>

SUV initializes its shared video expert from Wan2.2-5B. Given a front-camera
observation history, navigation command, and ego state, it jointly denoises
four future video streams and the ego trajectory over a 4-second horizon. The
action expert reads future-stream tokens directly without decoding the videos.

## Qualitative Demos

Each example shows the current observation and planned ego trajectory alongside
jointly generated RGB, relative depth, semantic segmentation, and instance
tracks over the next four seconds.

<table align="center">
  <tr>
    <td align="center" colspan="2">
      <p><b>Lane Change</b></p>
      <a href="assets/demos/lane_change.mp4">
        <img src="assets/demos/lane_change.gif" width="100%" alt="Lane change demo">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p><b>Roundabout Negotiation</b></p>
      <a href="assets/demos/roundabout_negotiation.mp4">
        <img src="assets/demos/roundabout_negotiation.gif" width="100%" alt="Roundabout negotiation demo">
      </a>
    </td>
    <td align="center" width="50%">
      <p><b>Unprotected Left Turn</b></p>
      <a href="assets/demos/unprotected_left_turn.mp4">
        <img src="assets/demos/unprotected_left_turn.gif" width="100%" alt="Unprotected left turn demo">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <p><b>Rainy Urban Intersection</b></p>
      <a href="assets/demos/rainy_urban_intersection.mp4">
        <img src="assets/demos/rainy_urban_intersection.gif" width="100%" alt="Rainy urban intersection demo">
      </a>
    </td>
    <td align="center" width="50%">
      <p><b>Construction Zone</b></p>
      <a href="assets/demos/construction_zone.mp4">
        <img src="assets/demos/construction_zone.gif" width="100%" alt="Construction zone demo">
      </a>
    </td>
  </tr>
</table>

## Results

### NAVSIM v1 (↑ higher is better)

Results follow the official PDMS protocol. Baselines use their published sensor
and candidate configurations. SUV uses one front camera, ten solver steps, and
outputs one trajectory.

| Method | NC | DAC | TTC | Comfort | EP | PDMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Drive-JEPA | 98.7 | 96.2 | 100 | 95.5 | 82.9 | 89.0 |
| DriveVLA-W0 | 98.7 | 96.2 | 95.5 | 100 | 82.2 | 88.4 |
| AutoDrive-P3 | 99.1 | 97.4 | 96.5 | 100 | 84.8 | 90.6 |
| ReCogDrive | 97.9 | 97.3 | 94.9 | 100 | 87.3 | **90.8** |
| EponaV2 | 98.6 | 97.9 | 95.7 | 100 | 84.8 | 90.4 |
| Metis | 98.3 | 97.1 | 94.7 | 100 | 83.4 | 89.1 |
| Metis (Top 6) | 98.5 | 97.5 | 95.1 | 100 | 84.0 | 89.7 |
| **SUV** | 99.1 | 97.8 | 96.7 | 100 | 84.6 | **90.8** |

### NAVSIM v2

The following results use the corrected official EPDMS implementation. SUV
uses one front camera and ten solver steps. It does not use top-k trajectory
selection.

#### `navtest` (↑ higher is better)

| Method | Sensors | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | EPDMS |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DriveVLA-W0 | 1×C | 98.4 | 95.2 | 99.4 | 99.9 | 86.6 | 97.9 | 97.8 | 98.3 | 82.7 | 86.9 |
| EponaV2 | 1×C | 98.5 | 97.4 | 99.5 | 99.9 | 87.9 | 98.1 | 97.7 | 98.2 | 77.4 | 88.9 |
| Metis | 1×C | 98.4 | 97.2 | 99.6 | 99.8 | 87.8 | 97.7 | 97.8 | 98.4 | 88.0 | 89.5 |
| Metis (Top 6) | 1×C | 98.5 | 97.5 | 99.6 | 99.8 | 87.9 | 97.8 | 98.0 | 98.4 | 90.0 | 90.3 |
| **SUV** | **1×C** | 99.1 | 97.8 | 99.7 | 99.8 | 87.8 | 98.7 | 98.1 | 98.4 | 88.3 | **91.0** |

#### `navhard` (↑ higher is better)

All listed methods use one front camera. S1 and S2 are the two official
`navhard` stages; EPDMS is the combined score.

| Method | Stage | NC | DAC | DDC | TLC | EP | TTC | LK | HC | EC | S. | EPDMS |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DriveVLA-W0 | S1 | 96.8 | 83.3 | 99.0 | 99.6 | 84.6 | 95.3 | 96.4 | 97.6 | 78.2 | - | 24.4 |
|  | S2 | 76.8 | 64.3 | 79.9 | 98.3 | 89.2 | 75.0 | 46.8 | 95.8 | 53.1 | - |  |
| EponaV2 | S1 | 97.3 | 90.7 | 99.4 | 100 | 83.3 | 97.3 | 97.3 | 97.6 | 60.9 | - | 36.1 |
|  | S2 | 83.6 | 78.0 | 88.0 | 98.9 | 86.0 | 80.3 | 50.1 | 96.1 | 52.0 | - |  |
| Metis | S1 | 96.6 | 87.8 | 99.0 | 99.3 | 84.5 | 95.6 | 97.8 | 97.8 | 77.8 | 75.8 | 32.2 |
|  | S2 | 79.6 | 73.3 | 84.9 | 97.8 | 85.8 | 76.6 | 47.7 | 95.4 | 75.3 | 41.7 |  |
| **SUV** | S1 | 96.9 | 94.2 | 99.3 | 99.6 | 84.1 | 95.6 | 96.7 | 97.8 | 79.6 | 82.3 | **36.9** |
|  | S2 | 82.7 | 74.2 | 85.9 | 98.4 | 86.0 | 78.9 | 47.2 | 95.9 | 69.1 | 43.9 |  |

### HUGSIM

*These closed-loop results do not appear in the original paper.*

We evaluated [SUV](experiments/hugsim/README.md) with one front camera and
averaged scores over all 436 scenarios. `nC` denotes the number of camera views.
**Bold** marks the highest score in each column among the single-camera methods shown.

| Method | Sensors | NC | DAC | TTC | Comfort | PDMS | RC | HD-Score |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Latent-WAM | 3C | 0.434 | 0.942 | 0.368 | 0.968 | 0.360 | 0.394 | 0.244 |
| [LTF](https://arxiv.org/html/2608.20974v2) | 3C | 0.443 | 0.928 | 0.375 | 0.948 | 0.365 | 0.380 | 0.231 |
| BeyondDrive (LTFv7) | 3C | – | – | – | – | – | 0.462 | 0.348 |
| DrivoR | 4C | 0.522 | 0.956 | 0.462 | 0.939 | 0.448 | 0.472 | 0.325 |
| UniAD | 6C | 0.656 | 0.932 | 0.516 | 0.663 | 0.494 | 0.438 | 0.312 |
| VAD | 6C | 0.412 | 0.903 | 0.280 | 0.953 | 0.283 | 0.301 | 0.139 |
| DriveWAM | 1C | 0.419 | 0.956 | 0.366 | 0.944 | 0.358 | 0.440 | 0.278 |
| AutoDrive-R²-7B | 1C | 0.359 | 0.847 | 0.299 | 0.943 | 0.271 | 0.323 | 0.149 |
| DriveVLA-W0 | 1C | 0.562 | 0.936 | 0.483 | 0.969 | 0.473 | 0.457 | 0.331 |
| Drive-JEPA | 1C | **0.739** | **0.965** | **0.686** | 0.852 | **0.653** | 0.432 | 0.338 |
| **SUV** | 1C | 0.668 | 0.957 | 0.622 | **0.989** | 0.612 | **0.532** | **0.439** |

Baselines retain their published aggregation rules. A dash indicates an unreported value.

## Getting Started

1. [Installation](#installation)
2. [Model Zoo](#model-zoo)
3. [Data Preparation](#data-preparation)
4. [Training](#training)
5. [Evaluation](#evaluation)

### Installation

```bash
# Install the SUV environment
conda create -n suv python=3.10 -y
conda activate suv
pip install -U pip
pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e .

# Install NAVSIM
git clone https://github.com/autonomousvision/navsim.git /path/to/navsim
pip install -e /path/to/navsim
```

### Model Zoo

The same SUV checkpoint supports NAVSIM v1 and NAVSIM v2 evaluation.

| Model | Evaluation | Sensors | SUV checkpoint |
| --- | --- | --- | --- |
| SUV | NAVSIM v1 / v2 | 1× front camera | [Download (12 GB)](https://huggingface.co/ASH-2046/SUV) |

The released `suv_navsim.pt` includes both trained experts, so evaluation
requires no separate ActionDiT checkpoint.

Install the Hugging Face CLI, then download the SUV checkpoint and the complete
official Wan2.2 base-model directory:

```bash
pip install -U huggingface_hub

mkdir -p SUV_ckpt
hf download ASH-2046/SUV suv_navsim.pt \
  --local-dir SUV_ckpt
hf download Wan-AI/Wan2.2-TI2V-5B \
  --local-dir SUV_ckpt/Wan2.2-TI2V-5B
```

The resulting layout is:

```text
SUV_ckpt/
├── suv_navsim.pt
└── Wan2.2-TI2V-5B/
    ├── Wan2.2_VAE.pth
    ├── models_t5_umt5-xxl-enc-bf16.pth
    ├── diffusion_pytorch_model-*.safetensors
    └── google/umt5-xxl/
```

Set the single `CKPT_LOCAL_DIR` path at the top of each preparation and
evaluation script to this `SUV_ckpt` directory. Checksums for the SUV release
file are listed on the [model card](https://huggingface.co/ASH-2046/SUV). The
Wan directory comes directly from the
[official Wan2.2 repository](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B).

### Data Preparation

Download the NAVSIM logs, camera sensor blobs, NuPlan maps, and official metric
caches by following the corresponding NAVSIM instructions. The expected common
paths are:

```bash
export OPENSCENE_DATA_ROOT=/path/to/navsim
export NUPLAN_MAPS_ROOT=/path/to/navsim/maps
export NAVSIM_EXP_ROOT=/path/to/evaluation_outputs
```

Training uses the `trainval` logs and images. Evaluation uses `test` for
`navtest` and `navhard_two_stage` for NAVSIM v2 `navhard`.

```text
${OPENSCENE_DATA_ROOT}/
├── navsim_logs/{trainval,test}
├── sensor_blobs/{trainval,test}
└── navhard_two_stage/
    ├── sensor_blobs
    └── synthetic_scene_pickles
```

### Training

The [NAVSIM v1 configuration](experiments/navsimv1/config/train.yaml) trains
SUV on `navtrain` for 60 epochs with 8 samples per GPU. Training starts from
Wan2.2-TI2V-5B and does not require `suv_navsim.pt`.

Generate [SAM 3 and DA3 labels](experiments/labeling/README.md) for `navtrain`.
In the SUV environment, set the paths listed in the
[training guide](experiments/navsimv1/README.md#training), then run the
following commands from the repository root.

```bash
python -m pip install -e '.[train]'
TRAIN=experiments/navsimv1/scripts/training/train_suv_navsimv1.sh

bash "$TRAIN" --prepare  # Build the index and cache text embeddings
bash "$TRAIN" --check    # Check one training and one validation sample
bash "$TRAIN"            # Train on all visible GPUs
```

### Evaluation

Text embeddings depend on the dynamic driving prompts and must be prepared once
before scoring. The preparation scripts scan the evaluation splits, encode each
unique prompt with the Wan UMT5 text encoder, and save the resulting tensors to
`TEXT_EMBEDDING_CACHE_DIR`. The scorer then reads this cache and does not load
the text encoder again.

Set `CKPT_LOCAL_DIR`, `TEXT_EMBEDDING_CACHE_DIR`, and the dataset paths in the
corresponding shell script before running it. All preparation and evaluation
entrypoints default to four-GPU sharding with `CUDA_VISIBLE_DEVICES=0,1,2,3`;
set it to a single ID only when a single-GPU run is required. Existing cache
entries are reused unless `OVERWRITE=true` is set.

#### NAVSIM v1

NAVSIM v1 uses the package installed in the active environment:

```bash
# Export NAVSIM v1 prompt embeddings
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv1/scripts/evaluation/precompute_suv_navsimv1_pdm_text_embeds.sh

# Run PDM scoring with the exported cache
METRIC_CACHE_PATH=/path/to/navsim_v1/metric_cache \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv1/scripts/evaluation/run_pdm_score.sh
```

See the [NAVSIM v1 evaluation guide](experiments/navsimv1/README.md) for path
overrides and multi-GPU options.

#### NAVSIM v2 `navtest`

NAVSIM v2 uses the vendored evaluation devkit by default. The first command
caches prompts for both `navtest` and `navhard_two_stage`. For `navtest` alone,
append `--train-test-split navtest` to the first command.

```bash
# Export one shared cache for navtest and navhard_two_stage
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv2/scripts/evaluation/precompute_text_embeddings.sh

# Run navtest EPDMS scoring with the exported cache
METRIC_CACHE_PATH=/path/to/navsim_v2/metric_cache \
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv2/scripts/evaluation/run_epdm_score.sh
```

The scorer writes results to `$NAVSIM_EXP_ROOT/suv_navsimv2_navtest/`.

#### NAVSIM v2 `navhard`

Configure the reactive two-stage assets first:

```bash
export SYNTHETIC_SENSOR_PATH=/path/to/navhard_two_stage/sensor_blobs
export SYNTHETIC_SCENES_PATH=/path/to/navhard_two_stage/synthetic_scene_pickles
export METRIC_CACHE_PATH=/path/to/navsim_v2/navhard_metric_cache
```

If you cached only `navtest` prompts, rerun `precompute_text_embeddings.sh`
with `--train-test-split navhard_two_stage`. Create the metric cache if needed,
then run the two-stage scorer.

```bash
bash experiments/navsimv2/scripts/run_navhard_metric_caching.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv2/scripts/evaluation/run_navhard_epdm_score.sh
```

See the [NAVSIM v2 evaluation guide](experiments/navsimv2/README.md) for the
complete path configuration.

## Repository Structure

```text
src/suv/               SUV models, joint training loss, and inference
experiments/labeling/  SAM 3 and DA3 labels for NAVSIM
experiments/navsimv1/  NAVSIM v1 training and official PDM evaluation
experiments/navsimv2/  NAVSIM v2 adapter, devkit, and official EPDMS evaluation
```

## Citation

If you find SUV useful, please cite our paper:

```bibtex
@inproceedings{yuan2027suv,
  title     = {{SUV}: Future Scene Understanding as Video Generation
               for End-to-End Driving},
  author    = {Yuan, Yibo and Fu, Jiacheng and Zhu, Jiangtong and
               Li, Yi and Han, Jianhua and Tian, Meng and Liu, Zhuohan and
               Xiong, Zhiwei and Xu, Hang and Fang, Jianwu and Xue, Jianru},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

SUV builds on Wan2.2 and the NAVSIM/NuPlan evaluation ecosystem. We thank the
authors and maintainers of these projects for releasing their code, models,
datasets, and benchmarks. Please follow their licenses and citation requests.

## License

SUV is released under the [MIT License](LICENSE). Vendored third-party files
retain their original license headers and terms.
