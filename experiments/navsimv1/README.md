# SUV on NAVSIM v1

[Train SUV on navtrain](#training) or [evaluate a checkpoint on navtest](#evaluate).

## Required paths

Set `CKPT_LOCAL_DIR="/path/to/checkpoints"` once in each evaluation script.
The SUV checkpoint and Wan components live under this root. Set
`TEXT_EMBEDDING_CACHE_DIR` separately for the generated text embeddings.

```bash
export OPENSCENE_DATA_ROOT=/path/to/navsim
export NUPLAN_MAPS_ROOT=/path/to/navsim/maps
export METRIC_CACHE_PATH=/path/to/navsim_v1/metric_cache
export NAVSIM_EXP_ROOT=/path/to/evaluation_outputs
```

The default layout is:

```text
${OPENSCENE_DATA_ROOT}/navsim_logs/test
${OPENSCENE_DATA_ROOT}/sensor_blobs/test
${NUPLAN_MAPS_ROOT}/
```

## Evaluate

First cache the dynamic-prompt embeddings used by the evaluation agent:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv1/scripts/evaluation/precompute_suv_navsimv1_pdm_text_embeds.sh
```

The script caches the RGB, depth, semantic-segmentation, and instance-track
prompts used by SUV's slot inference path.

Then run PDM scoring:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 \
bash experiments/navsimv1/scripts/evaluation/run_pdm_score.sh
```

Both preparation and scoring default to four-GPU sharding. Set
`CUDA_VISIBLE_DEVICES` to another comma-separated GPU list when needed. All
required paths are collected in the user-configuration block at the top of the
script.

## Training

Use the SUV environment with PyTorch 2.7.1 and the full
[Wan2.2-TI2V-5B directory](../../README.md#model-zoo). Training initializes
the video expert from Wan and interpolates its weights for the action
backbone. You do not need `suv_navsim.pt` to train.

Generate [SAM 3 and DA3 labels](../labeling/README.md) for `navtrain` in
the labeling environment. Back in the SUV environment, run from the repo root
and reuse the same devkit, data, and label paths.

```bash
python -m pip install -e '.[train]'
export NAVSIM_DEVKIT_ROOT="$PWD/../navsim-v1.1"
export OPENSCENE_DATA_ROOT=/path/to/navsim_data
export LABEL_ROOT=/path/to/suv_labels
export CKPT_LOCAL_DIR="$PWD/SUV_ckpt"
export METRIC_CACHE_PATH=/path/to/navtrain_metric_cache
TRAIN=experiments/navsimv1/scripts/training/train_suv_navsimv1.sh

bash "$TRAIN" --prepare  # Index trainval logs and encode unique prompts on one GPU
bash "$TRAIN" --check    # Read one training and one validation sample on CPU
```

The [launcher](scripts/training/train_suv_navsimv1.sh) reads the NAVSIM v1.1
train/val log split and caches the index and embeddings in `runs/navtrain_cache`.
Each stream uses four CAM_F0 frames with the first frame repeated once,
followed by eight future frames of RGB, depth, segmentation, or instance tracks.
Validation uses only the history, ego state, and task prompts.

For validation, use the same nuPlan and PDM dependencies as for NAVSIM v1
evaluation. The launcher checks that the metric cache covers all validation
tokens before training. Set `eval_every=0` to skip PDM and its dependencies.
If you need to build the metric cache, run the following in the NAVSIM v1.1
environment with the paths above and `NUPLAN_MAPS_ROOT` set.

```bash
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py" \
  train_test_split=navtrain cache.cache_path="$METRIC_CACHE_PATH"
```

Launch training in the SUV environment. The [training configuration](config/train.yaml)
uses 60 epochs, 8 samples per GPU, bfloat16, and DeepSpeed ZeRO-1.
The launcher starts one process per visible GPU.

```bash
# Optional one-step test without PDM validation
OUTPUT_DIR=runs/suv_smoke bash "$TRAIN" batch_size=1 max_steps=1 eval_every=0 num_workers=0

# Full run with periodic recovery checkpoints
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 bash "$TRAIN" save_every=2000
```

By default, SUV validates every 2,000 optimizer steps and at the end of
training. It updates `runs/suv_navsimv1/best.pt` when the validation PDM
score improves. With `save_every=0`, SUV writes `last.pt` and the full
training state in `state-<step>/` only at the end. The example above also
saves them every 2,000 steps and keeps each state directory.

For [evaluation](#evaluate), switch back to the navtest metric cache and pass
`agent.checkpoint_path=/path/to/best.pt` to the PDM script.
To resume, repeat the training command with the same GPU count and
settings and append `resume=runs/suv_navsimv1/state-2000`.
