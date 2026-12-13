# SAM 3 and DA3 labels for SUV

Run all commands from the SUV repository root. The teachers read **recorded future
frames** for training or offline evaluation. Planning with the released checkpoint
does not require these labels. The labels are teacher predictions and can contain
errors.

## Environment and weights

Use a separate Python 3.12 environment on a CUDA machine with bfloat16 support.
The labeling code reads NAVSIM files directly. It does not import the NAVSIM
devkit, the SUV model, or a second research repository.

```bash
conda create -n suv-labels python=3.12 -y
conda activate suv-labels
python -m pip install torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install 'torch==2.10.0' 'numpy==1.26.4' 'opencv-python<4.12' \
  'setuptools<81' 'huggingface_hub>=0.34' pillow matplotlib pyyaml scipy psutil einops tqdm \
  'git+https://github.com/facebookresearch/sam3.git@32f5f81ab9eef0ef3bd33be4d2af31e350ae64ef' \
  'git+https://github.com/ByteDance-Seed/depth-anything-3.git@41736238f5bced4debf3f2a12375d2466874866d'
python -m pip check
```

For CPU-only input checks, label verification and unit tests, a Python
environment with PyTorch, NumPy, Pillow, Matplotlib, PyYAML and tqdm is sufficient.

Request access to [SAM 3](https://huggingface.co/facebook/sam3) and sign in
with the Hugging Face CLI. Use the original SAM 3 and
[DA3-LARGE](https://huggingface.co/depth-anything/DA3-LARGE) checkpoints.
Follow each project's terms. This repository does not redistribute weights or
driving data.

```bash
export WEIGHTS=/path/to/teacher_weights
hf auth login
hf download facebook/sam3 sam3.pt --local-dir "$WEIGHTS/sam3"
hf download depth-anything/DA3-LARGE config.json model.safetensors --local-dir "$WEIGHTS/DA3-LARGE"

export SAM3_CHECKPOINT_PATH="$WEIGHTS/sam3/sam3.pt"
export DA3_PRETRAINED="$WEIGHTS/DA3-LARGE"
```

## Label NAVSIM clips

Only load trusted log pickles and caches. [run_labeling.sh](run_labeling.sh)
starts one worker per visible GPU on a single machine. Each worker processes
a disjoint subset of clips. Set `CUDA_VISIBLE_DEVICES` to restrict the GPUs.
Input checks and verification run in a single CPU process.

### A. Raw logs and front-camera images

For `navtrain`, point `NAVSIM_DEVKIT_ROOT` at a checkout of
[NAVSIM v1.1](https://github.com/autonomousvision/navsim/tree/v1.1).
The only file needed from it is the official
[navtrain scene filter](https://github.com/autonomousvision/navsim/blob/v1.1/navsim/planning/script/config/common/train_test_split/scene_filter/navtrain.yaml).
You can also pass its path with `--scene-filter`.

```bash
# If needed, clone just the devkit source. No pip installation is required.
git clone --depth 1 --branch v1.1 https://github.com/autonomousvision/navsim.git ../navsim-v1.1
export NAVSIM_DEVKIT_ROOT="$PWD/../navsim-v1.1"
export OPENSCENE_DATA_ROOT=/path/to/navsim_data
export LABEL_ROOT=/path/to/suv_labels

# Check two clips, label navtrain on all visible GPUs, then verify coverage.
bash experiments/labeling/run_labeling.sh --dry-run --limit 2
bash experiments/labeling/run_labeling.sh
bash experiments/labeling/run_labeling.sh --verify-only

# Alternatively, select four GPUs and label the navtest split.
CUDA_VISIBLE_DEVICES=0,1,2,3 bash experiments/labeling/run_labeling.sh --split navtest
```

Labels go to `$LABEL_ROOT/<split>`. The default split is `navtrain`.
For `navtest`, the script uses the [bundled split](../navsimv2/vendor/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml).

The data root should contain `navsim_logs/{trainval,test}/<log>.pkl` and
`sensor_blobs/{trainval,test}/`. Only the selected partition is needed.
We use the official log and token lists and require a route at the fourth
history frame. From the next eight frames at 2 Hz, we read CAM_F0, crop 28
pixels from both top and bottom and resize to 640 × 384. A full run reports
missing split tokens as an error. The smoke test only checks the selected clips.

### B. Existing SUV training cache

For an existing cache, use the same directory as input and output to add labels
beside each target. No scene filter is applied. Use a cache containing only
the intended split.

```bash
CACHE=/path/to/suv_cache
bash experiments/labeling/run_labeling.sh --cache-root "$CACHE" --output-root "$CACHE"
```

Each `<log>/<token>/navsim_v1_target.gz` must contain `future_video_front`
with shape `[8, 3, 384, 640]` in uint8 or normalized floating point. Cached
clips are already cropped and resized. The input target and feature files are
left untouched.

### Run options

Append `--limit 2` to generate two clips across all workers. Repeat the same
command with `--verify-only` to check those labels. Use `--dry-run` to check
the input frames without loading either model.

The default sequence is `seg`, `depth`, then `instance`. Only one teacher
is loaded per worker at a time. To run a single pass, append `--stage depth`,
`--stage seg`, or `--stage instance`. This also works when the teachers are
installed in separate environments. Finish one pass before starting another
on the same clips.

Rerun the same command after an interruption. Each pass replaces the label
file atomically and reuses completed outputs after checking their schema.
Use `--stage depth --force`, for example, to replace only depth.
Use a fresh output directory if you change the source images or teacher weights.
Verification exits with a nonzero status for missing or malformed outputs.

## Label format

The output is a gzip-compressed pickle dictionary at
`<output-root>/<log>/<token>/dense_visual_labels.gz`.
Training also needs the corresponding feature, trajectory, RGB and text caches.
The labeling command produces only the structured targets.

| Field | Tensor shape | Type |
| --- | --- | --- |
| `future_seg_rgb`, `future_depth_rgb`, `future_instance_rgb` | [8, 3, 384, 640] | uint8 |
| `future_seg_class` | [8, 384, 640] | uint8 |
| `future_depth_raw` | [8, 384, 640] | float16 |
| `future_instance_id` | [8, 384, 640] | int32 |

- SAM 3 segments each frame using 11 prompts at resolution 1008 and confidence
  threshold 0.5. We keep at most 32 detections per prompt and 128 per frame.
  Road fills the background. The highest-scoring non-road mask wins overlaps.
- DA3-LARGE processes the entire clip at resolution 504. We resize depth
  bilinearly, normalize finite positive values using the clip's 1st and 99th
  percentiles, then quantize to 256 Turbo colors. Invalid pixels map to index
  zero. A clip with no valid depth fails validation.
- SAM 3 tracks six classes in one video session. Each prompt starts at the
  first future frame. Smaller masks overwrite larger ones within a class.
  Each track keeps a class color with one of seven brightness offsets.
  Background ID is zero. IDs are local to the clip.

See [teachers.py](teachers.py) for the palettes, prompt order and rendering
rules. Run `python -m unittest experiments.labeling.test_labeling` to test the
pipeline with simulated teacher outputs on CPU.
