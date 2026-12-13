"""Read NAVSIM training windows and pair them with SUV's four future streams."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset
from tqdm import tqdm

from experiments.labeling import navsim
from experiments.navsimv1 import precompute_text_embeds as text
from .prompts import build_navsim_prompts, stagea_prompt_overrides


def poses_and_state(frames):
    """Express all eight targets in the current ego frame, in meters and radians."""
    poses = []
    for frame in frames[navsim.HISTORY - 1:]:
        x, y = frame["ego2global_translation"][:2]
        w, qx, qy, qz = np.asarray(frame["ego2global_rotation"], dtype=np.float64)
        yaw = np.arctan2(2 * (w * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
        poses.append((x, y, yaw))
    # The original NAVSIM feature cache stores global poses in float32.
    poses = np.asarray(poses, dtype=np.float32).astype(np.float64)
    dx, dy, angle = (poses[1:] - poses[0]).T
    c, s = np.cos(poses[0, 2]), np.sin(poses[0, 2])
    action = np.stack((c * dx + s * dy, c * dy - s * dx, (angle + np.pi) % (2 * np.pi) - np.pi), axis=1)
    current = frames[navsim.HISTORY - 1]
    state = np.concatenate((np.zeros(3), current["ego_dynamic_state"], current["driving_command"]))
    if action.shape != (navsim.FUTURE, 3) or state.shape != (11,):
        raise ValueError(f"Invalid trajectory or ego state for {current['token']}")
    if not np.isfinite(action).all() or not np.isfinite(state).all():
        raise ValueError(f"Non-finite trajectory or ego state for {current['token']}")
    return action.astype(np.float32).tolist(), state.astype(np.float32).tolist()


def prompts(state):
    # The four task prompts use the same current ego state as the planning agent.
    ego = torch.as_tensor(state, dtype=torch.float32).view(1, 1, 11)
    for name in text.SLOT_JOINT_MODALITIES:
        prefix, future, quality = stagea_prompt_overrides(name)
        yield build_navsim_prompts(
            prefix, ego, batch_size=1, history_seconds=2.5, future_seconds=4.0,
            mode="dynamic", future_instruction=future, quality_instruction=quality,
        )[0]


def build_index(data_root: Path, devkit: Path, index_path: Path):
    """Index paths and targets once without duplicating the camera images."""
    config = devkit / "navsim/planning/script/config"
    scene_filter = config / "common/train_test_split/scene_filter/navtrain.yaml"
    with (config / "training/default_train_val_test_log_split.yaml").open() as stream:
        split = yaml.safe_load(stream)
    train, val = set(split["train_logs"]), set(split["val_logs"])
    if train & val:
        raise ValueError("The NAVSIM train and validation log lists overlap")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0}
    rows = navsim.raw_windows(data_root, "navtrain", scene_filter)
    with tempfile.TemporaryDirectory(dir=index_path.parent) as tmp:
        tmp_path = Path(tmp) / index_path.name
        with tmp_path.open("w") as stream:
            for clip, frames in tqdm(rows, desc="Index navtrain"):
                if clip.log not in train and clip.log not in val:
                    raise ValueError(f"No train/val assignment for {clip.log}")
                partition = "train" if clip.log in train else "val"
                action, state = poses_and_state(frames)
                paths = [str(navsim._front_path(frame, Path("."))) for frame in frames]
                item = dict(log=clip.log, token=clip.token, split=partition, images=paths,
                            frame_tokens=clip.frame_tokens, action=action, state=state)
                stream.write(json.dumps(item, separators=(",", ":")) + "\n")
                counts[partition] += 1
        if not all(counts.values()):
            raise ValueError(f"Expected nonempty training and validation sets, got {counts}")
        os.replace(tmp_path, index_path)
    print(f"Indexed {counts['train']} train and {counts['val']} validation clips", flush=True)


def prepare_text(index_path, text_dir, model_id, tokenizer_model_id):
    unique = set()
    with index_path.open() as stream:
        for line in tqdm(stream, desc="Collect prompts"):
            unique.update(prompts(json.loads(line)["state"]))
    # Reuse the evaluation encoder, filename convention and tokenizer settings.
    args = argparse.Namespace(
        text_embedding_cache_dir=text_dir, model_id=model_id, tokenizer_model_id=tokenizer_model_id,
        context_len=text.DEFAULT_CONTEXT_LEN, batch_size=text.DEFAULT_BATCH_SIZE,
        overwrite=False, redirect_common_files=False,
    )
    ordered = sorted(unique)
    text._encode_missing_prompts(ordered, args, rank=0, world_size=1, local_rank=0)
    _, missing = text._print_prompt_cache_stats(
        ordered, text_dir, args.context_len, text._model_id_to_enc_id(model_id)
    )
    if missing:
        raise RuntimeError(f"Missing {missing} prompt embeddings")


class NavsimTrainingDataset(Dataset):
    """Read images lazily. Keep only byte offsets in DataLoader workers."""

    def __init__(self, index_path, split, data_root, label_root, text_dir, model_id, limit=None):
        self.index_path = Path(index_path)
        self.training = split == "train"
        self.sensors = Path(data_root) / "sensor_blobs/trainval"
        self.labels = Path(label_root) / "navtrain"
        self.text_dir = Path(text_dir)
        self.encoder_id = text._model_id_to_enc_id(model_id)
        self.offsets = []
        self.validation_tokens = []
        with self.index_path.open("rb") as stream:
            while limit is None or len(self.offsets) < limit:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                row = json.loads(line)
                if row["split"] == split:
                    self.offsets.append(offset)
                    if not self.training:
                        self.validation_tokens.append(row["token"])
        if not self.offsets:
            raise ValueError(f"No {split} clips in {self.index_path}")

    def __len__(self):
        return len(self.offsets)

    def _context(self, prompt):
        path = text._cache_path(self.text_dir, prompt, text.DEFAULT_CONTEXT_LEN, self.encoder_id)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        context, mask = payload["context"], payload["mask"].bool()
        if context.shape != (text.DEFAULT_CONTEXT_LEN, 4096) or mask.shape != (text.DEFAULT_CONTEXT_LEN,):
            raise ValueError(f"Invalid Wan text embedding in {path}")
        # SUV attends to the complete zero-padded text sequence.
        return context.masked_fill(~mask[:, None], 0)

    def __getitem__(self, index):
        with self.index_path.open("rb") as stream:
            stream.seek(self.offsets[index])
            item = json.loads(stream.readline())
        images = item["images"] if self.training else item["images"][:navsim.HISTORY]
        clip = navsim.Clip(
            item["log"], item["token"], images=tuple(self.sensors / p for p in images),
            frame_tokens=tuple(item["frame_tokens"]),
        )
        frames = torch.from_numpy(np.stack([np.asarray(im) for im in clip.frames()])).permute(0, 3, 1, 2)
        history = torch.cat([frames[:1], frames[:navsim.HISTORY]])
        contexts = torch.stack([self._context(p) for p in prompts(item["state"])])
        sample = {
            "token": clip.token,
            "slot_contexts": contexts,
            "slot_context_masks": torch.ones(contexts.shape[:2], dtype=torch.bool),
            "proprio": torch.tensor(item["state"], dtype=torch.float32),
        }
        if not self.training:
            sample["history"] = history.transpose(0, 1)
            return sample

        labels = navsim.read_cache(self.labels / clip.log / clip.token / navsim.FILENAME)
        navsim.check_identity(labels, clip)
        for stage in navsim.RAW_FIELDS:
            navsim.validate(labels, stage)
        futures = [frames[navsim.HISTORY:]] + [
            labels[f"future_{name}_rgb"] for name in text.SLOT_JOINT_MODALITIES[1:]
        ]
        # [4, 3, 13, H, W] with the same five-frame RGB prefix in each stream.
        sample["slot_videos"] = torch.stack([torch.cat([history, future]) for future in futures]).transpose(1, 2)
        sample["action"] = torch.tensor(item["action"], dtype=torch.float32)
        return sample
