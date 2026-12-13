"""Read NAVSIM future clips and store training-compatible dense targets."""

from __future__ import annotations

import gzip
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .teachers import COLOR_STRATEGY, PALETTE, SEMANTIC_PROMPTS, TRACK_COLORS

HISTORY, FUTURE = 4, 8
SIZE = (640, 384)
CROP = 28
FILENAME = "dense_visual_labels.gz"
TARGET_NAMES = (
    "navsim_v1_target.gz",
    "motus_target.gz",
    "drive_jepa_perception_video_target.gz",
    "drive_jepa_target.gz",
)
RAW_FIELDS = {
    "seg": ("future_seg_class", torch.uint8),
    "depth": ("future_depth_raw", torch.float16),
    "instance": ("future_instance_id", torch.int32),
}


def read_cache(path):
    # NAVSIM caches are pickle files. Only load data from trusted sources.
    with gzip.open(path, "rb") as stream:
        result = pickle.load(stream)
    if not isinstance(result, dict):
        raise ValueError(f"Expected a dictionary in {path}")
    return result


def write_cache(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        location = Path(temp.name)
    try:
        with gzip.open(location, "wb", compresslevel=1) as stream:
            pickle.dump(payload, stream, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(location, path)
    finally:
        location.unlink(missing_ok=True)


@dataclass(frozen=True)
class Clip:
    log: str
    token: str
    target: Path | None = None
    images: tuple[Path, ...] = ()
    frame_tokens: tuple[str, ...] = ()

    def __post_init__(self):
        for part in (self.log, self.token):
            if not part or part in (".", "..") or Path(part).name != part:
                raise ValueError(f"Invalid NAVSIM identifier: {part!r}")

    def metadata(self):
        info = {
            "dense_visual_log_name": self.log,
            "dense_visual_token": self.token,
            "dense_visual_frame_names": [f"future_{i:02d}" for i in range(FUTURE)],
            "dense_visual_image_size": torch.tensor(SIZE[::-1]),
        }
        if self.frame_tokens:
            info["dense_visual_frame_tokens"] = list(self.frame_tokens)
        return info

    def frames(self):
        if self.target is not None:
            payload = read_cache(self.target)
            if str(payload.get("token", self.token)) != self.token:
                raise ValueError(f"Target token mismatch in {self.target}")
            video = torch.as_tensor(payload["future_video_front"])
            if video.shape != (FUTURE, 3, *SIZE[::-1]):
                raise ValueError(f"Unexpected future_video_front shape {tuple(video.shape)}")
            if video.dtype != torch.uint8:
                if not video.is_floating_point() or not torch.isfinite(video).all():
                    raise ValueError("Expected uint8 or finite floating-point RGB")
                if video.min() < -1 or video.max() > 1:
                    raise ValueError("Expected RGB values in [0,1] or [-1,1]")
                video = video.float()
                if video.min() < 0:
                    video = (video + 1) / 2
                video = (video * 255).to(torch.uint8)
            return [Image.fromarray(frame) for frame in video.permute(0, 2, 3, 1).numpy()]

        frames = []
        for path in self.images:
            with Image.open(path) as image:
                if image.height <= 2 * CROP:
                    raise ValueError(f"Image too small to crop: {path}")
                cropped = image.convert("RGB").crop((0, CROP, image.width, image.height - CROP))
                frames.append(cropped.resize(SIZE, Image.Resampling.BILINEAR))
        return frames


def cached_clips(root):
    for log in sorted(root.iterdir()):
        if not log.is_dir() or log.name.startswith("."):
            continue
        for folder in sorted(log.iterdir()):
            if not folder.is_dir() or folder.name.startswith("."):
                continue
            target = next(
                (folder / name for name in TARGET_NAMES if (folder / name).is_file()), None
            )
            if target is None:
                raise FileNotFoundError(f"No supported future RGB target in {folder}")
            yield Clip(log.name, folder.name, target=target)


def _front_path(frame, sensor_dir):
    cameras = {name.lower(): cam for name, cam in frame["cams"].items()}
    relative = Path(cameras["cam_f0"]["data_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a camera path relative to {sensor_dir}, got {relative}")
    return sensor_dir / relative


def raw_clips(root, split, scene_filter):
    for clip, _ in raw_windows(root, split, scene_filter):
        yield clip


def raw_windows(root, split, scene_filter):
    """Apply the official log/token allowlists with SUV's four plus eight frame window."""
    import yaml

    with scene_filter.open() as stream:
        config = yaml.load(stream, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    logs = set(config["log_names"])
    missing = set(config["tokens"])
    if not logs or not missing:
        raise ValueError(f"Expected nonempty log_names and tokens in {scene_filter}")
    partition = "trainval" if split == "navtrain" else "test"
    log_dir = root / "navsim_logs" / partition
    sensor_dir = root / "sensor_blobs" / partition
    if not log_dir.is_dir() or not sensor_dir.is_dir():
        raise FileNotFoundError(f"Expected {log_dir} and {sensor_dir}")
    for path in sorted(log_dir.glob("*.pkl")):
        if path.stem not in logs:
            continue
        with path.open("rb") as stream:
            frames = pickle.load(stream)
        for i in range(HISTORY - 1, len(frames) - FUTURE):
            current = frames[i]
            token = current["token"]
            if token not in missing or len(current.get("roadblock_ids", [])) == 0:
                continue
            if current["log_name"] != path.stem:
                raise ValueError(f"Log name mismatch for {token} in {path}")
            future = frames[i + 1 : i + 1 + FUTURE]
            missing.remove(token)
            clip = Clip(
                path.stem,
                token,
                images=tuple(_front_path(frame, sensor_dir) for frame in future),
                frame_tokens=tuple(frame["token"] for frame in future),
            )
            yield clip, frames[i + 1 - HISTORY : i + 1 + FUTURE]
    if missing:
        raise ValueError(
            f"Missing {len(missing)} {split} tokens, e.g. {min(missing)}. Check split and logs."
        )


def check_identity(payload, clip):
    for key, expected in clip.metadata().items():
        if key in payload:
            actual = payload[key]
            if isinstance(expected, torch.Tensor):
                actual, expected = torch.as_tensor(actual).tolist(), expected.tolist()
            if actual != expected:
                raise ValueError(f"Incompatible {key} for {clip.log}/{clip.token}")


def validate(payload, stage, *, check_pixels=False):
    """Check both the model target and its companion raw map before reusing a stage."""
    key, dtype = RAW_FIELDS[stage]
    shape = (FUTURE, *SIZE[::-1])
    for field, expected, kind in (
        (key, shape, dtype),
        (f"future_{stage}_rgb", (FUTURE, 3, *SIZE[::-1]), torch.uint8),
    ):
        value = payload.get(field)
        if not isinstance(value, torch.Tensor) or value.shape != expected or value.dtype != kind:
            raise ValueError(f"{field} must be a {kind} tensor with shape {expected}")
    raw = payload[key]
    if stage == "seg":
        if raw.max() >= len(PALETTE):
            raise ValueError("Unknown semantic class index")
        if payload.get("dense_visual_prompts") != list(SEMANTIC_PROMPTS) or not np.array_equal(
            payload.get("dense_visual_palette_rgb"), PALETTE
        ):
            raise ValueError("Semantic prompts or palette do not match SUV")
        if check_pixels and not np.array_equal(
            payload["future_seg_rgb"].permute(0, 2, 3, 1), PALETTE[raw.numpy()]
        ):
            raise ValueError("Semantic RGB disagrees with class indices")
    elif stage == "depth":
        if not (torch.isfinite(raw) & (raw > 0)).any():
            raise ValueError("Clip has no finite positive depth")
    else:
        if raw.min() < 0:
            raise ValueError("Negative instance ID")
        if payload.get("dense_visual_instance_color_strategy") != COLOR_STRATEGY or payload.get(
            "dense_visual_instance_prompts"
        ) != list(TRACK_COLORS):
            raise ValueError("Instance colors or prompts do not match SUV")
        if check_pixels and not torch.equal(
            raw > 0, payload["future_instance_rgb"].any(dim=1).bool()
        ):
            raise ValueError("Track RGB disagrees with the instance foreground")
