"""Frozen SAM 3 and DA3 teachers and the RGB target encodings used by SUV."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import torch
from PIL import Image


SEMANTIC_PROMPTS = (
    "road",
    "car",
    "truck",
    "bus",
    "pedestrian",
    "bicycle",
    "motorcycle",
    "traffic light",
    "traffic sign",
    "traffic cone",
    "barrier",
)
PALETTE = np.array(
    [
        (0, 0, 0),  # Background. Prompt indices start at one.
        (96, 96, 96),
        (0, 0, 142),
        (0, 0, 70),
        (0, 60, 100),
        (220, 20, 60),
        (119, 11, 32),
        (0, 0, 230),
        (250, 170, 30),
        (220, 220, 0),
        (255, 80, 0),
        (102, 102, 156),
    ],
    dtype=np.uint8,
)
TRACK_COLORS = {
    "car": (64, 128, 255),
    "truck": (0, 200, 255),
    "bus": (255, 190, 0),
    "pedestrian": (255, 64, 96),
    "bicycle": (80, 220, 100),
    "motorcycle": (220, 90, 255),
}
SHADES = (0, 0.18, -0.18, 0.34, -0.34, 0.50, -0.50)
COLOR_STRATEGY = "class_stable_tracking_v4"


def build_teacher(stage, sam3_checkpoint, da3_dir):
    """Load only the teacher needed for this pass, on the current CUDA device."""
    if not torch.cuda.is_available():
        raise RuntimeError("Teacher inference requires CUDA. Use --dry-run to check inputs on CPU.")
    if stage == "depth":
        from depth_anything_3.api import DepthAnything3

        return DepthAnything3.from_pretrained(str(da3_dir)).to("cuda").eval()
    if stage == "seg":
        from sam3 import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor

        model = build_sam3_image_model(
            checkpoint_path=str(sam3_checkpoint), device="cuda", eval_mode=True
        )
        return Sam3Processor(model, resolution=1008, confidence_threshold=0.5, device="cuda")
    if stage == "instance":
        from sam3 import build_sam3_predictor

        return build_sam3_predictor(
            checkpoint_path=str(sam3_checkpoint),
            version="sam3",
            compile=False,
            async_loading_frames=False,
            gpus_to_use=[torch.cuda.current_device()],
        )
    raise ValueError(f"Unknown stage {stage}")


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _mask(value, size):
    mask = _as_numpy(value)
    while mask.ndim > 2 and mask.shape[0] == 1:
        mask = mask[0]
    if mask.ndim != 2:
        raise ValueError(f"Expected a single mask, got {mask.shape}")
    mask = mask.astype(bool, copy=False)
    if mask.shape != size[::-1]:
        mask = np.asarray(Image.fromarray(mask).resize(size, Image.Resampling.NEAREST))
    return mask


def _rgb_tensor(rgb):
    return torch.from_numpy(rgb).permute(0, 3, 1, 2).contiguous()


def segment(processor, frames):
    width, height = frames[0].size
    classes = np.zeros((len(frames), height, width), dtype=np.uint8)
    for target, frame in zip(classes, frames):
        state = processor.set_image(frame)
        detections = []
        for label, prompt in enumerate(SEMANTIC_PROMPTS, start=1):
            output = processor.set_text_prompt(prompt=prompt, state=state)
            scores = output["scores"].detach().cpu().float()
            masks = output["masks"]
            if len(scores) != len(masks):
                raise ValueError("SAM 3 returned different numbers of scores and masks")
            indices = scores.argsort(descending=True)[:32]
            top_masks = masks[indices.to(masks.device)].detach().cpu().bool().numpy()
            for score, mask in zip(scores[indices].tolist(), top_masks):
                detections.append((label, score, mask))

        # Road is a fill layer. The first non-road detection wins each pixel.
        detections.sort(key=lambda item: (item[0] != 1, -item[1]))
        for label, _, mask in detections[:128]:
            writable = target == 0 if label == 1 else target <= 1
            target[_mask(mask, frame.size) & writable] = label

    return {
        "future_seg_class": torch.from_numpy(classes),
        "future_seg_rgb": _rgb_tensor(PALETTE[classes]),
        "dense_visual_palette_rgb": torch.tensor(PALETTE),
        "dense_visual_prompts": list(SEMANTIC_PROMPTS),
    }


@lru_cache(maxsize=1)
def turbo():
    from matplotlib import colormaps

    # Use the original byte LUT. Polynomial approximations change RGB targets.
    return colormaps["turbo"](np.arange(256), bytes=True)[:, :3]


def render_depth(depth):
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("DA3 produced no valid depth for this clip")
    low, high = map(float, np.percentile(depth[valid], [1, 99]))
    if high - low < 1e-6:
        high = low + 1.0
    # The whole clip shares one scale, including frames at different horizons.
    normalized = np.zeros_like(depth, dtype=np.float32)
    normalized[valid] = np.clip((depth[valid] - low) / (high - low), 0.0, 1.0)
    indices = np.rint(normalized * 255).astype(np.uint8)
    return _rgb_tensor(turbo()[indices])


def estimate_depth(model, frames):
    prediction = model.inference(
        list(frames), process_res=504, process_res_method="upper_bound_resize", export_dir=None
    )
    depth = np.asarray(prediction.depth, dtype=np.float32)
    if depth.ndim != 3 or len(depth) != len(frames):
        raise ValueError(f"Expected one DA3 map per frame, got {depth.shape}")
    size = frames[0].size
    if depth.shape[1:] != size[::-1]:
        depth = np.stack(
            [np.asarray(Image.fromarray(d).resize(size, Image.Resampling.BILINEAR)) for d in depth]
        )
    return {
        "future_depth_rgb": render_depth(depth),
        "future_depth_raw": torch.from_numpy(depth.astype(np.float16)),
    }


def track_color(prompt, local_id):
    base = np.asarray(TRACK_COLORS[prompt], dtype=np.float32)
    delta = SHADES[local_id % len(SHADES)]
    color = base + (255 - base) * delta if delta >= 0 else base * (1 + delta)
    return np.rint(color).clip(0, 255).astype(np.uint8)


def track_instances(predictor, frames):
    width, height = frames[0].size
    ids = np.zeros((len(frames), height, width), dtype=np.int32)
    rgb = np.zeros((*ids.shape, 3), dtype=np.uint8)
    session = predictor.handle_request({"type": "start_session", "resource_path": list(frames)})
    session_id = session["session_id"]
    offset = 0
    try:
        for prompt in TRACK_COLORS:
            predictor.handle_request(
                {
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": 0,
                    "text": prompt,
                    "output_prob_thresh": 0.5,
                }
            )
            responses = predictor.handle_stream_request(
                {
                    "type": "propagate_in_video",
                    "session_id": session_id,
                    "propagation_direction": "forward",
                    "output_prob_thresh": 0.5,
                }
            )
            next_id = 0
            seen = set()
            for response in responses:
                t = int(response["frame_index"])
                if not 0 <= t < len(frames) or t in seen:
                    raise ValueError(f"Invalid SAM 3 frame index {t} for {prompt}")
                seen.add(t)
                output = response["outputs"]
                local_ids = _as_numpy(output["out_obj_ids"])
                if not len(local_ids):
                    continue
                masks = _as_numpy(output["out_binary_masks"])
                if len(local_ids) != len(masks):
                    raise ValueError("SAM 3 returned different numbers of IDs and masks")
                # Within each prompt, let smaller objects overwrite larger ones.
                for i in sorted(range(len(masks)), key=lambda i: -int(masks[i].sum())):
                    local_id = int(local_ids[i])
                    if local_id < 0:
                        raise ValueError(f"Negative SAM 3 track ID {local_id}")
                    mask = _mask(masks[i], frames[t].size)
                    ids[t][mask] = offset + local_id + 1
                    rgb[t][mask] = track_color(prompt, local_id)
                    next_id = max(next_id, local_id + 1)
            if len(seen) != len(frames):
                raise ValueError(
                    f"Incomplete SAM 3 propagation for {prompt}: {len(seen)}/{len(frames)}"
                )
            # Preserve the class-local ID ranges of the original SUV cache.
            offset += next_id + 16
    finally:
        predictor.handle_request({"type": "close_session", "session_id": session_id})
    return {
        "future_instance_rgb": _rgb_tensor(rgb),
        "future_instance_id": torch.from_numpy(ids),
        "dense_visual_instance_prompts": list(TRACK_COLORS),
        "dense_visual_instance_color_strategy": COLOR_STRATEGY,
    }


LABELERS = {"seg": segment, "depth": estimate_depth, "instance": track_instances}
