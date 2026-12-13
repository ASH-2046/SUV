"""Training-only initialization and joint flow matching for the public SUVJoint model."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .helpers.io import load_state_dict
from .helpers.loader import _resolve_configs
from .slot_layout import SlotLayout
from .suv_joint import SUVJoint


@torch.no_grad()
def initialize_action(video, action):
    """Interpolate Wan along each changed axis, retaining new action input/output layers."""
    source = video.state_dict()
    for key, target in action.state_dict().items():
        if key.startswith(("action_encoder.", "head.")):
            continue
        value = source[key]
        if value.shape != target.shape:
            # The original backbone conversion rounds to the model dtype before alpha scaling.
            old_width = value.shape[-1]
            value = value.float()
            for axis, size in enumerate(target.shape):
                if size == value.shape[axis]:
                    continue
                last = value.movedim(axis, -1)
                resized = F.interpolate(last.reshape(-1, 1, last.shape[-1]), size=size,
                                        mode="linear", align_corners=True)
                value = resized.reshape(*last.shape[:-1], size).movedim(-1, axis).contiguous()
            value = value.to(target.dtype)
            if value.ndim >= 2 and old_width != target.shape[-1]:
                value = value.float() * (old_width / target.shape[-1]) ** 0.5
        target.copy_(value)


def initialize_from_wan(model: SUVJoint, model_id: str):
    # Inference initializes empty experts before loading an SUV checkpoint.
    # A fresh training run instead starts from the original Wan DiT.
    dit, _, _, _ = _resolve_configs(model_id, model_id, redirect_common_files=False)
    dit.download_if_necessary()
    if not dit.path:
        raise FileNotFoundError(f"Missing {model_id}/diffusion_pytorch_model*.safetensors")
    weights = load_state_dict(dit.path, torch_dtype=model.torch_dtype, device="cpu")
    model.video_expert.load_state_dict(weights, strict=True)
    del weights
    initialize_action(model.video_expert, model.action_expert)


class FlowMatching:
    """Independent shifted times for video and action, with the training loss normalized on the grid."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        grid = torch.linspace(1, 0, scheduler.num_timesteps + 1, dtype=torch.float64)[:-1]
        weights = self._weight(scheduler._phi(grid, scheduler.shift) * scheduler.num_timesteps)
        self.minimum = weights.min().item()
        self.normalizer = (weights - self.minimum).mean().item() + 1e-10

    def _weight(self, t):
        steps = self.scheduler.num_timesteps
        return torch.exp(-2 * ((t - steps / 2) / steps).square())

    def sample(self, clean):
        noise = torch.randn_like(clean)
        u = torch.rand(clean.shape[0], device=clean.device)
        scheduler = self.scheduler
        time = (scheduler._phi(u, scheduler.shift) * scheduler.num_timesteps).to(clean.dtype)
        sigma = (time / scheduler.num_timesteps).view(-1, *([1] * (clean.ndim - 1)))
        weight = (self._weight(time.float()) - self.minimum) / self.normalizer
        return (1 - sigma) * clean + sigma * noise, time, noise - clean, weight


class JointTraining(nn.Module):
    """Train both experts and the state projection, with a frozen causal VAE."""

    def __init__(self, model: SUVJoint, slots):
        super().__init__()
        self.model = model
        self.slots = tuple(slots)
        self.video_flow = FlowMatching(model.infer_video_scheduler)
        self.action_flow = FlowMatching(model.infer_action_scheduler)
        model.vae.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.model.vae.eval()
        return self

    @torch.no_grad()
    def encode(self, videos, horizon):
        if videos.dtype != torch.uint8 or videos.ndim != 6 or videos.shape[1:3] != (len(self.slots), 3):
            raise ValueError("Expected uint8 slot_videos shaped [B, slots, 3, T, H, W]")
        factor = self.model.vae.temporal_downsample_factor
        history = videos.shape[3] - horizon
        if history < 1 or (history - 1) % factor or horizon % factor:
            raise ValueError("History and prediction lengths must align with the VAE")
        layout = SlotLayout(1 + (history - 1) // factor, horizon // factor, self.slots)
        prefix = layout.num_condition_frames
        packed = []
        for i, video in enumerate(videos.unbind(1)):
            video = video.float().div_(255).mul_(2).sub_(1).to(self.model.torch_dtype)
            latent = self.model.vae.encode(video, device=video.device, tiled=False)
            if latent.shape[2] != prefix + layout.slot_frames:
                raise ValueError("Unexpected VAE temporal compression")
            packed.append(latent if i == 0 else latent[:, :, prefix:])
        return torch.cat(packed, dim=2), layout

    def forward(self, batch):
        model = self.model
        action = batch["action"].to(model.torch_dtype)
        clean, layout = self.encode(batch["slot_videos"], action.shape[1])
        prefix = layout.num_condition_frames
        video, tv, target_v, weight_v = self.video_flow.sample(clean)
        video[:, :, :prefix] = clean[:, :, :prefix]
        noisy_action, ta, target_a, weight_a = self.action_flow.sample(action)

        # Each stream has its own text followed by the same ego-state token.
        context = batch["slot_contexts"].to(model.torch_dtype)
        batch_size, slots, length, dim = context.shape
        state = batch["proprio"].repeat_interleave(slots, dim=0)
        context, mask = model._append_proprio_to_context(
            context.reshape(-1, length, dim), batch["slot_context_masks"].reshape(-1, length), state
        )
        pred_v, pred_a = model._predict_joint_noise(
            latents_video=video, latents_action=noisy_action, timestep_video=tv, timestep_action=ta,
            context=context.reshape(batch_size, -1, dim), context_mask=mask.reshape(batch_size, -1),
            fuse_vae_embedding_in_latents=True, condition_latent_frames=prefix, slot_layout=layout,
        )
        # The slots have equal lengths. Exclude the shared clean prefix from the loss.
        errors = F.mse_loss(pred_v[:, :, prefix:].float(), target_v[:, :, prefix:].float(), reduction="none")
        per_stream = errors.mean((1, 3, 4)).reshape(batch_size, slots, layout.slot_frames).mean(2)
        action_error = F.mse_loss(pred_a.float(), target_a.float(), reduction="none").mean(2).mean(1)
        loss_video = (per_stream.mean(1) * weight_v).mean()
        loss_action = (action_error * weight_a).mean()
        return loss_video + loss_action, loss_video.detach(), loss_action.detach()

    def export(self, path, step):
        checkpoint = {
            "mot": self.model.mot.state_dict(),
            "proprio_encoder": self.model.proprio_encoder.state_dict(),
            "step": step,
            "torch_dtype": str(self.model.torch_dtype),
        }
        path = Path(path)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            temp = Path(tmp) / path.name
            torch.save(checkpoint, temp)
            temp.replace(path)
