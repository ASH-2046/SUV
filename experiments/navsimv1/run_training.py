"""Prepare, check and train SUVJoint on the NAVSIM v1 navtrain split."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import torch
from accelerate import Accelerator, DataLoaderConfiguration, DeepSpeedPlugin
from accelerate.utils import set_seed
from hydra.utils import instantiate
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from .data.training import NavsimTrainingDataset, build_index, prepare_text
from .precompute_text_embeds import SLOT_JOINT_MODALITIES
from suv.models.wan22.training import JointTraining, initialize_from_wan

CONFIG = Path(__file__).resolve().parent / "config"


def configuration(overrides):
    cfg = OmegaConf.load(CONFIG / "train.yaml")
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    for key in ("batch_size", "num_epochs", "gradient_accumulation_steps", "log_every",
                "eval_num_inference_steps", "max_steps", "limit"):
        if cfg[key] is not None and cfg[key] < 1:
            raise ValueError(f"{key} must be positive")
    if cfg.zero_stage not in (1, 2):
        raise ValueError("Checkpoint export supports ZeRO stage 1 or 2")
    if cfg.eval_every < 0 or cfg.save_every < 0 or cfg.num_workers < 0:
        raise ValueError("Intervals and num_workers must be nonnegative")
    if not 0 <= cfg.warmup_fraction < 1 or not 0 <= cfg.min_lr_ratio <= 1:
        raise ValueError("Invalid learning rate schedule")
    return cfg


def create_task(cfg, model_cfg, device):
    if cfg.mixed_precision != "bf16":
        raise ValueError("The NAVSIM training recipe uses bf16")
    model_cfg.mot_checkpoint_mixed_attn = cfg.gradient_checkpointing
    model = instantiate(model_cfg, device=str(device), model_dtype=torch.bfloat16)
    if not cfg.resume:
        initialize_from_wan(model, model_cfg.model_id)
    return JointTraining(model, SLOT_JOINT_MODALITIES)


def make_scorer(metric_cache_path, tokens):
    """Use the same simulator, sampling interval and scorer as NAVSIM v1 evaluation."""
    from navsim.common.dataclasses import Trajectory
    from navsim.common.dataloader import MetricCacheLoader
    from navsim.evaluate.pdm_score import pdm_score
    from navsim.planning.simulation.planner.pdm_planner.scoring.pdm_scorer import PDMScorer
    from navsim.planning.simulation.planner.pdm_planner.simulation.pdm_simulator import PDMSimulator
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    cache = MetricCacheLoader(Path(metric_cache_path))
    missing = set(tokens).difference(cache.metric_cache_paths)
    if missing:
        raise ValueError(f"METRIC_CACHE_PATH lacks {len(missing)} navtrain validation tokens, e.g. {min(missing)}")
    sampling = TrajectorySampling(num_poses=40, interval_length=0.1)
    simulator, scorer = PDMSimulator(sampling), PDMScorer(sampling)
    trajectory_sampling = TrajectorySampling(num_poses=8, interval_length=0.5)

    def score(token, action):
        trajectory = Trajectory(action.cpu().float().numpy(), trajectory_sampling)
        return pdm_score(
            metric_cache=cache.get_from_token(token), model_trajectory=trajectory,
            future_sampling=sampling, simulator=simulator, scorer=scorer,
        ).score

    return score


@torch.no_grad()
def validate(task, dataset, score, accelerator, steps, seed):
    task.eval()
    total = torch.zeros(2, dtype=torch.float64, device=accelerator.device)
    # Strided indices avoid padding the last batch with duplicate validation examples.
    for index in range(accelerator.process_index, len(dataset), accelerator.num_processes):
        sample = dataset[index]
        history = sample["history"].unsqueeze(0).float() / 127.5 - 1
        result = task.model.infer_action_slot(
            input_image=history, action_horizon=8, num_video_frames=13,
            slot_contexts=sample["slot_contexts"], slot_context_masks=sample["slot_context_masks"],
            slot_names=task.slots, proprio=sample["proprio"], num_inference_steps=steps, seed=seed,
        )
        total[0] += float(score(sample["token"], result["action"]))
        total[1] += 1
    total = accelerator.reduce(total, reduction="sum")
    task.train()
    if total[1].item() != len(dataset) or not torch.isfinite(total[0]):
        raise RuntimeError("Incomplete or non-finite validation scores")
    return (total[0] / total[1]).item()


def schedule(cfg, optimizer, steps):
    warmup = int(steps * cfg.warmup_fraction)

    def factor(step):
        if step < warmup:
            return 1 / warmup + (1 - 1 / warmup) * step / warmup
        progress = min(1.0, (step - warmup) / (steps - warmup))
        return cfg.min_lr_ratio + (1 - cfg.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def train(task, train_data, val_data, cfg, output, accelerator, score=None):
    if not cfg.resume and any((output / name).exists() for name in ("best.pt", "last.pt")):
        raise FileExistsError(f"Select a new OUTPUT_DIR or resume a checkpoint from {output}")
    loader = DataLoader(
        train_data, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers,
        generator=torch.Generator().manual_seed(cfg.seed),
        pin_memory=accelerator.device.type == "cuda", prefetch_factor=1 if cfg.num_workers else None,
    )
    optimizer = torch.optim.AdamW(
        (p for p in task.parameters() if p.requires_grad), lr=cfg.learning_rate,
        betas=tuple(cfg.betas), weight_decay=cfg.weight_decay,
    )
    per_epoch = math.ceil(len(loader) / accelerator.num_processes)
    updates = math.ceil(per_epoch / cfg.gradient_accumulation_steps)
    steps = cfg.max_steps or cfg.num_epochs * updates
    scheduler = schedule(cfg, optimizer, steps)
    task, optimizer, loader, scheduler = accelerator.prepare(task, optimizer, loader, scheduler)
    model = accelerator.unwrap_model(task)
    step, best = 0, None
    if cfg.resume:
        progress = json.loads((Path(cfg.resume) / "progress.json").read_text())
        if progress["updates_per_epoch"] != updates:
            raise ValueError("Resume requires the same data and effective batch size")
        accelerator.load_state(cfg.resume)
        step, best = progress["step"], progress["best"]
    if step >= steps:
        raise ValueError(f"Checkpoint is already at step {step}, requested total is {steps}")
    if accelerator.is_main_process:
        output.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, output / "train.yaml", resolve=True)
    accelerator.wait_for_everyone()
    task.train()
    start_epoch, skip = divmod(step, updates)
    for epoch in range(start_epoch, math.ceil(steps / updates)):
        loader.set_epoch(epoch)
        batches = loader
        if epoch == start_epoch and skip:
            batches = accelerator.skip_first_batches(loader, skip * cfg.gradient_accumulation_steps)
            batches.set_epoch(epoch)
        for batch in batches:
            with accelerator.accumulate(task):
                loss, video, action = task(batch)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {step}")
                accelerator.backward(loss)
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(task.parameters(), cfg.max_grad_norm)
                optimizer.step()
                if accelerator.sync_gradients and not accelerator.optimizer_step_was_skipped:
                    scheduler.step()
                optimizer.zero_grad()
            if not accelerator.sync_gradients or accelerator.optimizer_step_was_skipped:
                continue
            step += 1
            final = step == steps
            if step == 1 or step % cfg.log_every == 0 or final:
                losses = accelerator.reduce(torch.stack([video, action]), reduction="mean")
                accelerator.print(f"epoch={epoch + 1} step={step}/{steps} video={losses[0]:.5f} "
                                  f"action={losses[1]:.5f} lr={scheduler.get_last_lr()[0]:.3g}", flush=True)
            if cfg.eval_every and (step % cfg.eval_every == 0 or final):
                value = validate(model, val_data, score, accelerator, cfg.eval_num_inference_steps, cfg.seed)
                accelerator.print(f"step={step} pdm_score={value:.6f}", flush=True)
                if best is None or value > best:
                    best = value
                    if accelerator.is_main_process:
                        model.export(output / "best.pt", step)
                accelerator.wait_for_everyone()
            if final or (cfg.save_every and step % cfg.save_every == 0):
                directory = output / f"state-{step}"
                accelerator.save_state(str(directory), safe_serialization=False)
                accelerator.wait_for_everyone()
                if accelerator.is_main_process:
                    progress = dict(step=step, best=best, updates_per_epoch=updates)
                    (directory / "progress.json").write_text(json.dumps(progress))
                    model.export(output / "last.pt", step)
                accelerator.wait_for_everyone()
            if final:
                return step
    raise RuntimeError(f"Training stopped before the requested {steps} optimizer steps")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="Build navtrain index and cache task prompts")
    mode.add_argument("--check", action="store_true", help="Read one train and validation sample on CPU")
    parser.add_argument("overrides", nargs="*", help="train.yaml overrides, e.g. batch_size=1")
    args = parser.parse_args(argv)
    cfg = configuration(args.overrides)
    model_cfg = OmegaConf.create({"model": OmegaConf.load(CONFIG / "model/suv_navsim.yaml")}).model
    data = Path(os.environ["OPENSCENE_DATA_ROOT"])
    index = Path(os.environ["TRAIN_CACHE_DIR"]) / "navtrain.jsonl"
    text_dir = Path(os.environ["TEXT_EMBEDDING_CACHE_DIR"])
    if args.prepare:
        build_index(data, Path(os.environ["NAVSIM_DEVKIT_ROOT"]), index)
        prepare_text(index, text_dir, model_cfg.model_id, model_cfg.tokenizer_model_id)
        return
    if not index.is_file():
        parser.error(f"Missing {index}. Run the launcher with --prepare first.")
    if not args.check and "LOCAL_RANK" not in os.environ:
        from torch.distributed.run import main as torchrun

        return torchrun([
            "--nproc-per-node=gpu", "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0",
            "--local-addr=127.0.0.1", "--module", "experiments.navsimv1.run_training", *args.overrides,
        ])

    def dataset(split):
        return NavsimTrainingDataset(index, split, data, os.environ["LABEL_ROOT"],
                                     text_dir, model_cfg.model_id, cfg.limit)

    if args.check:
        for split in ("train", "val"):
            samples = dataset(split)
            sample = samples[0]
            print(split, len(samples), sample["token"], {k: tuple(v.shape) for k, v in sample.items()
                                                        if isinstance(v, torch.Tensor)})
        return

    accelerator = Accelerator(
        mixed_precision=cfg.mixed_precision, gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=cfg.seed),
        deepspeed_plugin=DeepSpeedPlugin(
            zero_stage=cfg.zero_stage, gradient_clipping=cfg.max_grad_norm,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        ),
        step_scheduler_with_optimizer=False,
    )
    set_seed(cfg.seed, device_specific=True)
    train_data = dataset("train")
    val_data = dataset("val") if cfg.eval_every else None
    score = make_scorer(os.environ["METRIC_CACHE_PATH"], val_data.validation_tokens) if cfg.eval_every else None
    task = create_task(cfg, model_cfg, accelerator.device)
    train(task, train_data, val_data, cfg, Path(os.environ["OUTPUT_DIR"]), accelerator, score)
    accelerator.end_training()


if __name__ == "__main__":
    main()
