"""Generate SAM 3 and DA3 labels for NAVSIM future front-camera clips."""

from __future__ import annotations

import argparse
import gc
import os
import sys
from itertools import islice
from pathlib import Path

import torch
from tqdm import tqdm

from . import navsim, teachers


def parse_args(argv=None):
    parser = argparse.ArgumentParser(prog="python -m experiments.labeling", description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--data-root", type=Path, help="Raw NAVSIM data (default: OPENSCENE_DATA_ROOT)"
    )
    source.add_argument("--cache-root", type=Path, help="Existing <log>/<token>/*_target.gz cache")
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Output directory (default for raw data: LABEL_ROOT/<split>)",
    )
    parser.add_argument("--split", choices=["navtrain", "navtest"], help="Raw split (default: navtrain)")
    parser.add_argument("--multi-gpu", action="store_true", help="Label with one worker per visible GPU")
    parser.add_argument("--scene-filter", type=Path, help="Official split YAML for raw data")
    parser.add_argument(
        "--limit", type=int, help="First N clips across all workers, for a smoke test"
    )
    parser.add_argument("--stage", choices=["all", *teachers.LABELERS], default="all")
    parser.add_argument("--sam3-checkpoint", type=Path, default=os.getenv("SAM3_CHECKPOINT_PATH"))
    parser.add_argument("--da3-dir", type=Path, default=os.getenv("DA3_PRETRAINED"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and preprocess RGB clips without loading teachers",
    )
    mode.add_argument(
        "--verify-only",
        action="store_true",
        help="Validate existing labels against the input index",
    )
    mode.add_argument(
        "--force",
        action="store_true",
        help="Recompute selected stages, preserving unrelated fields",
    )
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.cache_root is None:
        args.split = args.split or "navtrain"
        if args.data_root is None:
            if not os.getenv("OPENSCENE_DATA_ROOT"):
                parser.error("Supply --data-root, --cache-root or set OPENSCENE_DATA_ROOT")
            args.data_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
        if args.output_root is None and os.getenv("LABEL_ROOT"):
            args.output_root = Path(os.environ["LABEL_ROOT"]) / args.split
        if args.scene_filter is None:
            if args.split == "navtest":
                devkit = Path(__file__).resolve().parents[1] / "navsimv2/vendor"
            elif os.getenv("NAVSIM_DEVKIT_ROOT"):
                devkit = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
            else:
                parser.error("Supply --scene-filter or set NAVSIM_DEVKIT_ROOT for navtrain")
            args.scene_filter = (
                devkit
                / "navsim/planning/script/config/common/train_test_split/scene_filter"
                / f"{args.split}.yaml"
            )
    elif args.scene_filter or args.split:
        parser.error("--cache-root uses the entire input cache. Omit --scene-filter and --split.")
    if args.output_root is None:
        parser.error("Supply --output-root or set LABEL_ROOT for raw data")
    return args


def index_clips(args, rank, world):
    if args.cache_root is not None:
        clips = navsim.cached_clips(args.cache_root)
    else:
        clips = navsim.raw_clips(args.data_root, args.split, args.scene_filter)
    count = 0
    shard = []
    for i, clip in enumerate(islice(clips, args.limit)):
        count += 1
        if i % world == rank:
            shard.append(clip)
    if not count:
        raise ValueError("No input clips found")
    print(f"Worker {rank + 1}/{world}: {len(shard)} of {count} clips", flush=True)
    return shard


def check_clips(clips, output_root, stages, dry_run):
    errors = 0
    for clip in tqdm(clips, desc="Inspect RGB" if dry_run else "Verify labels"):
        try:
            if dry_run:
                clip.frames()
            else:
                payload = navsim.read_cache(output_root / clip.log / clip.token / navsim.FILENAME)
                navsim.check_identity(payload, clip)
                for stage in stages:
                    navsim.validate(payload, stage, check_pixels=True)
        except Exception as exc:
            if errors < 10:
                tqdm.write(f"{clip.log}/{clip.token}: {exc}")
            errors += 1
    print(f"Checked {len(clips)} clips, failed={errors}")
    return int(errors > 0)


def load_teacher(args, stage):
    if stage == "depth":
        if args.da3_dir is None or not args.da3_dir.is_dir():
            raise ValueError("Set DA3_PRETRAINED or --da3-dir to the local DA3-LARGE directory")
    elif args.sam3_checkpoint is None or not args.sam3_checkpoint.is_file():
        raise ValueError("Set SAM3_CHECKPOINT_PATH or --sam3-checkpoint to a local sam3.pt")
    return teachers.build_teacher(stage, args.sam3_checkpoint, args.da3_dir)


def run_stage(args, clips, stage):
    model = None
    written = 0
    raw_key, _ = navsim.RAW_FIELDS[stage]
    try:
        for clip in tqdm(clips, desc=stage):
            path = args.output_root / clip.log / clip.token / navsim.FILENAME
            try:
                labels = navsim.read_cache(path) if path.exists() else {}
                navsim.check_identity(labels, clip)
                if not args.force and raw_key in labels and f"future_{stage}_rgb" in labels:
                    navsim.validate(labels, stage)
                    continue
                frames = clip.frames()
                if model is None:
                    model = load_teacher(args, stage)
                with (
                    torch.inference_mode(),
                    torch.autocast(
                        "cuda",
                        dtype=torch.bfloat16,
                        enabled=stage == "seg" and torch.cuda.is_available(),
                    ),
                ):
                    targets = teachers.LABELERS[stage](model, frames)
                labels.update(clip.metadata())
                labels.update(targets)
                navsim.validate(labels, stage)
                navsim.write_cache(path, labels)
                written += 1
            except Exception as exc:
                raise RuntimeError(f"{stage} failed for {clip.log}/{clip.token}: {exc}") from exc
    finally:
        if stage == "instance" and model is not None:
            model.shutdown()
    print(f"{stage}: written={written}, reused={len(clips) - written}", flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.multi_gpu and not (args.dry_run or args.verify_only) and "LOCAL_RANK" not in os.environ:
        from torch.distributed.run import main as torchrun

        return torchrun([
            "--nproc-per-node=gpu", "--rdzv-backend=c10d",
            "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
            "--module", "experiments.labeling", *argv,
        ])

    # Snapshot the shard before SAM 3 sets its own distributed environment.
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    if not 0 <= rank < world:
        raise ValueError(f"Invalid rank {rank} for world size {world}")
    torch.set_num_threads(1)
    clips = index_clips(args, rank, world)
    stages = list(teachers.LABELERS) if args.stage == "all" else [args.stage]
    if args.dry_run or args.verify_only:
        return check_clips(clips, args.output_root, stages, args.dry_run)
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    # Persist each pass separately so only one teacher must fit in VRAM at once.
    for stage in stages:
        run_stage(args, clips, stage)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
