"""Small CPU regressions for SUV training without Wan weights or driving data."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from accelerate import Accelerator, DataLoaderConfiguration
from omegaconf import OmegaConf
from PIL import Image
from safetensors.torch import save_file

from suv.models.wan22 import flex_attn
from suv.models.wan22.action_dit import ActionDiT
from suv.models.wan22.helpers import loader
from suv.models.wan22.mot import MoT
from suv.models.wan22.suv_joint import SUVJoint
from suv.models.wan22.training import JointTraining, initialize_action
from suv.models.wan22.wan_video_dit import WanVideoDiT
from .data.training import NavsimTrainingDataset, build_index, navsim
from .precompute_text_embeds import SLOT_JOINT_MODALITIES
from .run_training import CONFIG, configuration, create_task, train


class TinyVAE(torch.nn.Module):
    temporal_downsample_factor = 4

    def encode(self, video, **kwargs):
        return video[:, :, ::4, ::4, ::4]


def tiny_model():
    common = dict(text_dim=16, num_layers=1, num_heads=2, attn_head_dim=12, freq_dim=8,
                  eps=1e-6, action_dim=3, use_gradient_checkpointing=True)
    video = WanVideoDiT(
        **common, has_image_input=False, patch_size=(1, 2, 2), in_dim=3, out_dim=3,
        hidden_dim=24, ffn_dim=48, seperated_timestep=True,
        fuse_vae_embedding_in_latents=True, video_attention_mask_mode="first_frame_causal",
    )
    action = ActionDiT(**common, hidden_dim=16, ffn_dim=32)
    mot = MoT({"video": video, "action": action})
    joint = SUVJoint(video, action, mot, TinyVAE(), text_dim=16, proprio_dim=11)
    return JointTraining(joint, SLOT_JOINT_MODALITIES)


def tiny_batch():
    videos = torch.randint(256, (2, 4, 3, 13, 16, 16), dtype=torch.uint8)
    videos[:, 1:, :, :5] = videos[:, :1, :, :5].clone()
    return {
        "slot_videos": videos,
        "slot_contexts": torch.randn(2, 4, 5, 16),
        "slot_context_masks": torch.ones(2, 4, 5, dtype=torch.bool),
        "proprio": torch.randn(2, 11),
        "action": torch.randn(2, 8, 3),
    }


class TrainingTest(unittest.TestCase):
    def test_flex_attention_checkpoint_backward(self):
        mot = tiny_model().model.mot
        mask = torch.ones(48, 48, dtype=torch.bool).tril()
        qkv = [torch.randn(1, 48, 256, requires_grad=True) for _ in range(3)]

        def gradients():
            out = mot._mixed_attention(*qkv, mask)
            return torch.autograd.grad(out.square().mean(), qkv)

        with patch.dict("os.environ", SUV_ATTN_IMPL="dense"):
            expected = gradients()
        with patch.dict("os.environ", SUV_ATTN_IMPL="flex", SUV_FLEX_COMPILE="0"), patch.multiple(
            flex_attn, _AVAILABLE=None, _create_block_mask=None, _flex_attention_fn=None,
        ):
            self.assertTrue(flex_attn.use_flex(mask))
            torch.testing.assert_close(gradients(), expected)

    @patch.object(navsim, "SIZE", (8, 8))
    @patch.object(NavsimTrainingDataset, "_context", return_value=torch.zeros(5, 16))
    def test_navtrain_alignment(self, context):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = root / "navsim/planning/script/config"
            filters = config / "common/train_test_split/scene_filter"
            sensors, logs = root / "sensor_blobs/trainval", root / "navsim_logs/trainval"
            for folder in (filters, config / "training", sensors, logs):
                folder.mkdir(parents=True)
            (filters / "navtrain.yaml").write_text("log_names: [a, b]\ntokens: [a3, b3]\n")
            (config / "training/default_train_val_test_log_split.yaml").write_text(
                "train_logs: [a]\nval_logs: [b]\n"
            )
            for log in ("a", "b"):
                frames = []
                for i in range(12):
                    token = f"{log}{i}"
                    if log == "a" or i < 4:  # Validation has no future images or labels.
                        Image.new("RGB", (8, 64), (i, i, i)).save(sensors / f"{token}.png")
                    frames.append(dict(
                        log_name=log, token=token, roadblock_ids=[1], cams={"CAM_F0": {"data_path": f"{token}.png"}},
                        ego2global_rotation=[2**-0.5, 0, 0, 2**-0.5], ego2global_translation=[0, i, 0],
                        ego_dynamic_state=[2, 0, 0, 0], driving_command=[0, 1, 0, 0],
                    ))
                (logs / f"{log}.pkl").write_bytes(pickle.dumps(frames))
            index = root / "navtrain.jsonl"
            build_index(root, root, index)
            labels = navsim.Clip("a", "a3", frame_tokens=tuple(f"a{i}" for i in range(4, 12))).metadata()
            labels.update(dense_visual_prompts=list(navsim.SEMANTIC_PROMPTS),
                          dense_visual_palette_rgb=navsim.PALETTE,
                          dense_visual_instance_color_strategy=navsim.COLOR_STRATEGY,
                          dense_visual_instance_prompts=list(navsim.TRACK_COLORS))
            for i, name in enumerate(("depth", "seg", "instance")):
                key, dtype = navsim.RAW_FIELDS[name]
                labels[key] = torch.ones(8, 8, 8, dtype=dtype)
                labels[f"future_{name}_rgb"] = torch.full((8, 3, 8, 8), 20 + i, dtype=torch.uint8)
            path = root / "navtrain/a/a3" / navsim.FILENAME
            navsim.write_cache(path, labels)
            train_data = NavsimTrainingDataset(index, "train", root, root, root, "test")
            item = train_data[0]
            videos = item["slot_videos"]
            self.assertEqual(videos[0, 0, :5, 0, 0].tolist(), [0, 0, 1, 2, 3])
            self.assertEqual(videos[:, 0, 5, 0, 0].tolist(), [4, 20, 21, 22])
            self.assertEqual(len({call.args[0] for call in context.call_args_list}), 4)
            target = torch.zeros(8, 3)
            target[:, 0] = torch.arange(1, 9)
            torch.testing.assert_close(item["action"], target)
            val_data = NavsimTrainingDataset(index, "val", root, root, root, "test")
            self.assertEqual(val_data.validation_tokens, ["b3"])
            torch.testing.assert_close(val_data[0]["history"], videos[0, :, :5])
            labels["dense_visual_frame_tokens"][0] = "wrong"
            navsim.write_cache(path, labels)
            with self.assertRaisesRegex(ValueError, "frame_tokens"):
                train_data[0]

    def test_wan_initialization(self):
        cfg = OmegaConf.create({"model": OmegaConf.load(CONFIG / "model/suv_navsim.yaml")}).model
        common = dict(text_dim=16, num_layers=1, num_heads=2, attn_head_dim=12, freq_dim=8)
        cfg.video_dit_config.update({**common, "in_dim": 3, "out_dim": 3, "hidden_dim": 24, "ffn_dim": 48})
        cfg.action_dit_config.update({**common, "hidden_dim": 16, "ffn_dim": 32})
        source = tiny_model().model.video_expert.bfloat16()
        with tempfile.TemporaryDirectory() as tmp, patch.dict("os.environ", CKPT_LOCAL_DIR=tmp,
                                                             DIFFSYNTH_SKIP_DOWNLOAD="true"):
            weights = Path(tmp) / cfg.model_id
            weights.mkdir()
            save_file(source.state_dict(), weights / "diffusion_pytorch_model.safetensors")
            with patch.object(loader, "_load_registered_model", return_value=TinyVAE()):
                task = create_task(configuration([]), cfg, "cpu")
            torch.testing.assert_close(task.model.video_expert.state_dict(), source.state_dict())
            self.assertTrue(task.model.video_expert.use_gradient_checkpointing)
            loss = task(tiny_batch())[0]
            self.assertTrue(torch.isfinite(loss))
            loss.backward()

    def test_resume_matches_uninterrupted_run(self):
        def cpu():
            return Accelerator(cpu=True, step_scheduler_with_optimizer=False,
                               dataloader_config=DataLoaderConfiguration(use_seedable_sampler=True, data_seed=42))

        torch.manual_seed(42)
        batch = tiny_batch()
        data = [{k: v[i] for k, v in batch.items()} for i in range(2)]
        val = [dict(data[0], token="val", history=data[0]["slot_videos"][0, :, :5])]
        cfg = configuration(["batch_size=1", "num_workers=0", "max_steps=3", "save_every=1",
                             "eval_every=1", "eval_num_inference_steps=1"])

        def score(token, action):
            self.assertEqual(token, "val")
            self.assertEqual(action.shape, (8, 3))
            return 0.8

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            self.assertEqual(train(tiny_model(), data, val, cfg, output, cpu(), score), 3)
            self.assertEqual(torch.load(output / "best.pt", weights_only=True)["step"], 1)
            expected = torch.load(output / "last.pt", weights_only=True)
            cfg.resume = str(output / "state-1")
            self.assertEqual(train(tiny_model(), data, val, cfg, output, cpu(), score), 3)
            actual = torch.load(output / "last.pt", weights_only=True)
            self.assertEqual(actual.pop("torch_dtype"), expected.pop("torch_dtype"))
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_joint_step_and_checkpoint(self):
        torch.manual_seed(42)
        task = tiny_model()
        model = task.model
        head = model.action_expert.head.weight.detach().clone()
        initialize_action(model.video_expert, model.action_expert)
        torch.testing.assert_close(model.action_expert.head.weight, head)
        batch = tiny_batch()
        packed, layout = task.encode(batch["slot_videos"], 8)
        self.assertEqual((layout.num_condition_frames, layout.slot_frames, packed.shape[2]), (2, 2, 10))
        mask = model._build_mot_attention_mask(40, 8, 4, torch.device("cpu"), 2, layout)
        self.assertTrue(mask[40:, :40].all())  # Action can attend to every future stream.
        self.assertFalse(mask[8:16, 16:40].any())  # RGB cannot attend to another slot.
        loss, video, action = task(batch)
        torch.testing.assert_close(loss.detach(), video + action)
        loss.backward()
        for module in (model.video_expert, model.action_expert, model.proprio_encoder):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertTrue(any(g.abs().sum() > 0 for g in grads))
        torch.optim.AdamW(task.parameters(), lr=1e-4).step()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suv_navsim.pt"
            task.export(path, 1)
            loaded = tiny_model().model
            self.assertEqual(loaded.load_checkpoint(path)["step"], 1)
            torch.testing.assert_close(model.state_dict(), loaded.state_dict())
            result = loaded.infer_action_slot(
                input_image=batch["slot_videos"][:1, 0, :, :5].float() / 127.5 - 1,
                slot_contexts=batch["slot_contexts"][0], slot_context_masks=batch["slot_context_masks"][0],
                proprio=batch["proprio"][0], num_video_frames=13, action_horizon=8,
                num_inference_steps=2, seed=42,
            )
            self.assertEqual(result["action"].shape, (8, 3))
            self.assertTrue(torch.isfinite(result["action"]).all())
