"""CPU tests for clip selection, teacher interfaces and resumable cache writes."""

from __future__ import annotations

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from . import __main__ as cli
from . import navsim, teachers


class ImageProcessor:
    def set_image(self, image):
        return {"image": image}

    def set_text_prompt(self, prompt, state):
        # Lower scoring truck overlaps the car. Both cover the road.
        masks = {"road": [[1, 1], [1, 0]], "car": [[1, 0], [0, 0]], "truck": [[1, 1], [0, 0]]}
        if prompt not in masks:
            return {"scores": torch.empty(0), "masks": torch.empty(0, 1, 2, 2)}
        return {
            "scores": torch.tensor([0.7 if prompt == "truck" else 0.9]),
            "masks": torch.tensor(masks[prompt])[None, None],
        }


class DepthModel:
    def inference(self, frames, **kwargs):
        self.settings = kwargs
        return SimpleNamespace(depth=np.arange(1, len(frames) + 1, dtype=np.float32)[:, None, None])


class VideoPredictor:
    def __init__(self):
        self.requests = []
        self.closed = False

    def handle_request(self, request):
        self.requests.append(request)
        if request["type"] == "start_session":
            self.count = len(request["resource_path"])
            return {"session_id": "clip"}
        if request["type"] == "close_session":
            self.closed = True
        else:
            self.prompt = request["text"]

    def handle_stream_request(self, request):
        for t in range(self.count):
            ids, masks = [], []
            if self.prompt == "car":
                ids, masks = [7, 1], [[[1, 0], [0, 0]], [[1, 1], [1, 0]]]
            if self.prompt == "truck":
                ids, masks = [1], [[[0, 0], [1, 0]]]
            yield {"frame_index": t, "outputs": {"out_obj_ids": ids, "out_binary_masks": masks}}

    def shutdown(self):
        pass


def fake_teacher(args, stage):
    return {"seg": ImageProcessor, "depth": DepthModel, "instance": VideoPredictor}[stage]()


class TeacherTests(unittest.TestCase):
    def test_semantic_priority_and_palette(self):
        result = teachers.segment(ImageProcessor(), [Image.new("RGB", (2, 2))])
        np.testing.assert_array_equal(result["future_seg_class"][0], [[2, 3], [1, 0]])
        self.assertEqual(result["future_seg_rgb"][0, :, 0, 0].tolist(), [0, 0, 142])

    def test_depth_shared_bounds_and_invalid_values(self):
        model = DepthModel()
        result = teachers.estimate_depth(model, [Image.new("RGB", (3, 2))] * 2)
        self.assertEqual(model.settings["process_res"], 504)
        self.assertEqual(model.settings["process_res_method"], "upper_bound_resize")
        np.testing.assert_array_equal(
            result["future_depth_rgb"][:, :, 0, 0], teachers.turbo()[[0, 255]]
        )
        raw = np.array([[[np.nan, -1, 0, 4, np.inf]]], dtype=np.float32)
        np.testing.assert_array_equal(
            teachers.render_depth(raw)[0, :, 0].T, teachers.turbo()[[0] * 5]
        )
        with self.assertRaises(ValueError):
            teachers.render_depth(np.zeros_like(raw))

    def test_one_video_session_and_stable_ids(self):
        video = VideoPredictor()
        result = teachers.track_instances(video, [Image.new("RGB", (2, 2))] * 3)
        self.assertTrue(video.closed)
        prompts = video.requests[1:-1]
        self.assertEqual([r["text"] for r in prompts], list(teachers.TRACK_COLORS))
        self.assertTrue(
            all(r["frame_index"] == 0 and r["output_prob_thresh"] == 0.5 for r in prompts)
        )
        for frame in result["future_instance_id"]:
            np.testing.assert_array_equal(frame, [[8, 2], [26, 0]])
        self.assertEqual(result["future_instance_rgb"][2, :, 0, 0].tolist(), [64, 128, 255])

    def test_truncated_propagation_closes_session(self):
        video = VideoPredictor()
        with patch.object(video, "handle_stream_request", return_value=[]):
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                teachers.track_instances(video, [Image.new("RGB", (2, 2))])
        self.assertTrue(video.closed)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "cache"
        self.path = self.cache / "log" / "token" / navsim.FILENAME
        self.args = ["--cache-root", str(self.cache), "--output-root", str(self.cache)]
        navsim.write_cache(
            self.path.with_name("navsim_v1_target.gz"),
            {
                "future_video_front": torch.zeros(8, 3, 384, 640, dtype=torch.uint8),
                "token": "token",
            },
        )

    def test_raw_window_crop_and_split_coverage(self):
        logs = self.root / "navsim_logs/trainval"
        sensors = self.root / "sensor_blobs/trainval"
        logs.mkdir(parents=True)
        sensors.mkdir(parents=True)
        frames = []
        for i in range(14):
            frames.append(
                {
                    "log_name": "log",
                    "token": f"t{i}",
                    "roadblock_ids": [1],
                    "cams": {"CAM_F0": {"data_path": f"{i}.png"}},
                }
            )
            if 4 <= i <= 11:
                image = np.zeros((60, 4, 3), dtype=np.uint8)
                image[28:-28] = i
                Image.fromarray(image).save(sensors / f"{i}.png")
        with (logs / "log.pkl").open("wb") as f:
            pickle.dump(frames, f)
        config = self.root / "split.yaml"
        config.write_text("log_names: [log]\ntokens: [t3]\n")
        (clip,) = navsim.raw_clips(self.root, "navtrain", config)
        self.assertEqual(clip.frame_tokens, tuple(f"t{i}" for i in range(4, 12)))
        self.assertEqual([f.getpixel((0, 0))[0] for f in clip.frames()], list(range(4, 12)))
        config.write_text("log_names: [log]\ntokens: [t3, t6]\n")
        with self.assertRaisesRegex(ValueError, "Missing 1"):
            list(navsim.raw_clips(self.root, "navtrain", config))

    def test_resume_verify_and_force(self):
        with patch.object(cli, "load_teacher", side_effect=fake_teacher) as build:
            self.assertEqual(cli.main(self.args + ["--dry-run"]), 0)
            self.assertFalse(self.path.exists())
            self.assertEqual(cli.main(self.args + ["--stage", "seg"]), 0)
            self.assertEqual(cli.main(self.args + ["--verify-only"]), 1)
            partial = navsim.read_cache(self.path)
            partial["extra"] = "preserved"
            navsim.write_cache(self.path, partial)
            self.assertEqual(cli.main(self.args), 0)
            self.assertEqual(cli.main(self.args + ["--verify-only"]), 0)
            self.assertEqual(cli.main(self.args), 0)
            self.assertEqual(build.call_count, 3)
            self.assertEqual(cli.main(self.args + ["--stage", "depth", "--force"]), 0)
            self.assertEqual(build.call_count, 4)
            final = navsim.read_cache(self.path)
            self.assertEqual(final["extra"], "preserved")
            self.assertTrue(torch.equal(final["future_seg_rgb"], partial["future_seg_rgb"]))
            final["future_depth_raw"] = final["future_depth_raw"][:7]
            navsim.write_cache(self.path, final)
            self.assertEqual(cli.main(self.args + ["--verify-only"]), 1)

    def test_failed_write_preserves_previous_cache(self):
        navsim.write_cache(self.path, {"version": 1})
        with patch.object(pickle, "dump", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                navsim.write_cache(self.path, {"version": 2})
        self.assertEqual(navsim.read_cache(self.path), {"version": 1})

    def test_wrong_token_blocks_resume(self):
        navsim.write_cache(self.path, {"dense_visual_token": "other"})
        with patch.object(cli, "load_teacher") as build:
            with self.assertRaisesRegex(RuntimeError, "Incompatible dense_visual_token"):
                cli.main(self.args)
            build.assert_not_called()
        self.assertEqual(navsim.read_cache(self.path)["dense_visual_token"], "other")

    def test_verify_rejects_inconsistent_rgb(self):
        with patch.object(cli, "load_teacher", side_effect=fake_teacher):
            self.assertEqual(cli.main(self.args + ["--stage", "seg"]), 0)
        labels = navsim.read_cache(self.path)
        labels["future_seg_rgb"][0, 0, 0, 0] = 255
        with self.assertRaisesRegex(ValueError, "Semantic RGB"):
            navsim.validate(labels, "seg", check_pixels=True)

    def test_worker_shards_and_limit(self):
        for i in range(5):
            path = self.cache / "log" / str(i) / "navsim_v1_target.gz"
            path.parent.mkdir()
            path.touch()
        args = cli.parse_args(self.args + ["--limit", "5"])
        shards = [{c.token for c in cli.index_clips(args, rank, 2)} for rank in range(2)]
        self.assertFalse(shards[0] & shards[1])
        self.assertEqual(shards[0] | shards[1], set("01234"))


if __name__ == "__main__":
    unittest.main()
