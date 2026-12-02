"""Configuration wiring and teacher alignment for the source75 experiment."""
import json
import unittest
from pathlib import Path

import torch
from mmcv import Config

from propvg.datasets import build_dataset
from propvg.models import build_head


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/aerialsense/PropVG-aerialsense.py"


class AerialSenseSource75ConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def config(self):
        return Config.fromfile(str(CONFIG))

    def test_self_contained_configuration_and_default_experiment(self):
        cfg = self.config()
        self.assertNotIn("_base_", cfg)
        self.assertTrue(cfg.teacher)
        self.assertTrue(cfg.model.head.enable_grab)
        self.assertFalse(cfg.model.head.enable_bcem)
        self.assertFalse(cfg.model.head.enable_birs)
        self.assertFalse(cfg.model.head.enable_mask)
        self.assertFalse(cfg.model.head.enable_detector_topk)
        self.assertEqual(cfg.model.head.num_queries, 128)
        self.assertEqual(cfg.img_size, 586)
        self.assertEqual(cfg.scheduler_config.max_epoch, 45)
        self.assertEqual(cfg.model.head.loss_weight.allbbox, .025)
        self.assertIsNone(cfg.teacher_max_boxes)
        self.assertEqual(cfg.teacher_dedup_iou, .5)
        self.assertTrue(cfg.data.train.allow_empty_teacher)
        self.assertEqual(cfg.model.head.birs.version, "v8")
        self.assertEqual(cfg.model.head.bcem.geometry_mode, "direction_distance")
        for split in ("train", "val", "test"):
            self.assertTrue(cfg.data[split].annsfile.endswith("_source75.jsonl"))
            self.assertNotIn("scene_seed6666", cfg.data[split].annsfile)
        for split in ("val", "test"):
            self.assertNotIn("teacher_annsfile", cfg.data[split])
            self.assertFalse(cfg.data[split].pipeline[0].use_teacher_boxes)
            self.assertFalse(cfg.data[split].pipeline[0].use_auxiliary_boxes)

    def test_configured_grab_head_cpu_forward_backward(self):
        cfg = self.config()
        head = build_head(cfg.model.head)
        self.assertIsNone(head.birs)
        self.assertTrue(head.enable_grab)
        self.assertFalse(head.enable_bcem)
        self.assertEqual(head.grab_binding.base_points.shape, (48, 2))
        targets = dict(mask=None, bbox=[torch.tensor([[40., 30., 64., 50.], [70., 70., 90., 90.]])],
            img_metas=[dict(img_shape=(96, 128), pad_shape=(128, 128), refer_target_index=[0])])
        x = torch.randn(1, 768, 8, 8)
        args = dict(cls_feat=torch.zeros(1, 768), lan_feat=torch.randn(1, 8, 768),
            lan_mask=torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]), img=torch.zeros(1, 3, 128, 128))
        losses, pred, _ = head.forward_train(x, targets, **args)
        self.assertEqual(pred['refer_label'].shape[1], 64)  # Grab retains half of 128.
        self.assertTrue(all(torch.isfinite(value).all() for value in losses.values()))
        sum(value for key, value in losses.items() if key.startswith('loss_')).backward()
        self.assertTrue(any(p.grad is not None for p in head.grab_binding.parameters()))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in head.parameters()))
        head.eval()
        with torch.no_grad():
            pred, _ = head.forward_test(x, targets=targets, with_mask=False, **args)
        self.assertEqual(pred['refer_label'].shape[1], 64)

    @unittest.skipUnless((ROOT / "data/AerialSense/teacher_aerialsense_source75_train_0p3.json").is_file(),
                         "source75 data is local-only")
    def test_local_data_alignment_and_empty_teacher_fallback(self):
        cfg = self.config()
        options = dict(cfg.data.train)
        options["annsfile"] = str(ROOT / options["annsfile"])
        options["teacher_annsfile"] = str(ROOT / options["teacher_annsfile"])
        options["pipeline"] = []  # No image decode or GPU for this audit.
        dataset = build_dataset(options)
        annotations = [json.loads(line) for line in Path(options["annsfile"]).read_text().splitlines()]
        teachers = json.loads(Path(options["teacher_annsfile"]).read_text())
        self.assertEqual(len(dataset), len(annotations))
        self.assertEqual(len(annotations), len(teachers))
        for index, (ann, teacher, sample) in enumerate(zip(annotations, teachers, dataset.samples)):
            self.assertEqual(teacher["sample_id"], index)
            self.assertEqual(teacher["filename"], ann["filename"])
            self.assertEqual(teacher["caption"].strip(), ann["grounding"]["caption"].strip())
            self.assertEqual((teacher["width"], teacher["height"]), (ann["width"], ann["height"]))
            self.assertEqual(sample["boxes"][0], ann["grounding"]["regions"][0]["bbox"])
            self.assertEqual(sample["refer_target_index"], 0)
            if not teacher["predictions"]:
                self.assertEqual(sample["teacher_boxes"], [])
        image_sets = []
        for split in ("val", "test"):
            records = [json.loads(line) for line in (ROOT / cfg.data[split].annsfile).read_text().splitlines()]
            image_sets.append({r["filename"] for r in records})
            self.assertFalse({r["filename"] for r in annotations} & image_sets[-1])


if __name__ == "__main__":
    unittest.main()
