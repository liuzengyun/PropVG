"""CPU tests for archived AerialSense subgroup evaluation."""
import importlib.util
from pathlib import Path
import unittest

import torch

spec=importlib.util.spec_from_file_location("analyze_aerialsense_subsets",
    Path(__file__).resolve().parents[1]/"test_script"/"analyze_aerialsense_subsets.py")
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)


class SubsetAnalysisTests(unittest.TestCase):
    def test_logged_config_stops_before_next_log_message(self):
        log="2026-12-02 04:00:00,000 - PropVG - INFO - tracking\n2026-12-02 04:00:01,000 - PropVG - INFO - work_dir = 'experiment'\nseed = 6666\n\n2026-12-02 04:00:02,000 - PropVG - INFO - Dataset size 3\n"
        text=mod.logged_configuration(log)
        self.assertEqual(text,"work_dir = 'experiment'\nseed = 6666")
        with self.assertRaises(ValueError):mod.logged_configuration("no config")

    def test_source_matches_full_caption_and_sorted_clipped_box(self):
        ann=dict(filename="visual_grounding_1.jpg",width=100,height=50,
                 grounding=dict(caption="A white car.",regions=[dict(bbox=[0.,10.,100.,40.])]))
        key=(ann["filename"],ann["grounding"]["caption"])
        original=dict(Answer=[110,40,-1,10],dataset="VisDrone",old_image_name="x.jpg",question_file="1.json")
        self.assertEqual(mod.source_metadata(ann,{key:[original]})["source"],"VisDrone")
        bad=dict(original,Answer=[0,0,10,10])
        with self.assertRaises(ValueError):mod.source_metadata(ann,{key:[bad]})
        with self.assertRaises(ValueError):mod.source_metadata(ann,{key:[original,dict(original,dataset="CODrone")]})

    def test_original_ranking_and_top1_not_oracle_miou(self):
        pred=dict(boxes=torch.tensor([[20.,20.,30.,30.],[0.,0.,10.,10.]]),scores=torch.tensor([.9,.8]))
        row=mod.row_metrics(pred,[0.,0.,10.,10.])
        self.assertFalse(row["top1_correct"]);self.assertTrue(row["top5_correct"])
        self.assertEqual(row["top1_iou"],0.)
        pred["ranking_logits"]=torch.tensor([1.,2.])
        self.assertTrue(mod.row_metrics(pred,[0.,0.,10.,10.])["top1_correct"])

    def test_empty_pool_and_no_match(self):
        row=mod.row_metrics(dict(boxes=torch.empty(0,4),scores=torch.empty(0)),[0.,0.,10.,10.])
        self.assertFalse(row["retained_recall"]);self.assertEqual(row["top1_iou"],0.)

    def test_sources_partition_and_error_decomposition(self):
        rows=[]
        for i,(correct,top5,retained) in enumerate([(True,True,True),(False,True,True),(False,False,True),(False,False,False)]):
            rows.append(dict(filename=str(i),source="CODrone" if i<3 else "refGeo",size_bin="16-32 px",length_bin="<=12 tokens",
                             top1_correct=correct,top5_correct=top5,retained_recall=retained,top1_iou=.7 if correct else .1))
        tables=mod.subset_tables(rows);all_=tables["overall"][0]
        self.assertEqual(all_["top1"],25);self.assertEqual(all_["top5"],50)
        self.assertEqual(sum(r["samples"] for r in tables["source"]),4)
        self.assertEqual(all_["top1_wrong_top5_right"],1)
        self.assertEqual(all_["top5_wrong_but_retained"],1)
        self.assertEqual(all_["no_retained_match"],1)
        self.assertIsNone(tables["source"][1]["top1"])


if __name__=="__main__":unittest.main()
