"""CPU checks for exported coordinate units, original query IDs and ranking."""
import unittest
import importlib.util
from pathlib import Path

import torch

_spec=importlib.util.spec_from_file_location('export_top5_json',
    Path(__file__).resolve().parents[1]/'test_script'/'export_top5_json.py')
_module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
original_record=_module.original_record


class ExportTop5Tests(unittest.TestCase):
    def inputs(self):
        boxes=torch.tensor([[.5,.5,.5,.5],[1.2,.5,.1,.1],[0.,.5,.5,1.]])
        scores=torch.tensor([.4,.99,.9])
        meta=dict(img_shape=(80,120,3),ori_shape=(40,30,3),scale_factor=[4.,2.,4.,2.])
        annotation=dict(filename='sample.jpg',grounding=dict(caption='A black car.'))
        prediction=dict(boxes=torch.tensor([[30.,20.,90.,60.],[0.,0.,30.,80.]]),scores=scores[[0,2]])
        return annotation,meta,prediction,boxes,scores

    def test_query_ids_survive_clipped_degenerate_box_filter(self):
        row,error=original_record(6,*self.inputs())
        self.assertEqual(row['sample_id'],6)
        self.assertEqual([p['query_index'] for p in row['predictions']],[2,0])
        self.assertEqual([p['rank'] for p in row['predictions']],[1,2])
        self.assertLess(error,1e-5)
        self.assertEqual(row['predictions'][0]['bbox_xyxy'],[0.,0.,7.5,40.])
        self.assertEqual(row['predictions'][1]['bbox_xyxy'],[7.5,10.,22.5,30.])
        self.assertEqual((row['width'],row['height']),(30,40))
        self.assertEqual(row['caption'],'A black car.')
        self.assertIsNone(row['visualization'])

    def test_topk_and_exact_schema(self):
        row,_=original_record(0,*self.inputs(),topk=1)
        self.assertEqual(len(row['predictions']),1)
        self.assertEqual(set(row),{'sample_id','filename','caption','width','height','visualization','predictions'})
        self.assertEqual(set(row['predictions'][0]),{'rank','query_index','score','bbox_cxcywh_normalized','bbox_xyxy'})

    def test_grab_original_ids_preserve_local_box_and_score_alignment(self):
        row,_=original_record(0,*self.inputs(),raw_query_indices=torch.tensor([37,199,128]))
        self.assertEqual([p['query_index'] for p in row['predictions']],[128,37])
        self.assertEqual(row['predictions'][0]['bbox_xyxy'],[0.,0.,7.5,40.])
        self.assertEqual(row['predictions'][1]['bbox_xyxy'],[7.5,10.,22.5,30.])

    def test_grab_invalid_original_ids_rejected(self):
        for ids in (torch.tensor([0,1]),torch.tensor([1,1,2]),
                    torch.tensor([0,-1,2]),torch.tensor([0.,1.,2.])):
            with self.assertRaises(ValueError):
                original_record(0,*self.inputs(),raw_query_indices=ids)

    def test_refuse_score_box_misalignment_or_changed_ranking(self):
        annotation,meta,prediction,boxes,scores=self.inputs()
        prediction['scores']=prediction['scores'].flip(0)
        with self.assertRaises(AssertionError):original_record(0,annotation,meta,prediction,boxes,scores)
        prediction['scores']=scores[[0,2]]
        prediction['ranking_logits']=torch.zeros(2)
        with self.assertRaises(ValueError):original_record(0,annotation,meta,prediction,boxes,scores)

    def test_bad_scale_and_coordinates_rejected(self):
        annotation,meta,prediction,boxes,scores=self.inputs()
        meta['scale_factor']=[0.,2.,0.,2.]
        with self.assertRaises(ValueError):original_record(0,annotation,meta,prediction,boxes,scores)
        meta['scale_factor']=[2.,2.,2.,2.]
        with self.assertRaises(ValueError):original_record(0,annotation,meta,prediction,boxes,scores)

    def test_ties_use_same_full_pool_cpu_probability_sort_as_evaluator(self):
        annotation,meta,prediction,boxes,scores=self.inputs()
        scores.fill_(.5);prediction['scores']=scores[[0,2]]
        row,_=original_record(0,annotation,meta,prediction,boxes,scores)
        expected=torch.tensor([0,2])[prediction['scores'].argsort(descending=True)].tolist()
        self.assertEqual([p['query_index'] for p in row['predictions']],expected)

    def test_birs_mask_and_priority_keep_original_ids_not_probability_order(self):
        annotation,meta,prediction,boxes,scores=self.inputs()
        priority=torch.tensor([3.,100.,4.])
        prediction['ranking_logits']=priority[[0,2]]
        # Higher final probability need not have higher BIRS ranking priority.
        scores=torch.tensor([.99,.9,.1]);prediction['scores']=scores[[0,2]]
        row,_=original_record(0,annotation,meta,prediction,boxes,scores,
                              output_mask=torch.tensor([1,1,1]),raw_ranking=priority)
        self.assertEqual([p['query_index'] for p in row['predictions']],[2,0])
        self.assertAlmostEqual(row['predictions'][0]['score'],.1,places=6)
        prediction={k:v[:1] for k,v in prediction.items()}
        row,_=original_record(0,annotation,meta,prediction,boxes,scores,
                              output_mask=torch.tensor([1,1,0]),raw_ranking=priority)
        self.assertEqual([p['query_index'] for p in row['predictions']],[0])

    def test_birs_ranking_audit_and_mask_shape(self):
        annotation,meta,prediction,boxes,scores=self.inputs()
        prediction['ranking_logits']=torch.tensor([3.,4.])
        with self.assertRaises(AssertionError):
            original_record(0,annotation,meta,prediction,boxes,scores,raw_ranking=torch.tensor([4.,0.,3.]))
        with self.assertRaises(ValueError):
            original_record(0,annotation,meta,prediction,boxes,scores,output_mask=torch.ones(2))


if __name__=='__main__':unittest.main()
