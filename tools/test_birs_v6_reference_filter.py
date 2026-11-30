"""Confidence-gated nearest reference retrieval, without changing old versions."""
import unittest
import torch
import test_birs
import test_birs_v6
from propvg.models.heads.binding_residual_v5 import LocalBindingResidualScoring


class ReferenceFilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self,**kwargs):
        return test_birs_v6.BIRSV6Tests().branch(neighbour_topk=4,reference_confidence_threshold=.2,**kwargs)

    def test_strict_threshold_and_filter_before_nearest(self):
        m=self.branch()
        boxes=torch.tensor([[[.45,.45,.55,.55],[.56,.45,.58,.55],[.65,.45,.67,.55],[.75,.45,.77,.55],[.85,.45,.87,.55]]])
        probabilities=torch.tensor([.99,.1,.2,.4,.9])
        classes=torch.stack((probabilities.log(),(1-probabilities).log()),-1)[None]
        ids,keep,picked,confidence=m.select_references(boxes,classes,torch.ones(1,5,dtype=torch.bool))
        self.assertTrue(torch.equal(keep,confidence>.2))
        legal=keep[:,None] & (ids[:,None]!=0)
        local,mask,_=m.select_local_references(boxes[:,:1],picked,legal,torch.ones(1,2))
        selected=ids[:,None].gather(-1,local)[mask].tolist()
        self.assertEqual(selected,[3,4])

    def test_nearest_four_cap_and_overlap_exclusion(self):
        m=self.branch()
        boxes=torch.tensor([[[.4,.4,.5,.5],[.41,.41,.49,.49]]+[[.52+.05*i,.4,.54+.05*i,.5] for i in range(7)]])
        classes=torch.tensor([[[3.,0.]]*9])
        ids,keep,picked,_=m.select_references(boxes,classes,torch.ones(1,9,dtype=torch.bool))
        local,mask,_=m.select_local_references(boxes[:,:1],picked,keep[:,None]&(ids[:,None]!=0),torch.ones(1,2))
        selected=ids[:,None].gather(-1,local)[mask].tolist()
        self.assertEqual(selected,[2,3,4,5])

    def test_zero_reference_fallback_and_losses(self):
        m=self.branch(scoring_objective='factual',supervision_mode='iou',enable_factual_fusion=True,
                      fusion_gate_mode='candidate',ranking_mode='fusion')
        m.reference_confidence_threshold=1.
        args=test_birs.BIRSTests().inputs()
        out=test_birs_v6.BIRSV6Tests().forward(m,args)
        self.assertFalse(out['local_reference_valid'].any())
        self.assertFalse(out['eligible'].any())
        torch.testing.assert_close(out['fusion_logits'],args[6].detach().squeeze(-1))
        targets,labels=test_birs.BIRSTests().supervision()
        losses,_=m.loss(out,targets,args[-1],labels)
        self.assertTrue(all(float(value)==0 for value in losses.values()))
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_actual_forward_exports_at_most_four_confident_references(self):
        m=self.branch(scoring_objective='factual',supervision_mode='iou',enable_factual_fusion=True,
                      fusion_gate_mode='candidate',ranking_mode='fusion')
        args=test_birs.BIRSTests().inputs()
        out=test_birs_v6.BIRSV6Tests().forward(m,args)
        keep=out['local_reference_valid']
        self.assertTrue(bool((keep.sum(-1)<=4).all()))
        ids=out['local_reference_indices'].clamp(min=0)
        confidence=args[2].float().softmax(-1)[...,0]
        selected=confidence[:,None].expand(-1,ids.shape[1],-1).gather(-1,ids)
        self.assertTrue(bool((selected[keep]>.2).all()))
        targets,labels=test_birs.BIRSTests().supervision()
        losses,_=m.loss(out,targets,args[-1],labels)
        self.assertTrue(all(torch.isfinite(value) for value in losses.values()))
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_absent_threshold_is_legacy_mask_and_policy(self):
        helper=test_birs_v6.BIRSV6Tests()
        old=helper.branch(neighbour_topk=4)
        explicit=helper.branch(neighbour_topk=4,reference_confidence_threshold=None)
        explicit.load_state_dict(old.state_dict(),strict=True)
        args=test_birs.BIRSTests().inputs()
        boxes,valid=old.clipped_boxes(args[1],args[-1])
        parent=LocalBindingResidualScoring.select_references(old,boxes,args[2],valid)
        actual=old.select_references(boxes,args[2],valid)
        for a,b in zip(parent,actual):torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertFalse(torch.equal(old.policy_signature,self.branch().policy_signature))

    def test_invalid_threshold(self):
        for value in (-.1,1.1,float('nan'),float('inf'),True):
            with self.assertRaises(ValueError):
                test_birs_v6.BIRSV6Tests().branch(reference_confidence_threshold=value)


if __name__=='__main__':unittest.main()
