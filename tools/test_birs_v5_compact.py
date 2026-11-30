"""Compact v5: thresholded nearest references, three-part pairs, joint BCE."""
import unittest
from pathlib import Path
import torch
import test_birs
import test_birs_v5
import test_birs_v6_reference_filter as reference_tests
import test_birs_v6


class CompactV5Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def branch(self,**kwargs):
        options=dict(neighbour_topk=4,reference_confidence_threshold=.2,use_pair_product=False,
                     geometry_mode='direction_distance')
        options.update(kwargs)
        return test_birs_v5.BIRSV5Tests().branch(**options)

    def test_confidence_filter_before_nearest(self):
        reference_tests.ReferenceFilterTests.test_strict_threshold_and_filter_before_nearest(self)

    def test_nearest_cap_and_overlap_exclusion(self):
        reference_tests.ReferenceFilterTests.test_nearest_four_cap_and_overlap_exclusion(self)

    def test_pair_shape_and_no_product(self):
        m=self.branch()
        self.assertEqual(int(m.schema_version),15)
        self.assertEqual(m.pair_encoder[0].in_features,48)
        a,b,c=[torch.randn(1,2,4,16) for _ in range(3)]
        torch.testing.assert_close(m._encode_local_pair(a,b,c),m.pair_encoder(torch.cat((a,b,c),-1)),rtol=0,atol=0)

    def test_forward_joint_bce_and_gradient(self):
        m=self.branch(checkpoint_chunks=True)
        args=test_birs.BIRSTests().inputs()
        out=test_birs_v5.BIRSV5Tests().forward(m,args)
        mask=out['local_reference_valid'];ids=out['local_reference_indices'].clamp(min=0)
        probabilities=args[2].softmax(-1)[...,0]
        confidence=probabilities[:,None].expand(-1,ids.shape[1],-1).gather(-1,ids)
        self.assertTrue(bool((mask.sum(-1)<=4).all()))
        self.assertTrue(bool((confidence[mask]>.2).all()))
        targets,labels=test_birs.BIRSTests().supervision()
        losses,_=m.loss(out,targets,args[-1],labels)
        self.assertEqual(set(losses),{'loss_birs_crs','loss_birs_final'})
        losses['loss_birs_final'].backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertGreater(float(args[6].grad.abs().sum()),0)
        self.assertGreater(float(args[0].grad.abs().sum()),0)

    def test_insufficient_references_preserve_crs(self):
        helper=test_birs_v5.BIRSV5Tests()
        args=test_birs.BIRSTests().inputs()
        for kwargs in ({'reference_confidence_threshold':1.},{'neighbour_topk':1}):
            m=self.branch(**kwargs)
            out=helper.forward(m,args)
            self.assertFalse(out['eligible'].any())
            self.assertEqual(float(out['delta'].abs().sum()),0)
            torch.testing.assert_close(out['scores'],args[5],rtol=0,atol=0)

    def test_legacy_explicit_defaults_and_policy_guard(self):
        helper=test_birs_v5.BIRSV5Tests()
        old=helper.branch();explicit=helper.branch(reference_confidence_threshold=None,use_pair_product=True)
        explicit.load_state_dict(old.state_dict(),strict=True)
        self.assertEqual(int(old.schema_version),7)
        self.assertEqual(old.pair_encoder[0].in_features,64)
        a,b=helper.forward(old),helper.forward(explicit)
        for key in ('scores','selected_support','selected_controls','delta'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        with self.assertRaises(RuntimeError):self.branch().load_state_dict(old.state_dict(),strict=True)

    def test_reject_invalid_options(self):
        for kwargs in ({'use_pair_product':0},{'reference_confidence_threshold':True},
                       {'reference_confidence_threshold':-.1},{'reference_confidence_threshold':float('nan')}):
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):self.branch(**kwargs)

    def test_beta_multiplier_train_eval_and_strict_checkpoint(self):
        helper=test_birs_v5.BIRSV5Tests()
        base=self.branch()
        boosted=self.branch(beta_multiplier=10)
        boosted.load_state_dict(base.state_dict(),strict=True)
        torch.testing.assert_close(base.policy_signature,boosted.policy_signature,rtol=0,atol=0)
        args=test_birs.BIRSTests().inputs()
        # Training uses the same multiplier as evaluation, with live gradients.
        a,b=helper.forward(base,args),helper.forward(boosted,args)
        torch.testing.assert_close(b['strength'],a['strength']*10,rtol=0,atol=0)
        torch.testing.assert_close(b['delta'],a['delta']*10)
        ga=torch.autograd.grad(a['strength'],base.strength_logit)[0]
        gb=torch.autograd.grad(b['strength'],boosted.strength_logit,retain_graph=True)[0]
        torch.testing.assert_close(gb,ga*10)
        targets,labels=test_birs.BIRSTests().supervision()
        losses,_=boosted.loss(b,targets,args[-1],labels)
        losses['loss_birs_final'].backward()
        self.assertTrue(torch.isfinite(boosted.strength_logit.grad).all())
        self.assertGreater(float(args[0].grad.abs().sum()),0)
        base.trained_steps.fill_(1);boosted.trained_steps.fill_(1)
        base.eval();boosted.eval()
        a,b=helper.forward(base,args),helper.forward(boosted,args)
        torch.testing.assert_close(b['strength'],a['strength']*10,rtol=0,atol=0)
        torch.testing.assert_close(b['delta'],a['delta']*10)
        for key in ('target_indices','local_reference_indices','raw_binding'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        boosted.beta_multiplier=0
        out=helper.forward(boosted,args)
        self.assertEqual(float(out['delta'].abs().sum()),0)
        torch.testing.assert_close(out['scores'],args[5],rtol=0,atol=0)
        # Untrained safeguard stays effective even with a large multiplier.
        boosted.train()
        out=helper.forward(boosted,args)
        self.assertEqual(float(out['delta'].abs().sum()),0)
        boosted.eval()
        boosted.beta_multiplier=50
        boosted.trained_steps.zero_()
        self.assertEqual(float(helper.forward(boosted,args)['delta'].abs().sum()),0)

    def test_beta_multiplier_validation(self):
        for value in (-1,True,float('nan'),float('inf'),'10'):
            with self.subTest(value=value),self.assertRaises(ValueError):
                self.branch(beta_multiplier=value)

    def test_v6_matches_archived_implementation_after_shared_helper_refactor(self):
        paths=list((Path(__file__).resolve().parents[1]/'work_dir/aerialvg/PropVG-birs6').glob(
            '20261129_001324*/propvg/models/heads/binding_residual_v6.py'))
        if not paths:self.skipTest('Archived current v6 experiment unavailable')
        path=paths[0]
        namespace={'__name__':'propvg.models.heads._archived_v6_compact_check','__package__':'propvg.models.heads'}
        exec(compile(path.read_text(),str(path),'exec'),namespace)
        options=dict(hidden_channels=16,model_dim=16,num_heads=4,reference_topk=8,
                     seed_topk=2,min_targets=3,max_targets=7,num_groups=2,chunk_size=2,
                     checkpoint_chunks=False,geometry_mode='direction_distance',
                     neighbour_topk=4,reference_confidence_threshold=.2,use_pair_product=False,
                     scoring_objective='factual',supervision_mode='iou',enable_factual_fusion=True,
                     fusion_gate_mode='candidate',ranking_mode='fusion')
        new=test_birs_v6.BIRSV6Tests().branch(**options)
        old=namespace['ProbabilityBindingResidualScoring'](**options)
        old.load_state_dict(new.state_dict(),strict=True)
        torch.testing.assert_close(old.policy_signature,new.policy_signature,rtol=0,atol=0)
        args=test_birs.BIRSTests().inputs();helper=test_birs_v6.BIRSV6Tests()
        a,b=helper.forward(old,args),helper.forward(new,args)
        for key in ('scores','delta','paired','raw_binding','selected_attention','fusion_logits','fusion_gate'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        targets,labels=test_birs.BIRSTests().supervision()
        la=old.loss(a,targets,args[-1],labels)[0];lb=new.loss(b,targets,args[-1],labels)[0]
        for key in la:torch.testing.assert_close(la[key],lb[key],rtol=0,atol=0)


if __name__=='__main__':unittest.main()
