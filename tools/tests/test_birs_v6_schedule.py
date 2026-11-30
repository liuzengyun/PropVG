"""Corrected v6 supervision, clipping isolation, phase persistence and eval audit."""
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import test_birs
import test_birs_v6
from propvg.models import build_head
from propvg.models.heads.binding_residual import pairwise_iou
from propvg.models.heads.binding_residual_v6 import ProbabilityBindingResidualScoring
from propvg.apis.train import clip_training_gradients
from propvg.apis.test import BIRSV6RankingAudit


class BIRSV6ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        options = dict(supervision_mode='iou_balanced',separate_gradient_clip=True)
        options.update(kwargs)
        return test_birs_v6.BIRSV6Tests().branch(**options)

    def forward(self, model, args=None):
        args = test_birs.BIRSTests().inputs() if args is None else args
        return model(*args,reference_queries=args[0],reference_boxes=args[1],reference_classes=args[2])

    def test_epoch_boundary_and_untrained_eval(self):
        m = self.branch(start_after_epoch=20)
        self.assertEqual(int(m.schema_version),9)
        self.assertFalse(m.active)
        m.set_training_epoch(19); self.assertFalse(m.active)  # Human epoch 20.
        with self.assertRaises(RuntimeError): self.forward(m)
        m.set_training_epoch(20); self.assertTrue(m.active)  # Human epoch 21.
        m.eval(); self.assertFalse(m.active)  # No optimizer step yet.
        m.mark_optimizer_step(); self.assertTrue(m.active)
        for value in (None,-1,True,1.5):
            with self.assertRaises(ValueError): m.set_training_epoch(value)
        for options in ({'start_after_epoch':-1},{'start_after_epoch':True},
                        {'supervision_mode':'other'},{'separate_gradient_clip':1}):
            with self.assertRaises(ValueError): self.branch(**options)

    def test_phase_round_trip_for_warmup_and_active_best_checkpoints(self):
        for epoch,steps,expected in ((19,0,False),(20,0,False),(20,1,True),(35,100,True)):
            m = self.branch(start_after_epoch=20); m.set_training_epoch(epoch);m.trained_steps.fill_(steps)
            restored = self.branch(start_after_epoch=20)
            restored.load_state_dict(m.state_dict(),strict=True);restored.eval()
            self.assertEqual(restored.active,expected)
            self.assertEqual(int(restored.training_epoch),epoch)
        # Loading an earlier best checkpoint must clear an already-active phase.
        active = self.branch(start_after_epoch=20);active.set_training_epoch(25);active.mark_optimizer_step();active.eval()
        early = self.branch(start_after_epoch=20);early.set_training_epoch(19)
        active.load_state_dict(early.state_dict(),strict=True)
        self.assertFalse(active.active)

    def test_legacy_first_v6_state_policy_and_forward_unchanged(self):
        root = Path(__file__).resolve().parents[2]
        archive = root/'work_dir/aerialvg/PropVG-birs6/20261127_104545/propvg/models/heads/binding_residual_v6.py'
        if not archive.exists(): self.skipTest('First-v6 archive unavailable')
        namespace = {'__name__':'propvg.models.heads._archived_first_v6','__package__':'propvg.models.heads'}
        exec(compile(archive.read_text(),str(archive),'exec'),namespace)
        options = dict(hidden_channels=16,model_dim=16,num_heads=4,reference_topk=8,
                       seed_topk=2,min_targets=3,max_targets=7,num_groups=2,chunk_size=2,
                       checkpoint_chunks=False,geometry_mode='direction_distance')
        torch.manual_seed(122);old = namespace['ProbabilityBindingResidualScoring'](**options)
        torch.manual_seed(122);new = ProbabilityBindingResidualScoring(**options)
        self.assertEqual(set(old.state_dict()),set(new.state_dict()))
        for key,value in old.state_dict().items():
            torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
        args = test_birs.BIRSTests().inputs()
        a,b = self.forward(old,args),self.forward(new,args)
        for key in ('scores','raw_binding','final_logits'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        targets,labels = test_birs.BIRSTests().supervision()
        a,_ = old.loss(a,targets,args[-1],labels);b,_ = new.loss(b,targets,args[-1],labels)
        for key in a: torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)

    def test_iou_positive_duplicate_gets_same_auxiliary_label(self):
        m = self.branch();args = test_birs.BIRSTests().inputs()
        targets,labels = test_birs.BIRSTests().supervision()
        output = self.forward(m,args);losses,_ = m.loss(output,targets,args[-1],labels)
        gt = targets[0][0]/torch.tensor([200.,100.,200.,100.])
        iou = pairwise_iou(output['boxes'][0],gt[None]).squeeze(-1)
        eligible = output['birs_probability_mask'][0]
        positive,negative = eligible & (iou>.5),eligible & (iou==0)
        self.assertGreaterEqual(int(positive.sum()),2)
        self.assertTrue((positive & (labels[0]==0)).any())
        d = output['auxiliary_birs_logits'][0]
        expected = .1*(F.softplus(-d[positive]).mean()+F.softplus(d[negative]).mean())/2
        torch.testing.assert_close(losses['loss_birs_independent'],expected)
        grad, = torch.autograd.grad(losses['loss_birs_independent'],output['auxiliary_birs_logits'],retain_graph=True)
        self.assertTrue((grad[0,positive]<0).all())
        self.assertTrue((grad[0,negative]>0).all())
        self.assertEqual(int(grad[0,~(positive|negative)].count_nonzero()),0)
        # Changing Hungarian query assignment changes old BCE, NOT either new loss.
        other = labels.clone();other.zero_();other[0,6]=1
        changed,_ = m.loss(output,targets,args[-1],other)
        for key in ('loss_birs_independent','loss_birs_rank'):
            torch.testing.assert_close(losses[key],changed[key],rtol=0,atol=0)

    def test_corrected_auxiliary_losses_still_detach_upstream(self):
        for key in ('loss_birs_independent','loss_birs_rank'):
            m = self.branch();args = test_birs.BIRSTests().inputs()
            targets,labels = test_birs.BIRSTests().supervision()
            losses,_ = m.loss(self.forward(m,args),targets,args[-1],labels)
            losses[key].backward()
            for index in (0,1,2,3,6):
                self.assertTrue(args[index].grad is None or args[index].grad.count_nonzero()==0)
            self.assertGreater(float(m.support[0].weight.grad.abs().sum()),0)

    def test_separate_clipping_prevents_auxiliary_gradient_suppression(self):
        model = nn.Module();model.base = nn.Parameter(torch.ones(()));model.head=nn.Module();model.head.birs=nn.Module()
        model.head.birs.weight=nn.Parameter(torch.ones(()));model.head.birs.detach_inputs=False
        model.head.birs.separate_gradient_clip=True
        model.base.grad=torch.tensor(3.);model.head.birs.weight.grad=torch.tensor(400.)
        clip_training_gradients(model,1.)
        self.assertAlmostEqual(float(model.base.grad),1.,places=5)
        self.assertAlmostEqual(float(model.head.birs.weight.grad),1.,places=5)
        model.head.birs.separate_gradient_clip=False
        model.base.grad=torch.tensor(3.);model.head.birs.weight.grad=torch.tensor(400.)
        clip_training_gradients(model,1.)
        self.assertLess(float(model.base.grad),.01)

    def test_warmup_real_head_is_exact_baseline_and_has_no_birs_gradients(self):
        options = test_birs.BIRSTests().head_options();options.update(enable_birs=False)
        torch.manual_seed(100);baseline = build_head(options)
        options.update(enable_birs=True,birs=dict(version='v6',model_dim=16,num_heads=4,
                       reference_topk=8,max_targets=6,checkpoint_chunks=True,geometry_mode='direction_distance',
                       start_after_epoch=20,supervision_mode='iou_balanced',separate_gradient_clip=True))
        torch.manual_seed(100);head = build_head(options)
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas,epoch=19)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        torch.manual_seed(74);old,old_pred,_=baseline.forward_train(x,targets,**args)
        with patch.object(head.birs,'forward',side_effect=AssertionError('Warmup must not execute BIRS')):
            torch.manual_seed(74);losses,pred,_=head.forward_train(x,targets,**args)
        self.assertEqual(set(old),set(losses))
        for key in old: torch.testing.assert_close(old[key],losses[key],rtol=0,atol=0)
        for key in old_pred:
            if torch.is_tensor(old_pred[key]):torch.testing.assert_close(old_pred[key],pred[key],rtol=0,atol=0)
        self.assertNotIn('candidate_output_mask',pred)
        sum(v for k,v in losses.items() if k.startswith('loss_')).backward()
        self.assertTrue(all(p.grad is None for p in head.birs.parameters()))
        head.eval()
        with patch.object(head.birs,'forward',side_effect=AssertionError('Warmup eval must use CRS')),torch.no_grad():
            pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
        self.assertEqual(pred['pred_bbox_allobj'].shape[1],8)
        self.assertNotIn('candidate_output_mask',pred)
        head.train();targets['epoch']=20
        losses,pred,_=head.forward_train(x,targets,**args)
        self.assertIn('loss_birs_independent',losses);self.assertIn('candidate_output_mask',pred)
        head.birs.mark_optimizer_step();head.eval()
        with torch.no_grad():pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
        self.assertIn('candidate_output_mask',pred)

    def test_audit_collects_three_rankings_without_gt_in_forward(self):
        branch=nn.Identity();audit=BIRSV6RankingAudit(branch,torch.device('cpu'))
        boxes=torch.tensor([[[.6,.6,.7,.7],[.1,.1,.2,.2],[.8,.8,.9,.9]]]*2)
        output=dict(boxes=boxes,raw_binding=torch.tensor([[.1,.9,0.],[.9,.1,0.]]),
                    eligible=torch.ones(2,3,dtype=torch.bool),valid=torch.ones(2,3,dtype=torch.bool),
                    candidate_mask=torch.ones(2,3,dtype=torch.bool),
                    before_orders=[torch.tensor([0,1,2]),torch.tensor([1,0,2])],
                    after_orders=[torch.tensor([1,0,2]),torch.tensor([0,1,2])])
        branch(output)
        audit.observe([torch.tensor([[10.,10.,20.,20.]])]*2,[dict(img_shape=(100,100))]*2)
        torch.testing.assert_close(audit.totals,torch.tensor([2,1,2,1,1,2,1,1,2,1,1,1,0],dtype=torch.float64))
        with patch('propvg.apis.test.is_main',return_value=True),patch('propvg.apis.test.get_root_logger'), \
             patch('propvg.apis.test.log_metrics') as tracking:
            audit.report('val',False)
        self.assertEqual(tracking.call_args.args[0]['val/birs_v6/CRS/top1_acc'],50.)
        self.assertEqual(tracking.call_args.args[0]['val/birs_v6/net'],0.)
        audit.close();self.assertEqual(len(branch._forward_hooks),0)


if __name__ == '__main__':
    unittest.main()
