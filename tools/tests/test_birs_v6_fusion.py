"""Learnable factual fusion: exact probabilities, GT learning and isolation."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import test_birs
import test_birs_v6
from propvg.models import build_head
from propvg.apis.train import clip_training_gradients
from propvg.apis.test import BIRSV6RankingAudit


class BIRSV6FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        options = dict(scoring_objective='factual',supervision_mode='iou',enable_factual_fusion=True,ranking_mode='fusion')
        options.update(kwargs)
        return test_birs_v6.BIRSV6Tests().branch(**options)

    def test_probability_formula_fallback_and_extreme_logits(self):
        m = self.branch()
        base = torch.tensor([[2.,-3.,1000.,-1000.]],requires_grad=True)
        fact = torch.tensor([[-1.,2.,-1000.,1000.]],requires_grad=True)
        eligible = torch.tensor([[True,False,True,True]])
        fused = m._fuse_factual(base,fact,eligible)
        alpha = m.fusion_logit.sigmoid()
        expected = torch.where(eligible,(1-alpha)*base.detach().sigmoid()+alpha*fact.sigmoid(),base.detach().sigmoid())
        torch.testing.assert_close(fused.sigmoid(),expected)
        self.assertTrue(torch.isfinite(fused).all())
        F.binary_cross_entropy_with_logits(fused,torch.ones_like(fused)).backward()
        self.assertIsNone(base.grad)
        self.assertTrue(torch.isfinite(fact.grad).all())
        self.assertTrue(torch.isfinite(m.fusion_logit.grad))
        self.assertAlmostEqual(float(alpha),.05,places=6)

    def test_gate_gradient_encourages_help_and_suppresses_harm(self):
        for fact,expected in ((2.,-1),(-4.,1)):
            m = self.branch()
            fused = m._fuse_factual(torch.tensor([[0.]]),torch.tensor([[fact]],requires_grad=True),
                                    torch.tensor([[True]]))
            F.binary_cross_entropy_with_logits(fused,torch.ones_like(fused)).backward()
            self.assertEqual(int(m.fusion_logit.grad.sign()),expected)

    def test_three_modes_share_state_and_training_objective(self):
        reference = None
        reference_losses = None
        args = test_birs.BIRSTests().inputs()
        targets,labels = test_birs.BIRSTests().supervision()
        for mode in ('crs','factual','fusion'):
            m = self.branch(ranking_mode=mode)
            if reference is None:reference = m.state_dict()
            else:m.load_state_dict(reference,strict=True)
            self.assertEqual(int(m.schema_version),12)
            out = test_birs_v6.BIRSV6Tests().forward(m,args)
            losses,metrics = m.loss(out,targets,args[-1],labels)
            if reference_losses is None:reference_losses = {key:value.detach() for key,value in losses.items()}
            else:
                for key,value in losses.items():torch.testing.assert_close(value,reference_losses[key],rtol=0,atol=0)
            self.assertEqual(set(losses),{'loss_birs_factual','loss_birs_cf','loss_birs_fusion'})
            self.assertIn('fusion_alpha',metrics)
            expected = torch.where(out['eligible'],.95*args[6].detach().squeeze(-1).sigmoid()+.05*out['paired'].sigmoid(),
                                   args[6].detach().squeeze(-1).sigmoid())
            torch.testing.assert_close(out['fusion_logits'].sigmoid(),expected)
            if mode=='fusion':
                torch.testing.assert_close(out['final_logits'].squeeze(-1),out['fusion_logits'])
                for bi,order in enumerate(out['after_orders']):
                    scores = out['fusion_logits'][bi,order]
                    self.assertTrue(bool((scores[:-1]>=scores[1:]).all()))
                audit = BIRSV6RankingAudit(m,torch.device('cpu'))
                audit._capture(m,(),out);audit.observe([targets[0][0]],args[-1])
                with patch('propvg.apis.test.is_main',return_value=True), \
                     patch('propvg.apis.test.get_root_logger') as logger, \
                     patch('propvg.apis.test.log_metrics') as tracker:
                    audit.report('val',False)
                self.assertIn('val/birs_v6/fusion_alpha',tracker.call_args.args[0])
                self.assertTrue(any('output-fusion' in call.args[0] for call in logger.return_value.info.call_args_list))
                audit.close()

    def test_fusion_bce_updates_birs_and_alpha_not_upstream(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        out = test_birs_v6.BIRSV6Tests().forward(m,args)
        targets,labels = test_birs.BIRSTests().supervision()
        losses,_ = m.loss(out,targets,args[-1],labels)
        losses['loss_birs_fusion'].backward()
        for tensor in args[:7]:
            if torch.is_tensor(tensor) and tensor.is_leaf and tensor.requires_grad:
                self.assertTrue(tensor.grad is None or tensor.grad.count_nonzero()==0)
        self.assertGreater(float(m.fusion_logit.grad.abs()),0)
        self.assertGreater(float(m.support[0].weight.grad.abs().sum()),0)

    def test_empty_supervision_fallback_and_ddp_normalization(self):
        m = self.branch()
        args = list(test_birs.BIRSTests().inputs())
        out = test_birs_v6.BIRSV6Tests().forward(m,args)
        targets,labels = test_birs.BIRSTests().supervision()
        single,_ = m.loss(out,targets,args[-1],labels)
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=2), \
             patch('torch.distributed.all_reduce',side_effect=lambda value:value.mul_(2)):
            multiple,_ = m.loss(out,targets,args[-1],labels)
        for key in single:torch.testing.assert_close(single[key],multiple[key])
        args[-1][0]['refer_target_index']=[]
        missing,_ = m.loss(out,[torch.empty(0,4)],args[-1],torch.zeros_like(labels))
        self.assertTrue(all(float(value)==0 for value in missing.values()))
        sum(missing.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        m.eval();m.mark_optimizer_step()
        with torch.no_grad():
            no_refs = test_birs_v6.BIRSV6Tests().forward(m,args,reference_queries=torch.full_like(args[0],float('nan')))
        self.assertFalse(no_refs['eligible'].any())
        torch.testing.assert_close(no_refs['fusion_logits'],args[6].detach().squeeze(-1))

    def test_real_head_fused_losses_leave_base_update_identical(self):
        options = test_birs.BIRSTests().head_options()
        options.update(enable_birs=False,enable_detector_topk=False)
        torch.manual_seed(100);base = build_head(options)
        options.update(enable_birs=True,birs=dict(version='v6',model_dim=16,num_heads=4,
                       reference_topk=8,max_targets=6,checkpoint_chunks=True,geometry_mode='direction_distance',
                       scoring_objective='factual',supervision_mode='iou',enable_factual_fusion=True,ranking_mode='fusion'))
        torch.manual_seed(100);head = build_head(options)
        x = torch.randn(1,768,8,8)
        targets = dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],
                       img_metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])])
        kwargs = dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                      lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        opt1,opt2 = torch.optim.Adam(base.parameters(),lr=.001),torch.optim.Adam(head.parameters(),lr=.001)
        torch.manual_seed(71);old,_,_ = base.forward_train(x,targets,**kwargs)
        torch.manual_seed(71);new,pred,_ = head.forward_train(x,targets,**kwargs)
        self.assertIn('candidate_output_mask',pred)
        self.assertIn('loss_birs_fusion',new)
        for key in old:torch.testing.assert_close(old[key],new[key],rtol=0,atol=0)
        sum(old.values()).backward()
        sum(value for key,value in new.items() if key.startswith('loss_')).backward()
        for model in (base,head):clip_training_gradients(model,.15)
        for name,p in base.named_parameters():
            q = dict(head.named_parameters())[name]
            self.assertEqual(p.grad is None,q.grad is None,name)
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0,msg=name)
        opt1.step();opt2.step()
        for name,p in base.named_parameters():
            torch.testing.assert_close(p,dict(head.named_parameters())[name],rtol=0,atol=0,msg=name)


if __name__=='__main__':
    unittest.main()
