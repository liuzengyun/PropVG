"""Candidate utility gate: labels, normalization, gradient boundaries and compatibility."""
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
import test_birs
import test_birs_v6
import test_birs_v6_fusion
from propvg.apis.test import BIRSV6RankingAudit


class CandidateGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        return test_birs_v6_fusion.BIRSV6FusionTests().branch(fusion_gate_mode='candidate',**kwargs)

    def fixture(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        out = test_birs_v6.BIRSV6Tests().forward(m,args)
        targets,labels = test_birs.BIRSTests().supervision()
        losses,metrics = m.loss(out,targets,args[-1],labels)
        return m,args,out,targets,labels,losses,metrics

    def test_formula_and_detached_inputs(self):
        m,args,out,*_ = self.fixture()
        self.assertEqual(int(m.schema_version),13)
        self.assertFalse(hasattr(m,'fusion_logit'))
        gate = out['fusion_gate']
        torch.testing.assert_close(gate[out['eligible']],torch.full_like(gate[out['eligible']],.05))
        base = args[6].detach().squeeze(-1)
        torch.testing.assert_close(out['fusion_logits'].sigmoid(),(1-gate)*base.sigmoid()+gate*out['paired'].sigmoid())
        out['fusion_gate_logits'].sum().backward()
        self.assertTrue(all(p.grad is None or p.grad.count_nonzero()==0 for n,p in m.named_parameters() if not n.startswith('fusion_gate.')))

    def test_loss_gradient_routes(self):
        for name in ('loss_birs_factual','loss_birs_cf','loss_birs_fusion','loss_birs_gate'):
            m,args,out,targets,labels,losses,metrics = self.fixture()
            losses[name].backward()
            gate = sum(float(p.grad.abs().sum()) for n,p in m.named_parameters() if n.startswith('fusion_gate.') and p.grad is not None)
            scorer = sum(float(p.grad.abs().sum()) for n,p in m.named_parameters() if not n.startswith('fusion_gate.') and p.grad is not None)
            self.assertEqual(gate>0,name=='loss_birs_gate',name)
            self.assertEqual(scorer>0,name!='loss_birs_gate',name)
            for tensor in args[:7]:
                if torch.is_tensor(tensor) and tensor.is_leaf and tensor.requires_grad:
                    self.assertTrue(tensor.grad is None or tensor.grad.count_nonzero()==0,name)

    def test_exact_advantage_formula_and_ddp(self):
        from propvg.models.heads.binding_residual import pairwise_iou
        m,args,out,targets,labels,losses,metrics = self.fixture()
        h,w = args[-1][0]['img_shape'][:2]
        gt = targets[0][0]/torch.tensor([w,h,w,h])
        iou = pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)
        legal = out['eligible'][0]&((iou>.5)|(iou==0))
        y = (iou[legal]>.5).float()
        base = F.binary_cross_entropy_with_logits(out['crs_logits'][0,legal,0].detach(),y,reduction='none')
        fact = F.binary_cross_entropy_with_logits(out['paired'][0,legal].detach(),y,reduction='none')
        weight = (base-fact).abs()
        expected = m.gate_loss_weight*(F.binary_cross_entropy_with_logits(out['fusion_gate_logits'][0,legal],(fact<base).float(),reduction='none')*weight).sum()/weight.sum()
        torch.testing.assert_close(losses['loss_birs_gate'],expected)
        with patch('torch.distributed.is_initialized',return_value=True), patch('torch.distributed.get_world_size',return_value=2), patch('torch.distributed.all_reduce',side_effect=lambda x:x.mul_(2)):
            other,_ = m.loss(out,targets,args[-1],labels)
        for key in losses:torch.testing.assert_close(losses[key],other[key])

    def test_ties_empty_and_no_reference(self):
        m,args,out,targets,labels,_,_ = self.fixture()
        # Equal per-candidate logits -> equal errors -> zero gate loss/weight.
        out['crs_logits'] = out['paired'].detach()[...,None]
        losses,metrics = m.loss(out,targets,args[-1],labels)
        self.assertEqual(float(losses['loss_birs_gate']),0)
        self.assertEqual(float(metrics['gate_weight_sum']),0)
        args[-1][0]['refer_target_index']=[]
        losses,_ = m.loss(out,[torch.empty(0,4)],args[-1],labels)
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        m.eval();m.mark_optimizer_step()
        out = test_birs_v6.BIRSV6Tests().forward(m,args,reference_queries=torch.full_like(args[0],float('nan')))
        self.assertEqual(float(out['fusion_gate'].sum()),0)
        torch.testing.assert_close(out['fusion_logits'],args[6].detach().squeeze(-1))

    def test_help_opens_gate_and_harm_closes_gate(self):
        from propvg.models.heads.binding_residual import pairwise_iou
        for helpful in (True,False):
            m,args,out,targets,labels,_,_ = self.fixture()
            h,w = args[-1][0]['img_shape'][:2]
            gt = targets[0][0]/torch.tensor([w,h,w,h])
            y = (pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)>.5).float()
            out['crs_logits'] = torch.zeros_like(out['crs_logits'])
            out['paired'] = ((2*y-1)*(2 if helpful else -2))[None]
            losses,_ = m.loss(out,targets,args[-1],labels)
            losses['loss_birs_gate'].backward()
            gradient = float(m.fusion_gate[-1].bias.grad)
            self.assertLess(gradient,0) if helpful else self.assertGreater(gradient,0)

    def test_modes_share_policy_and_eval_mean_gate(self):
        m,args,out,targets,labels,_,_ = self.fixture()
        for mode in ('crs','factual','fusion'):
            other = self.branch(ranking_mode=mode)
            other.load_state_dict(m.state_dict(),strict=True)
        audit = BIRSV6RankingAudit(m,torch.device('cpu'))
        audit._capture(m,(),out);audit.observe([targets[0][0]],args[-1])
        with patch('propvg.apis.test.is_main',return_value=True), patch('propvg.apis.test.get_root_logger'), patch('propvg.apis.test.log_metrics') as tracker:
            audit.report('val',False)
        self.assertAlmostEqual(tracker.call_args.args[0]['val/birs_v6/fusion_alpha'],.05,places=6)
        audit.close()

    def test_real_head_base_adam_update_unchanged(self):
        original = test_birs_v6_fusion.build_head
        def build(options):
            if options.get('enable_birs'):
                options['birs']['fusion_gate_mode']='candidate'
            return original(options)
        with patch('test_birs_v6_fusion.build_head',side_effect=build):
            test_birs_v6_fusion.BIRSV6FusionTests().test_real_head_fused_losses_leave_base_update_identical()


if __name__=='__main__':
    unittest.main()
