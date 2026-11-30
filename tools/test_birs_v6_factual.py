"""Factual supervision, auxiliary CF, explicit no-fusion modes and isolation."""
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import test_birs
import test_birs_v6
from propvg.models import build_head
from propvg.apis.train import clip_training_gradients
from propvg.apis.train import train_model
from propvg.apis.test import BIRSV6RankingAudit
from propvg.models.heads.binding_residual import pairwise_iou


class BIRSV6FactualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        options = dict(scoring_objective='factual',supervision_mode='iou')
        options.update(kwargs)
        return test_birs_v6.BIRSV6Tests().branch(**options)

    def forward(self, model, args=None, **refs):
        return test_birs_v6.BIRSV6Tests().forward(model,args,**refs)

    def test_policy_validation_and_inference_mode_checkpoint_switch(self):
        m = self.branch(isolate_upstream=False,detach_inputs=False,separate_gradient_clip=False)
        self.assertTrue(m.isolate_upstream and m.detach_inputs and m.separate_gradient_clip)
        self.assertEqual(int(m.schema_version),11)
        self.assertEqual((m.independent_loss_weight,m.ranking_loss_weight),(0.,0.))
        other = self.branch(ranking_mode='factual')
        other.load_state_dict(m.state_dict(),strict=True)
        torch.testing.assert_close(m.policy_signature,other.policy_signature,rtol=0,atol=0)
        for options in (dict(supervision_mode='legacy'),dict(ranking_mode='fusion'),
                        dict(scoring_objective='bad'),dict(factual_loss_weight=-1),dict(cf_aux_loss_weight=float('nan'))):
            with self.subTest(options=options),self.assertRaises(ValueError):
                self.branch(**options)

    def test_factual_bce_and_relative_auxiliary_formulas(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        out = self.forward(m,args)
        targets,labels = test_birs.BIRSTests().supervision()
        losses,metrics = m.loss(out,targets,args[-1],labels)
        self.assertEqual(set(losses),{'loss_birs_factual','loss_birs_cf'})
        gt = targets[0][0]/torch.tensor([200.,100.,200.,100.])
        iou = pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)
        pos = out['eligible'][0] & (iou>.5)
        neg = out['eligible'][0] & (iou==0)
        mask = pos | neg
        expected = F.binary_cross_entropy_with_logits(out['paired'][0,mask],pos[mask].float())
        torch.testing.assert_close(losses['loss_birs_factual'],expected)
        p = (pos & out['cf_eligible'][0]).nonzero(as_tuple=True)[0]
        n = (neg & out['cf_eligible'][0]).nonzero(as_tuple=True)[0]
        n = n[args[6][0,n,0].detach().argsort(descending=True,stable=True)[:8]]
        expected = .1*F.softplus(out['raw_binding'][0,n][None]-out['raw_binding'][0,p][:,None]).mean()
        torch.testing.assert_close(losses['loss_birs_cf'],expected)
        self.assertGreater(float(metrics['factual_samples']),0)
        self.assertGreater(float(metrics['cf_samples']),0)
        # GT may affect loss, but changing Hungarian labels cannot relabel BIRS.
        other,_ = m.loss(out,targets,args[-1],torch.zeros_like(labels))
        for key in losses:
            torch.testing.assert_close(losses[key],other[key])

    def test_added_losses_only_optimize_birs(self):
        for key in ('loss_birs_factual','loss_birs_cf'):
            m = self.branch()
            args = test_birs.BIRSTests().inputs()
            out = self.forward(m,args)
            targets,labels = test_birs.BIRSTests().supervision()
            losses,_ = m.loss(out,targets,args[-1],labels)
            losses[key].backward()
            for tensor in args[:7]:
                if torch.is_tensor(tensor) and tensor.is_leaf and tensor.requires_grad:
                    self.assertTrue(tensor.grad is None or tensor.grad.count_nonzero()==0)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.parameters() if p.grad is not None),0)

    def test_one_reference_can_learn_factual_but_has_no_cf(self):
        m = self.branch(neighbour_topk=1)
        args = test_birs.BIRSTests().inputs()
        out = self.forward(m,args)
        self.assertTrue(out['eligible'].any())
        self.assertFalse(out['cf_eligible'].any())
        targets,labels = test_birs.BIRSTests().supervision()
        losses,_ = m.loss(out,targets,args[-1],labels)
        self.assertGreater(float(losses['loss_birs_factual']),0)
        self.assertEqual(float(losses['loss_birs_cf']),0)

    def test_empty_gt_reference_text_and_ddp_reduction(self):
        for kind in ('normal','missing','references','padding','invalid'):
            with self.subTest(kind=kind):
                m = self.branch()
                args = list(test_birs.BIRSTests().inputs())
                targets,labels = test_birs.BIRSTests().supervision()
                refs = {}
                if kind=='missing':
                    args[-1][0]['refer_target_index']=[]; targets=[torch.empty(0,4)];labels.zero_()
                if kind=='references':refs['reference_queries']=torch.full_like(args[0],float('nan'))
                if kind=='padding':args[4]=torch.ones_like(args[4])
                if kind=='invalid':args[1]=torch.zeros_like(args[1])
                out = self.forward(m,args,**refs)
                losses,_ = m.loss(out,targets,args[-1],labels)
                with patch('torch.distributed.is_initialized',return_value=True), \
                     patch('torch.distributed.get_world_size',return_value=2), \
                     patch('torch.distributed.all_reduce',side_effect=lambda value:value.mul_(2)):
                    doubled,_ = m.loss(out,targets,args[-1],labels)
                for key in losses:
                    torch.testing.assert_close(losses[key],doubled[key])
                    if kind!='normal':self.assertEqual(float(losses[key]),0)
                sum(losses.values()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_factual_output_uses_support_not_drop_and_gt_free(self):
        m = self.branch(ranking_mode='factual').eval();m.mark_optimizer_step()
        args = list(test_birs.BIRSTests().inputs())
        with torch.no_grad():
            out = self.forward(m,args)
            args[-1][0]['refer_target_index']=[]
            other = self.forward(m,args)
        for key in ('final_logits','ranking_priority','birs_logits','target_indices'):
            torch.testing.assert_close(out[key],other[key],rtol=0,atol=0)
        torch.testing.assert_close(out['birs_logits'].squeeze(-1),out['paired'])
        for bi,order in enumerate(out['after_orders']):
            ranked = order[out['eligible'][bi,order]]
            values = out['paired'][bi,ranked]
            self.assertTrue(bool((values[:-1]>=values[1:]).all()))
        audit = BIRSV6RankingAudit(m,torch.device('cpu'))
        audit._capture(m,(),out)
        torch.testing.assert_close(audit.output['independent_logits'],out['paired'])
        targets,_ = test_birs.BIRSTests().supervision()
        metas = test_birs.BIRSTests().inputs()[-1]
        audit.observe([targets[0][0]],metas)
        self.assertEqual(len(audit.totals),15)
        # Independent factual and selected factual output use identical pools.
        torch.testing.assert_close(audit.totals[4:7],audit.totals[7:10])
        with patch('propvg.apis.test.is_main',return_value=True), \
             patch('propvg.apis.test.get_root_logger') as logger,patch('propvg.apis.test.log_metrics'):
            audit.report('val',False)
        self.assertTrue(any('factual vs CRS' in call.args[0] for call in logger.return_value.info.call_args_list))
        audit.close()

    def test_real_head_shadow_output_gradients_and_update_match_base(self):
        options = test_birs.BIRSTests().head_options()
        options.update(enable_birs=False,enable_detector_topk=False)
        torch.manual_seed(100);base = build_head(options)
        options.update(enable_birs=True,birs=dict(version='v6',model_dim=16,num_heads=4,
                       reference_topk=8,max_targets=6,checkpoint_chunks=True,geometry_mode='direction_distance',
                       scoring_objective='factual',supervision_mode='iou',ranking_mode='crs'))
        torch.manual_seed(100);head = build_head(options)
        x = torch.randn(1,768,8,8)
        targets = dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],
                       img_metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])])
        args = dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                    lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        opt1 = torch.optim.Adam(base.parameters(),lr=.001)
        opt2 = torch.optim.Adam(head.parameters(),lr=.001)
        torch.manual_seed(71);old,_,_ = base.forward_train(x,targets,**args)
        torch.manual_seed(71);new,pred,_ = head.forward_train(x,targets,**args)
        self.assertNotIn('ranking_priority',pred)
        self.assertNotIn('candidate_output_mask',pred)
        self.assertIn('loss_birs_factual',new)
        self.assertNotIn('loss_birs_final',new)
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
        base.eval();head.eval();head.birs.mark_optimizer_step()
        with torch.no_grad():a,_ = base.forward_test(x,targets=targets,with_mask=False,**args);b,_ = head.forward_test(x,targets=targets,with_mask=False,**args)
        for key in ('pred_bbox_allobj','pred_class_allobj','refer_label'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        self.assertNotIn('candidate_output_mask',b)

    def test_training_loop_collects_factual_loss_without_old_final_key(self):
        from mmcv import Config
        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.tensor(1.))
                self.register_buffer('trained_steps',torch.tensor(0))
                self.version,self.scoring_objective,self.detach_inputs = 'v6','factual',True
                self.factual_loss_weight,self.cf_aux_loss_weight = 1.,.1
            def mark_optimizer_step(self):
                self.trained_steps += 1
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.base = torch.nn.Parameter(torch.tensor(1.))
                self.head = torch.nn.Module();self.head.birs = Branch()
            def forward(self,**kwargs):
                return dict(loss_det=self.base.square(),loss_birs_factual=(self.head.birs.weight-2).square(),
                            loss_birs_cf=self.head.birs.weight.square()*.1,
                            metric_birs_supervised_samples=torch.tensor(0.),
                            metric_birs_factual_samples=torch.tensor(1.),metric_birs_cf_samples=torch.tensor(1.)),None
        model = Model()
        cfg = Config(dict(distributed=False,use_fp16=False,grad_norm_clip=.15,log_interval=100,
                          world_size=1,data=dict(samples_per_gpu=1)))
        opt = torch.optim.Adam(model.parameters(),lr=.01)
        with patch('propvg.apis.train.extract_data',side_effect=lambda value:value), \
             patch('propvg.apis.train.is_main',return_value=False):
            train_model(0,cfg,model,opt,[{}])
        self.assertGreater(float(model.head.birs.weight),1.)
        self.assertEqual(int(model.head.birs.trained_steps),1)


if __name__=='__main__':
    unittest.main()
