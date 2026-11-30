"""Reference-only v7: scoring isolation, V1 pairs, gradients and legacy safety."""
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn import functional as F

import test_birs
import test_birs_v5
from propvg.models import build_head
from propvg.models.heads.binding_residual import pairwise_iou
from propvg.models.heads.binding_residual_v7 import ReferenceOnlyBindingResidualScoring
from propvg.utils.checkpoint import _validate_birs_checkpoint


class BIRSV7Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        torch.manual_seed(122)
        options = dict(hidden_channels=16, model_dim=16, num_heads=4,
                       reference_topk=8, seed_topk=2, min_targets=3, max_targets=7,
                       num_groups=2, chunk_size=2, checkpoint_chunks=False,
                       geometry_mode='direction_distance')
        options.update(kwargs)
        return ReferenceOnlyBindingResidualScoring(**options)

    def forward(self, m, args=None, **kwargs):
        return test_birs_v5.BIRSV5Tests().forward(m, args, **kwargs)

    def test_shapes_and_no_target_projection_or_null_parameters(self):
        m = self.branch()
        self.assertEqual(m.version, 'v7');self.assertEqual(int(m.schema_version), 16)
        self.assertEqual(m.pair_encoder[0].in_features, 32)
        self.assertEqual(m.support[0].in_features, 32)
        self.assertEqual(list(m.target_projection.parameters()), [])
        self.assertEqual(list(m.null_logit.parameters()), [])
        out = self.forward(m)
        self.assertEqual(out['scores'].shape, (1, 8, 1))
        self.assertLessEqual(int(out['local_reference_valid'].sum(-1).max()), 4)

    def test_scorer_is_exactly_invariant_to_target_appearance(self):
        m = self.branch()
        reference, geometry = torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16)
        target = torch.randn(1, 2, 16, requires_grad=True)
        text, padding, sentence = torch.randn(1, 6, 16), torch.zeros(1, 6, dtype=torch.bool), torch.randn(1,16)
        legal = torch.tensor([[[1,1,1,1],[1,1,0,0]]], dtype=torch.bool)
        a = m._score_local(target, reference, geometry, text, padding, sentence, legal)
        b = m._score_local(target*1000+999, reference, geometry, text, padding, sentence, legal)
        for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertIsNone(torch.autograd.grad(a[0].sum(),target,allow_unused=True)[0])

    def test_forward_support_uses_references_and_text_not_target_appearance(self):
        m=self.branch();args=test_birs.BIRSTests().inputs()
        refs=torch.randn_like(args[0],requires_grad=True)
        out=self.forward(m,args,reference_queries=refs)
        out['selected_support'].sum().backward()
        self.assertIsNone(args[0].grad)
        self.assertGreater(float(refs.grad.abs().sum()),0)
        self.assertGreater(float(args[3].grad.abs().sum()),0)
        self.assertIsNone(args[1].grad)

    def test_v5_retrieval_controls_and_untrained_safeguard_unchanged(self):
        m=self.branch();v5=test_birs_v5.BIRSV5Tests().branch(geometry_mode='direction_distance',
            neighbour_topk=4,reference_confidence_threshold=.2,use_pair_product=False)
        args=test_birs.BIRSTests().inputs();a,b=self.forward(m,args),self.forward(v5,args)
        for key in ('groups','target_indices','target_valid','local_reference_indices','local_reference_valid','eligible','output_mask'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        m.eval();out=self.forward(m,args)
        self.assertEqual(float(out['delta'].abs().sum()),0)
        m.trained_steps.fill_(1);out=self.forward(m,args)
        torch.testing.assert_close(out['delta'],out['raw_binding']*out['strength'])

    def test_binding_loss_matches_v1_pair_formula_and_no_beta_gradient(self):
        m=self.branch(negative_topk=2,binding_loss_weight=.5)
        args=test_birs.BIRSTests().inputs();out=self.forward(m,args)
        targets,labels=test_birs.BIRSTests().supervision()
        out['groups']=torch.zeros_like(out['groups'])
        drop=torch.linspace(-.2,.5,8).reshape(1,8).requires_grad_()
        out['raw_binding']=drop
        losses,metrics=m.loss(out,targets,args[-1],labels)
        gt=targets[0][0]/torch.tensor([200.,100.,200.,100.])
        iou=pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)
        allowed=out['valid'][0]&out['eligible'][0]&out['candidate_mask'][0]
        p=((labels[0]>0)&(iou>=.5)&allowed).nonzero(as_tuple=True)[0]
        n=((labels[0]==0)&(iou==0)&allowed).nonzero(as_tuple=True)[0]
        n=n[out['base_scores'][0,n].argsort(descending=True,stable=True)[:2]]
        self.assertGreater(len(p),0);self.assertGreater(len(n),0)
        expected=.5*F.softplus(drop[0,n][None]-drop[0,p][:,None]).mean()
        torch.testing.assert_close(losses['loss_birs_binding'],expected)
        self.assertEqual(float(metrics['binding_samples']),1)
        self.assertEqual(float(metrics['binding_pairs']),len(p)*len(n))
        losses['loss_birs_binding'].backward()
        self.assertLess(float(drop.grad[0,p].sum()),0)
        self.assertGreater(float(drop.grad[0,n].sum()),0)
        self.assertEqual(float(m.strength_logit.grad.abs().sum()),0)

    def test_same_cluster_no_pairs_and_loss_disabled(self):
        args=test_birs.BIRSTests().inputs();targets,labels=test_birs.BIRSTests().supervision()
        for weight in (0,.5):
            m=self.branch(binding_loss_weight=weight);out=self.forward(m,args)
            if weight:out['groups']=torch.arange(8)[None]
            losses,metrics=m.loss(out,targets,args[-1],labels)
            self.assertEqual(float(losses['loss_birs_binding']),0)
            self.assertEqual(float(metrics['binding_samples']),0)
            losses['loss_birs_binding'].backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_binding_loss_alone_trains_scorer_and_shared_inputs(self):
        m=self.branch();args=test_birs.BIRSTests().inputs()
        refs=torch.randn_like(args[0],requires_grad=True)
        out=self.forward(m,args,reference_queries=refs)
        out['groups']=torch.zeros_like(out['groups'])
        targets,labels=test_birs.BIRSTests().supervision()
        losses,metrics=m.loss(out,targets,args[-1],labels)
        self.assertGreater(float(metrics['binding_pairs']),0)
        losses['loss_birs_binding'].backward()
        for module in (m.reference_projection,m.geometry_projection,m.pair_encoder,m.text_attention,m.support):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()),0)
        self.assertGreater(float(refs.grad.abs().sum()),0)
        self.assertGreater(float(args[3].grad.abs().sum()),0)
        self.assertIsNone(args[0].grad)
        self.assertEqual(float(m.strength_logit.grad.abs().sum()),0)

    def test_beta_multiplier_train_eval_and_diagnostics(self):
        a=self.branch();b=self.branch(beta_multiplier=5)
        b.load_state_dict(a.state_dict(),strict=True)
        args=test_birs.BIRSTests().inputs()
        for training in (True,False):
            a.train(training);b.train(training)
            a.trained_steps.fill_(1);b.trained_steps.fill_(1)
            with b.diagnostics():out_b=self.forward(b,args)
            out_a=self.forward(a,args)
            torch.testing.assert_close(out_b['delta'],out_a['delta']*5)
            for key in ('selected_support','selected_controls','raw_binding'):
                torch.testing.assert_close(out_a[key],out_b[key],rtol=0,atol=0)
            targets,labels=test_birs.BIRSTests().supervision()
            with b.diagnostics():b.loss(out_b,targets,args[-1],labels)
            self.assertIn('binding_pairs',out_b['diagnostics'])

    def test_joint_full_bce_and_all_parameters_ddp_safe(self):
        m=self.branch(checkpoint_chunks=True);args=test_birs.BIRSTests().inputs()
        refs=torch.randn_like(args[0],requires_grad=True)
        out=self.forward(m,args,reference_queries=refs)
        targets,labels=test_birs.BIRSTests().supervision();losses,_=m.loss(out,targets,args[-1],labels)
        self.assertEqual(set(losses),{'loss_birs_crs','loss_birs_final','loss_birs_binding'})
        valid=out['valid'];base=out['crs_logits'].squeeze(-1);final=out['final_logits'].squeeze(-1)
        expected=lambda z:(F.binary_cross_entropy_with_logits(z,labels,reduction='none')*valid).sum()/valid.sum()
        torch.testing.assert_close(losses['loss_birs_crs'],expected(base))
        torch.testing.assert_close(losses['loss_birs_final'],.5*expected(final))
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        self.assertGreater(float(refs.grad.abs().sum()),0)
        self.assertGreater(float(args[6].grad.abs().sum()),0)

    def test_edge_cases_and_missing_positive_skip(self):
        for kind in ('no_gt','no_references','all_padding','invalid','single_reference','positive_outside'):
            m=self.branch(checkpoint_chunks=True);args=list(test_birs.BIRSTests().inputs())
            targets,labels=test_birs.BIRSTests().supervision()
            if kind=='no_gt':args[-1]=[dict(args[-1][0],refer_target_index=[])]
            if kind=='no_references':args[2]=torch.full_like(args[2],float('nan'))
            if kind=='all_padding':args[4]=torch.ones_like(args[4])
            if kind=='invalid':args[1]=torch.zeros_like(args[1])
            if kind=='single_reference':m.neighbour_topk=1
            out=self.forward(m,args)
            if kind=='positive_outside':out['eligible'][:,0]=False
            losses,metrics=m.loss(out,targets,args[-1],labels)
            self.assertTrue(all(torch.isfinite(v) for v in losses.values()),kind)
            if kind!='all_padding':self.assertEqual(float(metrics['binding_samples']),0,kind)
            sum(losses.values()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),kind)

    def test_ddp_counts_and_global_normalization(self):
        m=self.branch();args=test_birs.BIRSTests().inputs();out=self.forward(m,args)
        out['groups']=torch.zeros_like(out['groups'])
        targets,labels=test_birs.BIRSTests().supervision()
        local,stats=m.loss(out,targets,args[-1],labels)
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=3), \
             patch('torch.distributed.all_reduce',side_effect=lambda v:v.mul_(3)):
            global_loss,global_stats=m.loss(out,targets,args[-1],labels)
        for key in local:torch.testing.assert_close(local[key],global_loss[key])
        for key in ('binding_samples','binding_pairs','corrected_count','harmed_count','batch_samples'):
            torch.testing.assert_close(global_stats[key],stats[key]*3)
        for key in ('binding_win_rate','binding_gap'):torch.testing.assert_close(global_stats[key],stats[key])

    def test_checkpoints_strict_and_loss_only_options_compatible(self):
        def wrap(m):return SimpleNamespace(head=SimpleNamespace(birs=m))
        a=self.branch();b=self.branch(binding_loss_weight=0,negative_topk=1)
        state={'head.birs.'+k:v for k,v in a.state_dict().items()}
        _validate_birs_checkpoint(wrap(b),state);b.load_state_dict(a.state_dict(),strict=True)
        old=test_birs_v5.BIRSV5Tests().branch(geometry_mode='direction_distance')
        with self.assertRaises(ValueError):_validate_birs_checkpoint(wrap(old),state)
        oldstate={'head.birs.'+k:v for k,v in old.state_dict().items()}
        with self.assertRaises(ValueError):_validate_birs_checkpoint(wrap(a),oldstate)

    def test_config_selection_and_legacy_default_preserved(self):
        path=Path(__file__).resolve().parents[1]/'configs/aerialvg/PropVG-aerialvg.py'
        source=path.read_text();old={};new={}
        exec(compile(source,str(path),'exec'),old)
        exec(compile(re.sub(r'(?m)^birs_version = "[^"]+"','birs_version = "v7"',source),str(path),'exec'),new)
        options=new['model']['head']['birs']
        self.assertEqual(options['version'],'v7');self.assertEqual(options['binding_loss_weight'],.5)
        for key in ('enable_birs','enable_bcem','enable_grab','teacher','work_dir'):
            self.assertEqual(old[key],new[key])
        for key in ('beta_multiplier','seed_topk','min_targets','max_targets','reference_topk','duplicate_iou',
                    'neighbour_topk','reference_confidence_threshold','permutations','initial_strength',
                    'max_strength','final_mix','detach_inputs','checkpoint_chunks'):
            self.assertEqual(old['birs'][key],options[key],key)
        ReferenceOnlyBindingResidualScoring(hidden_channels=256,**options)

    def test_reject_invalid_options(self):
        for opts in ({'binding_loss_weight':-1},{'binding_loss_weight':float('nan')},
                     {'binding_loss_weight':True},{'negative_topk':0},{'negative_topk':True},
                     {'negative_topk':1.5},{'allow_null':True},{'use_pair_product':True}):
            with self.subTest(opts=opts),self.assertRaises(ValueError):self.branch(**opts)

    def test_real_head_train_eval_and_baseline_initialization_unchanged(self):
        options=test_birs.BIRSTests().head_options();options.pop('birs',None);options['enable_birs']=False
        torch.manual_seed(100);baseline=build_head(options);rng=torch.get_rng_state()
        options.update(enable_birs=True,birs=dict(version='v7',model_dim=16,num_heads=4,
            reference_topk=8,max_targets=6,checkpoint_chunks=True))
        torch.manual_seed(100);head=build_head(options)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for key,value in baseline.state_dict().items():torch.testing.assert_close(value,head.state_dict()[key],rtol=0,atol=0)
        x=torch.randn(1,768,8,8);metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        losses,pred,_=head.forward_train(x,targets,**args)
        self.assertIn('candidate_output_mask',pred)
        self.assertIn('loss_birs_binding',losses);self.assertIn('loss_refer',losses)
        self.assertNotIn('loss_birs_crs',losses)
        sum(v for key,v in losses.items() if key.startswith('loss_')).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
        head.birs.mark_optimizer_step();head.eval()
        with torch.no_grad():pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
        self.assertLessEqual(int(pred['candidate_output_mask'].sum()),6)
        q=torch.randn(1,8,256);raw=torch.randn_like(q);boxes=torch.rand(1,8,4);classes=torch.randn(1,8,2)
        with patch.object(head.birs,'forward',return_value={}) as call:
            head._binding_residual(q,boxes,classes,torch.randn(1,8,256),args['lan_mask'],
                torch.rand(1,8,1),torch.rand(1,8,1),metas,raw,boxes,classes,None)
        torch.testing.assert_close(call.call_args.kwargs['reference_queries'],head.refer_adapter(raw))


if __name__=='__main__':unittest.main()
