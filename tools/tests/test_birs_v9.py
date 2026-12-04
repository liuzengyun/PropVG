"""V9 pre-CRS contracts, math, gradient routing and legacy regressions (CPU)."""
import copy
import re
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from datetime import timedelta
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import test_birs
from propvg.models import build_head
from propvg.models import HEADS
from propvg.models.heads.REFHead import CRS
from propvg.models.heads.binding_residual import pairwise_iou
from propvg.models.heads.binding_residual_v9 import CounterfactualCRSScoring
from propvg.utils.checkpoint import _validate_birs_checkpoint, _validate_crs_checkpoint


class BIRSV9Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        options = dict(hidden_channels=16, model_dim=16, num_heads=4,
                       num_groups=2, reference_topk=8, chunk_size=2, checkpoint_chunks=False)
        options.update(kwargs)
        return CounterfactualCRSScoring(**options)

    def forward(self, m, args=None, crs=None, **kwargs):
        args = args or test_birs.BIRSTests().inputs()
        q, boxes, classes, text, mask, _, _, metas = args
        crs = crs if crs is not None else CRS(16).eval()
        defaults = dict(reference_queries=q, reference_boxes=boxes, reference_classes=classes)
        defaults.update(kwargs)
        return m(q, boxes, classes, text, mask, metas, crs, **defaults)

    def learned(self, **kwargs):
        m = self.branch(**kwargs)
        nn.init.normal_(m.support[-1].weight, std=.2)
        return m

    def test_identity_init_calls_crs_once_preserves_all_candidates(self):
        args = test_birs.BIRSTests().inputs()
        for mask in (args[4], args[4].bool()):
            inputs = list(args); inputs[4] = mask
            m, crs = self.branch().eval(), CRS(16).eval()
            expected = crs(args[0], args[3], mask, return_logits=True)
            with patch.object(crs, 'forward', wraps=crs.forward) as call:
                out = self.forward(m, inputs, crs)
            self.assertEqual(call.call_count, 1)
            torch.testing.assert_close(out['scores'], expected[0], rtol=0, atol=0)
            torch.testing.assert_close(out['final_logits'], expected[2], rtol=0, atol=0)
            torch.testing.assert_close(out['query_scale'], torch.ones(1,8), rtol=0, atol=0)
            self.assertEqual(out['scores'].shape, (1,8,1))
            self.assertNotIn('ranking_priority', out)
            self.assertNotIn('output_mask', out)
            self.assertEqual(out['raw_binding'].count_nonzero(), 0)
            self.assertEqual(float(m.crs_gamma), 0)
            self.assertFalse(any('strength' in k or 'mrsm' in k or 'null_logit' in k for k in m.state_dict()))

    def test_crs_internal_weight_formula_and_legacy_no_new_parameters(self):
        crs, args = CRS(16).eval(), test_birs.BIRSTests().inputs()
        before = {k:v.clone() for k,v in crs.state_dict().items()}
        info, offset = {}, torch.linspace(-2,2,8).reshape(1,8,1)
        out = crs(args[0], args[3], args[4], return_logits=True,
                  binding_offset=offset, binding_diagnostics=info)
        pooled = crs.text_pooler(args[3],args[4]).unsqueeze(1)
        expected_weight = (crs.refer_linear(pooled).reshape(1,1,1)+offset).sigmoid()
        torch.testing.assert_close(info['sentence_weight'],expected_weight)
        torch.testing.assert_close(out[2],info['sentence_logit']*expected_weight+info['word_logit']*(1-expected_weight))
        for key, value in before.items():
            torch.testing.assert_close(value,crs.state_dict()[key],rtol=0,atol=0)

    def test_center_only_eligible_group_no_std_and_singleton_zero(self):
        m = self.branch(num_groups=3)
        d = torch.tensor([[1.,3.,100.,5.,7.,9.]],requires_grad=True)
        group = torch.tensor([[0,0,0,1,2,-1]])
        eligible = torch.tensor([[1,1,0,1,1,0]],dtype=torch.bool)
        center,effective = m.center_binding(d,group,eligible)
        torch.testing.assert_close(center,torch.tensor([[-1.,1.,0.,0.,0.,0.]]))
        self.assertEqual(int(effective.sum()),2)
        m.center_by_cluster=False
        torch.testing.assert_close(m.center_binding(d,group,eligible)[0],d.masked_fill(~eligible,0))

    def test_changed_controls_and_degenerate_reference_fallback(self):
        geo = torch.zeros(1,2,3,3); legal=torch.tensor([[[1,1,0],[1,0,0]]],dtype=torch.bool)
        changed = geo.clone();changed[:,:,2]=100
        self.assertFalse(self.branch().changed_control(geo,changed,legal).any())
        changed[:,:,0]=1
        self.assertEqual(self.branch().changed_control(geo,changed,legal).tolist(),[[True,False]])
        m,args,crs=self.learned(),list(test_birs.BIRSTests().inputs()),CRS(16).eval()
        for count in (0,1):
            classes=torch.tensor([[[-20.,20.]]]).expand(1,8,2).clone()
            if count:classes[:,2]=torch.tensor([20.,-20.])
            out=self.forward(m,args,crs,reference_classes=classes)
            self.assertFalse(out['eligible'].any())
            self.assertEqual(float(out['raw_binding'].abs().sum()),0)
            self.assertEqual(float((out['query_scale']-1).abs().sum()),0)
            torch.testing.assert_close(out['scores'],crs(args[0],args[3],args[4])[0],rtol=0,atol=0)

    def test_internal_path_works_without_query_scaling(self):
        m,crs=self.learned(rescale_queries=False,num_groups=1),CRS(16).eval()
        m.crs_gamma.data.fill_(2)
        with m.diagnostics():out=self.forward(m,crs=crs)
        m.calibrate_crs=False
        other=self.forward(m,crs=crs)
        self.assertGreater(float(out['centered_binding'].abs().sum()),0)
        torch.testing.assert_close(out['query_scale'],torch.ones_like(out['query_scale']))
        # Same input query/attention, different INTERNAL sentence/word weight.
        torch.testing.assert_close(out['attention'][0],other['attention'][0],rtol=0,atol=0)
        self.assertGreater(float((out['final_logits']-other['final_logits']).abs().sum()),0)
        self.assertIn('sentence_weight',out['diagnostics'])

    def test_joint_gradients_and_detach_switch(self):
        for detach in (False,True):
            m,crs=self.learned(detach_inputs=detach,num_groups=1),CRS(16).eval()
            args=test_birs.BIRSTests().inputs();refs=torch.randn_like(args[0],requires_grad=True)
            out=self.forward(m,args,crs,reference_queries=refs)
            targets,labels=test_birs.BIRSTests().supervision()
            losses,_=m.loss(out,targets,args[-1],labels)
            total=F.binary_cross_entropy(out['scores'].squeeze(-1),labels)+sum(losses.values())
            total.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
            for tensor in (args[0],args[3],refs):
                if detach:self.assertTrue(tensor.grad is None or tensor.grad.abs().sum()==0)
                else:self.assertGreater(float(tensor.grad.abs().sum()),0)
            self.assertIsNone(args[1].grad);self.assertIsNone(args[2].grad)
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in crs.parameters() if p.grad is not None),0)
            if not detach:self.assertGreater(float(m.crs_gamma.grad.abs()),0)

    def test_binding_loss_formula_hard_negatives_and_no_duplicate_bce(self):
        m=self.branch(num_groups=1,binding_loss_weight=.5,negative_topk=2)
        args=test_birs.BIRSTests().inputs();out=self.forward(m,args)
        targets,labels=test_birs.BIRSTests().supervision()
        drop=torch.linspace(-.2,.5,8).reshape(1,8).requires_grad_()
        out['raw_binding']=drop
        losses,metrics=m.loss(out,targets,args[-1],labels)
        gt=targets[0][0]/torch.tensor([200.,100.,200.,100.])
        iou=pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)
        allowed=out['valid'][0]&out['eligible'][0]
        pos=((labels[0]>0)&(iou>=.5)&allowed).nonzero(as_tuple=True)[0]
        neg=((labels[0]==0)&(iou==0)&allowed).nonzero(as_tuple=True)[0]
        neg=neg[out['final_logits'][0,neg,0].detach().argsort(descending=True,stable=True)[:2]]
        self.assertGreater(len(pos)*len(neg),0)
        torch.testing.assert_close(losses['loss_birs_binding'],.5*F.softplus(drop[0,neg][None]-drop[0,pos][:,None]).mean())
        self.assertEqual(set(losses),{'loss_birs_binding'})
        self.assertEqual(float(metrics['binding_pairs']),len(pos)*len(neg))
        losses['loss_birs_binding'].backward()
        self.assertLess(float(drop.grad[0,pos].sum()),0)
        self.assertGreater(float(drop.grad[0,neg].sum()),0)
        targets[0][1]=torch.tensor([0.,0.,200.,100.])
        same,_=m.loss(out,targets,args[-1],labels)
        torch.testing.assert_close(losses['loss_birs_binding'],same['loss_birs_binding'])

    def test_no_pairs_all_padding_finite_and_every_parameter_in_graph(self):
        for checkpoint in (False,True):
            m=self.branch(checkpoint_chunks=checkpoint)
            args=list(test_birs.BIRSTests().inputs());args[4]=torch.ones_like(args[4])
            out=self.forward(m,args)
            self.assertTrue(torch.isfinite(out['scores']).all())
            self.assertFalse(out['eligible'].any())
            args[-1][0]['refer_target_index']=[]
            losses,metrics=m.loss(out,[torch.empty(0,4)],args[-1],torch.zeros(1,8))
            self.assertEqual(float(metrics['supervised_samples']),0)
            sum(losses.values()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_references_original_source_ids_and_padding_invariance(self):
        m,args=self.learned(),test_birs.BIRSTests().inputs()
        crs=CRS(16).eval()
        out=self.forward(m,args,crs)
        args[-1][0]['pad_shape']=(1000,2000)
        m.chunk_size=3
        other=self.forward(m,args,crs)
        for key in ('scores','raw_binding','centered_binding'):
            torch.testing.assert_close(out[key],other[key],rtol=1e-4,atol=1e-6)
        ids=torch.tensor([[2,3,4,6]])
        pruned=[x[:,ids[0]] if i in (0,1,2) else x for i,x in enumerate(args)]
        out=self.forward(m,pruned,crs,reference_queries=args[0],reference_boxes=args[1],
                         reference_classes=args[2],source_indices=ids)
        self.assertEqual(out['scores'].shape,(1,4,1))
        for j,source in enumerate(ids[0]):
            refs=out['local_reference_indices'][0,j]
            self.assertFalse((refs==source).any())
        self.assertEqual(out['reference_indices'].tolist(),[[2,3,4,1,6,0,5,7]])

    def test_nonfinite_features_or_boxes_do_not_contaminate_valid_predictions(self):
        m=self.learned()
        args=list(test_birs.BIRSTests().inputs())
        args[0]=args[0].detach().clone();args[0][0,6,0]=float('inf')
        args[1]=args[1].detach().clone();args[1][0,7,0]=float('nan')
        out=self.forward(m,args)
        self.assertFalse(out['valid'][0,6:].any())
        self.assertFalse(out['eligible'][0,6:].any())
        self.assertTrue(torch.isfinite(out['scores']).all())
        self.assertEqual(float((out['query_scale'][0,6:]-1).abs().sum()),0)

    def test_checkpoint_signature_and_existing_crs_owner(self):
        m=self.branch();wrapper=nn.Module();wrapper.head=nn.Module();wrapper.head.birs=m
        state=copy.deepcopy(wrapper.state_dict())
        _validate_birs_checkpoint(wrapper,state)
        for options in ({'calibrate_crs':False},{'rescale_queries':False},{'center_by_cluster':False}):
            wrapper.head.birs=self.branch(**options)
            with self.assertRaises(ValueError):_validate_birs_checkpoint(wrapper,state)
        wrapper.head.birs=m;wrapper.head.mrsm=CRS(16)
        _validate_crs_checkpoint(wrapper,wrapper.state_dict())

    def test_config_v9_and_legacy_defaults(self):
        root=Path(__file__).resolve().parents[2]
        for name in ('aerialvg','aerialsense'):
            path=root/'configs'/name/('PropVG-'+name+'.py');source=path.read_text()
            defaults={};exec(compile(source,str(path),'exec'),defaults)
            # User may currently select v9; explicitly select v8 for the
            # compatibility assertion instead of assuming the live switch.
            legacy={};exec(compile(re.sub(r'(?m)^birs_version = "[^"]+"','birs_version = "v8"',source),str(path),'exec'),legacy)
            self.assertEqual(legacy['birs']['version'],'v8')
            self.assertNotIn('bce_loss_weight',legacy['birs'])
            ns={};exec(compile(re.sub(r'(?m)^birs_version = "[^"]+"','birs_version = "v9"',source),str(path),'exec'),ns)
            options=ns['model']['head']['birs']
            self.assertEqual(options['version'],'v9')
            branch=CounterfactualCRSScoring(**options)
            self.assertFalse(branch.detach_inputs)
            self.assertTrue(branch.rescale_queries and branch.calibrate_crs)
            # The live experimental config may intentionally change this
            # weight; validate wiring, not the user's selected hyperparameter.
            self.assertEqual(branch.bce_loss_weight, options.get('bce_loss_weight',1.0))
            for key in ('enable_birs','enable_bcem','enable_grab','teacher','work_dir','num_queries'):
                if key in ns:self.assertEqual(ns[key],defaults[key])

    def test_bce_weight_scales_only_v9_refer_loss_and_its_gradients(self):
        options=test_birs.BIRSTests().head_options()
        options.update(enable_birs=True,birs=dict(version='v9',model_dim=16,num_heads=4,
                       reference_topk=8,num_groups=1,checkpoint_chunks=False))
        head=build_head(options)
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        torch.manual_seed(501);reference,pred,_=head.forward_train(x,targets,**args)
        original_grad=torch.autograd.grad(reference['loss_refer'],head.mrsm.refer_linear.weight)[0]
        state=copy.deepcopy(head.state_dict())
        for weight in (0.,.5,2.):
            head.birs.bce_loss_weight=weight
            torch.manual_seed(501);losses,other,_=head.forward_train(x,targets,**args)
            torch.testing.assert_close(losses['loss_refer'],reference['loss_refer']*weight)
            for key,value in reference.items():
                if key!='loss_refer':torch.testing.assert_close(losses[key],value,rtol=0,atol=0)
            gradient=torch.autograd.grad(losses['loss_refer'],head.mrsm.refer_linear.weight)[0]
            torch.testing.assert_close(gradient,original_grad*weight,rtol=1e-5,atol=1e-7)
            for key,value in pred.items():
                if value is not None:torch.testing.assert_close(value,other[key],rtol=0,atol=0)
            self.assertEqual(state.keys(),head.state_dict().keys())
            for key,value in state.items():torch.testing.assert_close(value,head.state_dict()[key],rtol=0,atol=0)
        # No new state/policy key: archived v9 weights still validate strictly.
        wrapper=nn.Module();wrapper.head=nn.Module();wrapper.head.birs=self.branch()
        saved=copy.deepcopy(wrapper.state_dict())
        wrapper.head.birs=self.branch(bce_loss_weight=2.)
        _validate_birs_checkpoint(wrapper,saved)

    def test_legacy_version_ignores_v9_only_bce_attribute(self):
        options=test_birs.BIRSTests().head_options()
        options.update(enable_birs=True,birs=dict(version='v8',model_dim=16,num_heads=4,
                       reference_topk=8,num_groups=2,checkpoint_chunks=False))
        head=build_head(options)
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        torch.manual_seed(502);expected,_,_=head.forward_train(x,targets,**args)
        head.birs.bce_loss_weight=0.
        torch.manual_seed(502);actual,_,_=head.forward_train(x,targets,**args)
        for key,value in expected.items():torch.testing.assert_close(value,actual[key],rtol=0,atol=0)

    def test_real_head_train_eval_keeps_baseline_initialization_and_single_crs(self):
        options=test_birs.BIRSTests().head_options();options.pop('birs',None);options['enable_birs']=False
        # This test compares full, original query ordering. Do not inherit
        # the active experiment's confidence sorting/cap from head_options().
        options.pop('enable_detector_topk',None);options['detector_topk']=0
        torch.manual_seed(100);baseline=build_head(options);rng=torch.get_rng_state()
        options.update(enable_birs=True,birs=dict(version='v9',model_dim=16,num_heads=4,
                                                reference_topk=8,num_groups=2,checkpoint_chunks=True))
        torch.manual_seed(100);head=build_head(options)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for key,value in baseline.state_dict().items():torch.testing.assert_close(value,head.state_dict()[key],rtol=0,atol=0)
        self.assertFalse(any('birs.crs.' in key for key in head.state_dict()))
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        with patch.object(head.mrsm,'forward',wraps=head.mrsm.forward) as call:
            losses,pred,_=head.forward_train(x,targets,**args)
        self.assertEqual(call.call_count,1)
        self.assertNotIn('candidate_output_mask',pred);self.assertNotIn('ranking_priority',pred)
        self.assertEqual(pred['refer_label'].shape,(1,8,1))
        self.assertIn('refer_logits',pred)
        self.assertEqual({k for k in losses if k.startswith('loss_birs_')},{'loss_birs_binding'})
        # Original literal all-query BCE remains exactly once, weight unchanged.
        with patch.object(head,'prepare_referring_targets',wraps=head.prepare_referring_targets) as matched:
            more,more_pred,_=head.forward_train(x,targets,**args)
        inds=matched.call_args.args
        labels=head.prepare_referring_targets(*inds)
        torch.testing.assert_close(more['loss_refer'],F.binary_cross_entropy(more_pred['refer_label'].reshape(-1),labels.reshape(-1))*head.loss_weight['refer'])
        sum(v for k,v in losses.items() if k.startswith('loss_')).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
        head.eval();baseline.eval()
        with torch.no_grad():
            pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
            old,_=baseline.forward_test(x,targets=targets,with_mask=False,**args)
        for key in old:
            if old[key] is not None:torch.testing.assert_close(old[key],pred[key],rtol=0,atol=0)

    def test_real_head_bcem_grab_detector_topk_combinations(self):
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        for grab,topk,bcem in ((False,True,True),(True,False,False),(True,True,True)):
            with self.subTest(grab=grab,topk=topk,bcem=bcem):
                options=test_birs.BIRSTests().head_options()
                options.update(enable_birs=True,enable_grab=grab,enable_detector_topk=topk,detector_topk=3,
                               enable_bcem=bcem,bcem=dict(context_dim=16,num_heads=4,sampling_mode='ray',
                               num_rays=8,geometry_mode='direction_distance',avoid_foreground=True),
                               birs=dict(version='v9',model_dim=16,num_heads=4,num_groups=2,reference_topk=8))
                head=build_head(options)
                with patch.object(head.detrloss,'forward',wraps=head.detrloss.forward) as detection, \
                     patch.object(head.birs,'forward',wraps=head.birs.forward) as binding, \
                     patch.object(head.mrsm,'forward',wraps=head.mrsm.forward) as scorer:
                    losses,pred,_=head.forward_train(x,targets,**args)
                self.assertEqual(scorer.call_count,1)
                self.assertEqual(detection.call_args.args[0].shape[2],8)
                self.assertEqual(binding.call_args.kwargs['reference_queries'].shape,(1,8,256))
                self.assertEqual(binding.call_args.kwargs['reference_boxes'].shape,(1,8,4))
                self.assertEqual(pred['refer_label'].shape[1],binding.call_args.args[0].shape[1])
                if topk:
                    self.assertLessEqual(pred['refer_label'].shape[1],3)
                    self.assertEqual(head.birs.reference_topk,3)
                self.assertNotIn('candidate_output_mask',pred)
                sum(v for k,v in losses.items() if k.startswith('loss_')).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
                head.eval()
                with torch.no_grad():pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
                self.assertTrue(torch.isfinite(pred['refer_label']).all())

    def test_all_128_and_256_candidates_batch_gt_free_forward(self):
        for count in (128,256):
            with self.subTest(count=count):
                m=self.learned(chunk_size=32).eval();crs=CRS(16).eval()
                q=torch.randn(2,count,16);text=torch.randn(2,64,16)
                boxes=torch.rand(2,count,4);boxes[...,2:]=.03
                classes=torch.randn(2,count,2);mask=torch.zeros(2,64,dtype=torch.long)
                # No refer_target_index/GT exists in these metadata dictionaries.
                metas=[dict(img_shape=(100,200),pad_shape=(256,256)) for _ in range(2)]
                with torch.no_grad():
                    out=m(q,boxes,classes,text,mask,metas,crs,
                          reference_queries=q,reference_boxes=boxes,reference_classes=classes)
                self.assertEqual(out['scores'].shape,(2,count,1))
                self.assertTrue(torch.isfinite(out['final_logits']).all())
                self.assertLessEqual(int(out['local_reference_valid'].sum(-1).max()),4)
                self.assertGreater(int(out['eligible'].sum()),0)

    def test_ddp_loss_global_valid_sample_normalization(self):
        m,args=self.branch(num_groups=1),test_birs.BIRSTests().inputs()
        out=self.forward(m,args);targets,labels=test_birs.BIRSTests().supervision()
        expected,metrics=m.loss(out,targets,args[-1],labels)
        # Identical data on all three ranks yields the same local normalized loss.
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=3), \
             patch('torch.distributed.all_reduce',side_effect=lambda v:v.mul_(3)):
            actual,global_metrics=m.loss(out,targets,args[-1],labels)
        torch.testing.assert_close(actual['loss_birs_binding'],expected['loss_birs_binding'])
        self.assertEqual(float(global_metrics['binding_samples']),3*float(metrics['binding_samples']))
        # Only this rank has a valid image: DDP gradient averaging needs x3 compensation.
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=3), \
             patch('torch.distributed.all_reduce',side_effect=lambda v:None):
            actual,_=m.loss(out,targets,args[-1],labels)
        torch.testing.assert_close(actual['loss_birs_binding'],3*expected['loss_birs_binding'])

    def test_legacy_head_versions_identical_to_pre_v9_git_source(self):
        """Execute the actual committed old class, not a second new-code branch."""
        root=Path(__file__).resolve().parents[2]
        source=subprocess.check_output(['git','show','HEAD:propvg/models/heads/REFHead.py'],cwd=str(root),text=True)
        if 'CounterfactualCRSScoring' in source:
            self.skipTest('HEAD already contains v9; run against its parent commit for this historical comparison')
        module=types.ModuleType('propvg.models.heads._pre_v9_regression')
        module.__package__='propvg.models.heads'
        with patch.object(HEADS,'register_module',return_value=lambda cls:cls):
            exec(compile(source,'git:HEAD/REFHead.py','exec'),module.__dict__)
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        for version in (None,'v1','v2','v3','v4','v5','v6','v7','v8'):
            with self.subTest(version=version):
                options=test_birs.BIRSTests().head_options();options['enable_birs']=version is not None
                if version is not None:
                    options['birs']=dict(version=version,model_dim=16,num_heads=4,num_groups=2,reference_topk=8)
                    if version not in ('v1','v2'):options['birs']['checkpoint_chunks']=False
                legacy_options=dict(options);legacy_options.pop('type')
                torch.manual_seed(197);old=module.REFHead(**legacy_options);old_rng=torch.get_rng_state()
                torch.manual_seed(197);new=build_head(options)
                self.assertTrue(torch.equal(old_rng,torch.get_rng_state()))
                self.assertEqual(old.state_dict().keys(),new.state_dict().keys())
                for key,value in old.state_dict().items():
                    torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
                torch.manual_seed(431);old_loss,old_pred,_=old.forward_train(x,targets,**args)
                torch.manual_seed(431);new_loss,new_pred,_=new.forward_train(x,targets,**args)
                self.assertEqual(old_loss.keys(),new_loss.keys())
                for key,value in old_loss.items():torch.testing.assert_close(value,new_loss[key],rtol=0,atol=0)
                for key,value in old_pred.items():
                    if value is not None:torch.testing.assert_close(value,new_pred[key],rtol=0,atol=0)
                sum(v for k,v in old_loss.items() if k.startswith('loss_')).backward()
                sum(v for k,v in new_loss.items() if k.startswith('loss_')).backward()
                for (_,a),(_,b) in zip(old.named_parameters(),new.named_parameters()):
                    if a.grad is None:self.assertIsNone(b.grad)
                    else:torch.testing.assert_close(a.grad,b.grad,rtol=0,atol=0)
                old.eval();new.eval()
                with torch.no_grad():
                    a,_=old.forward_test(x,targets=targets,with_mask=False,**args)
                    b,_=new.forward_test(x,targets=targets,with_mask=False,**args)
                self.assertEqual(a.keys(),b.keys())
                for key,value in a.items():
                    if value is not None:torch.testing.assert_close(value,b[key],rtol=0,atol=0)

    def test_reject_invalid_options(self):
        for options in ({'version':'v8'},{'num_groups':True},{'chunk_size':0},
                        {'binding_loss_weight':-1},{'binding_loss_weight':float('nan')},
                        {'bce_loss_weight':-1},{'bce_loss_weight':True},
                        {'bce_loss_weight':float('nan')},{'bce_loss_weight':float('inf')},
                        {'bce_loss_weight':'0.5'},
                        {'reference_confidence_threshold':1.1},{'calibrate_crs':1}):
            with self.subTest(options=options),self.assertRaises(ValueError):self.branch(**options)


class _DistributedV9Smoke(nn.Module):
    """Real DDP graph with uneven auxiliary supervision and checkpointed reads."""
    def __init__(self):
        super().__init__()
        args=test_birs.BIRSTests().inputs()
        self.queries=nn.Parameter(args[0].detach().clone())
        self.text=nn.Parameter(args[3].detach().clone())
        self.register_buffer('boxes',args[1].detach().clone())
        self.register_buffer('classes',args[2].detach().clone())
        self.register_buffer('mask',args[4].clone())
        self.birs=CounterfactualCRSScoring(hidden_channels=16,model_dim=16,num_heads=4,
                    num_groups=1,reference_topk=8,chunk_size=2,checkpoint_chunks=True)
        self.mrsm=CRS(16)

    def forward(self,rank,step):
        meta=dict(img_shape=(100,200),pad_shape=(256,256),refer_target_index=[0] if rank==0 else [])
        mask=torch.ones_like(self.mask) if rank==1 and step%2==0 else self.mask
        out=self.birs(self.queries,self.boxes,self.classes,self.text,mask,[meta],self.mrsm,
                      reference_queries=self.queries,reference_boxes=self.boxes,reference_classes=self.classes)
        targets,labels=test_birs.BIRSTests().supervision()
        losses,metrics=self.birs.loss(out,targets,[meta],labels)
        assert metrics['binding_samples']==1 and metrics['binding_pairs']>0
        return F.binary_cross_entropy(out['scores'].squeeze(-1),labels)+sum(losses.values())


def _distributed_v9_worker(rank,rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',rank=rank,world_size=2,
        init_method='file://'+rendezvous,timeout=timedelta(seconds=45))
    try:
        model=torch.nn.parallel.DistributedDataParallel(_DistributedV9Smoke(),find_unused_parameters=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        for step in range(3):
            optimizer.zero_grad();loss=model(rank,step)
            assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.module.birs.parameters())
            optimizer.step()
        weight=model.module.birs.support[-1].weight.detach().clone()
        copies=[torch.empty_like(weight),torch.empty_like(weight)]
        torch.distributed.all_gather(copies,weight)
        torch.testing.assert_close(copies[0],copies[1],rtol=0,atol=0)
    finally:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    if '--ddp-smoke' in sys.argv:
        with tempfile.TemporaryDirectory(prefix='propvg_v9_ddp_') as folder:
            torch.multiprocessing.spawn(_distributed_v9_worker,args=(str(Path(folder)/'rendezvous'),),nprocs=2,join=True)
        print('V9 CPU DDP: three optimizer steps, uneven binding supervision, synchronized parameters: OK')
    else:
        unittest.main()
