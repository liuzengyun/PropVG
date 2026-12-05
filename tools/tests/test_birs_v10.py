"""V10 relation content/gating, gradients, compatibility and CPU integration."""
import copy
import re
import subprocess
import sys
import tempfile
import types
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F

import test_birs
import test_birs_v9
from propvg.models import HEADS, build_head
from propvg.models.heads.REFHead import CRS
from propvg.models.heads.binding_residual_v9 import CounterfactualCRSScoring
from propvg.models.heads.binding_residual_v10 import RelationalResidualCRSScoring
from propvg.utils.checkpoint import _validate_birs_checkpoint, _validate_crs_checkpoint


class _SimpleCRS(nn.Module):
    """Only for proving a nonzero training signal through residual injection."""
    def __init__(self,dim):
        super().__init__()
        self.score=nn.Linear(dim,1)

    def forward(self,queries,text,mask,return_logits=False,binding_offset=None,binding_diagnostics=None):
        logits=self.score(queries)
        if binding_offset is not None:logits=logits+binding_offset
        return logits.sigmoid(),[queries.new_zeros(queries.shape[:2])],logits


class BIRSV10Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self,**kwargs):
        options=dict(hidden_channels=16,model_dim=16,num_heads=4,num_groups=2,
                     reference_topk=8,chunk_size=2,checkpoint_chunks=False)
        options.update(kwargs)
        return RelationalResidualCRSScoring(**options)

    forward=test_birs_v9.BIRSV9Tests.forward

    def learned(self,**kwargs):
        m=self.branch(**kwargs)
        nn.init.normal_(m.support[-1].weight,std=.2)
        nn.init.normal_(m.relation_projection.weight,std=.1)
        return m

    # These exact V9 contracts must remain valid for V10 as well.
    test_group_centering=test_birs_v9.BIRSV9Tests.test_center_only_eligible_group_no_std_and_singleton_zero
    test_binding_formula=test_birs_v9.BIRSV9Tests.test_binding_loss_formula_hard_negatives_and_no_duplicate_bce
    test_ddp_normalization=test_birs_v9.BIRSV9Tests.test_ddp_loss_global_valid_sample_normalization
    test_joint_gradients_and_detach_switch=test_birs_v9.BIRSV9Tests.test_joint_gradients_and_detach_switch
    test_reference_source_ids_and_padding=test_birs_v9.BIRSV9Tests.test_references_original_source_ids_and_padding_invariance
    test_all_candidate_batch_gt_free=test_birs_v9.BIRSV9Tests.test_all_128_and_256_candidates_batch_gt_free_forward

    def test_initial_identity_and_single_crs_no_query_scaling(self):
        args=test_birs.BIRSTests().inputs()
        for mask in (args[4],args[4].bool()):
            inputs=list(args);inputs[4]=mask
            m,crs=self.branch().eval(),CRS(16).eval()
            expected=crs(args[0],args[3],mask,return_logits=True)
            with m.diagnostics(),patch.object(crs,'forward',wraps=crs.forward) as call:
                out=self.forward(m,inputs,crs)
            self.assertEqual(call.call_count,1)
            self.assertEqual(m.version,'v10');self.assertEqual(int(m.schema_version),19)
            for key in ('relation_residual','raw_binding'):
                self.assertEqual(int(out[key].count_nonzero()),0)
            torch.testing.assert_close(out['scores'],expected[0],rtol=0,atol=0)
            torch.testing.assert_close(out['final_logits'],expected[2],rtol=0,atol=0)
            torch.testing.assert_close(out['diagnostics']['enhanced_queries'],args[0],rtol=0,atol=0)
            self.assertEqual(out['relation_features'].shape,(1,8,16))
            self.assertEqual(out['relation_residual'].shape,(1,8,16))
            self.assertNotIn('query_scale',out)
            self.assertNotIn('ranking_priority',out);self.assertNotIn('output_mask',out)
            self.assertTrue((out['relation_gate'][out['effective']]==.5).all())

    def test_nonnegative_gate_formula_and_noncollinear_residual(self):
        m=self.learned()
        q,pool=torch.randn(1,4,16),torch.randn(1,4,16)
        d=torch.tensor([[-2.,0.,2.,100.]],requires_grad=True)
        valid=torch.tensor([[1,1,1,0]],dtype=torch.bool)
        enhanced,residual,gate=m._inject_relations(q,pool,d,valid)
        torch.testing.assert_close(gate,torch.sigmoid(d).masked_fill(~valid,0))
        torch.testing.assert_close(enhanced,q+gate[...,None]*m.relation_projection(m.relation_norm(pool)))
        self.assertTrue(0<gate[0,0]<gate[0,1]<gate[0,2]<1)
        torch.testing.assert_close(enhanced[0,3],q[0,3],rtol=0,atol=0)
        # A genuine feature vector, not a scalar multiple of the old query.
        projection=(residual*q).sum(-1,keepdim=True)/q.square().sum(-1,keepdim=True)
        self.assertGreater(float((residual-projection*q).abs().sum()),0)
        m.use_cf_gate=False
        _,_,uniform=m._inject_relations(q,pool,d,valid)
        torch.testing.assert_close(uniform,torch.tensor([[.5,.5,.5,0.]]))

    def test_reader_matches_original_support_and_returns_actual_pool(self):
        m=self.learned()
        target,ref,geo=torch.randn(1,2,16),torch.randn(1,2,4,16),torch.randn(1,2,4,16)
        text,padding,sentence=torch.randn(1,6,16),torch.zeros(1,6,dtype=torch.bool),torch.randn(1,16)
        legal=torch.tensor([[[1,1,1,0],[0,0,0,0]]],dtype=torch.bool)
        score,attention,pool=m._read_local(target,ref,geo,text,padding,sentence,legal)
        old_score,old_attention,_=m._score_local(target,ref,geo,text,padding,sentence,legal)
        torch.testing.assert_close(score,old_score,rtol=0,atol=0)
        torch.testing.assert_close(attention,old_attention,rtol=0,atol=0)
        torch.testing.assert_close(pool[0,1],torch.zeros(16),rtol=0,atol=0)
        expected=m.support(torch.cat((target,sentence[:,None].expand(-1,2,-1),pool),-1)).squeeze(-1)
        torch.testing.assert_close(score,expected,rtol=0,atol=0)

    def test_only_factual_pool_is_injected_not_counterfactual_pool(self):
        m=self.learned(use_cf_gate=False,calibrate_crs=False,num_groups=1)
        real=m._read_local
        def alter_control(*args):
            score,attention,pool=real(*args)
            # Each candidate now batches [factual, control1, control2].
            # Perturb ONLY control pools, not the independent factual slice.
            changed=pool.reshape(pool.shape[0],-1,m.permutations+1,pool.shape[-1]).clone()
            changed[:,:,1:]+=1000
            return score,attention,changed.reshape_as(pool)
        crs=CRS(16).eval();args=test_birs.BIRSTests().inputs()
        expected=self.forward(m,args,crs)
        with patch.object(m,'_read_local',side_effect=alter_control):actual=self.forward(m,args,crs)
        for key in ('relation_features','relation_residual','scores'):
            torch.testing.assert_close(actual[key],expected[key],rtol=0,atol=0)

    def test_no_valid_reference_no_changed_control_or_singleton_no_injection(self):
        crs,args=CRS(16).eval(),list(test_birs.BIRSTests().inputs())
        for count in (0,1):
            m=self.learned()
            classes=torch.tensor([[[-20.,20.]]]).expand(1,8,2).clone()
            if count:classes[:,2]=torch.tensor([20.,-20.])
            out=self.forward(m,args,crs,reference_classes=classes)
            self.assertFalse(out['effective'].any())
            self.assertEqual(float(out['relation_gate'].sum()),0)
            self.assertEqual(float(out['relation_residual'].abs().sum()),0)
            torch.testing.assert_close(out['scores'],crs(args[0],args[3],args[4])[0],rtol=0,atol=0)
        m=self.learned()
        with patch.object(m,'changed_control',side_effect=lambda g,c,k:torch.zeros_like(k[...,0])):
            out=self.forward(m,args,crs)
        self.assertFalse(out['eligible'].any());self.assertEqual(float(out['relation_residual'].abs().sum()),0)
        with patch.object(m,'cluster',return_value=torch.arange(8)[None]):
            m.num_groups=8
            out=self.forward(m,args,crs)
        self.assertFalse(out['effective'].any());self.assertEqual(float(out['relation_residual'].abs().sum()),0)

    def test_padding_invalid_features_and_checkpoint_backward_are_finite(self):
        for cp in (False,True):
            m=self.learned(checkpoint_chunks=cp)
            args=list(test_birs.BIRSTests().inputs());args[4]=torch.ones_like(args[4])
            args[0]=args[0].detach().clone();args[0][0,6,0]=float('inf')
            out=self.forward(m,args)
            self.assertTrue(torch.isfinite(out['scores']).all())
            self.assertFalse(out['effective'].any())
            targets,labels=test_birs.BIRSTests().supervision()
            losses,metrics=m.loss(out,targets,args[-1],labels)
            self.assertEqual(float(losses['loss_birs_binding']),0)
            self.assertEqual(float(metrics['relation_residual_ratio']),0)
            self.assertNotIn('query_scale',metrics)
            sum(losses.values()).backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_bce_only_bootstraps_projection_then_support_without_deadlock(self):
        m=self.branch(num_groups=1,binding_loss_weight=0.,calibrate_crs=False)
        crs=_SimpleCRS(16)
        optimizer=torch.optim.SGD(m.parameters(),lr=.2)
        args=test_birs.BIRSTests().inputs();targets,labels=test_birs.BIRSTests().supervision()
        for step in range(3):
            optimizer.zero_grad()
            out=self.forward(m,args,crs)
            aux,_=m.loss(out,targets,args[-1],labels)
            loss=F.binary_cross_entropy(out['scores'].squeeze(-1),labels)+sum(aux.values())
            loss.backward()
            self.assertGreater(float(m.relation_projection.weight.grad.abs().sum()),0)
            if step>0:self.assertGreater(float(m.support[-1].weight.grad.abs().sum()),0)
            self.assertEqual(float(aux['loss_birs_binding']),0)
            optimizer.step()
        self.assertGreater(float(out['relation_residual'].abs().sum()),0)
        # Check the actual CRS too, not only the simple gradient witness.
        m=self.branch(num_groups=1,binding_loss_weight=0.,calibrate_crs=False)
        out=self.forward(m,args,CRS(16).eval())
        aux,_=m.loss(out,targets,args[-1],labels)
        (F.binary_cross_entropy(out['scores'].squeeze(-1),labels)+sum(aux.values())).backward()
        self.assertGreater(float(m.relation_projection.weight.grad.abs().sum()),0)

    def test_new_loss_metric_reports_vector_injection_not_query_multiplier(self):
        m,args=self.learned(num_groups=1),test_birs.BIRSTests().inputs()
        targets,labels=test_birs.BIRSTests().supervision()
        with m.diagnostics():
            out=self.forward(m,args)
            losses,metrics=m.loss(out,targets,args[-1],labels)
        self.assertEqual(set(losses),{'loss_birs_binding'})
        self.assertNotIn('query_scale',metrics)
        self.assertGreater(float(metrics['relation_residual_norm']),0)
        self.assertGreater(float(metrics['relation_residual_ratio']),0)
        self.assertTrue(0<float(metrics['relation_gate'])<1)
        for key in ('relation_features','relation_residual','enhanced_queries','binding_pairs','sentence_weight'):
            self.assertIn(key,out['diagnostics'])

    def test_checkpoint_and_training_only_weights(self):
        wrapper=nn.Module();wrapper.head=nn.Module();wrapper.head.birs=self.branch();wrapper.head.mrsm=CRS(16)
        state=copy.deepcopy(wrapper.state_dict())
        _validate_birs_checkpoint(wrapper,state);_validate_crs_checkpoint(wrapper,state)
        wrapper.head.birs=self.branch(binding_loss_weight=0,bce_loss_weight=2)
        _validate_birs_checkpoint(wrapper,state)
        for branch in (self.branch(use_cf_gate=False),CounterfactualCRSScoring(hidden_channels=16,model_dim=16,num_heads=4)):
            wrapper.head.birs=branch
            with self.assertRaises(ValueError):_validate_birs_checkpoint(wrapper,state)
        self.assertFalse(any('birs.mrsm' in key or 'birs.crs.' in key for key in state))

    def test_config_v10_preserves_current_selection_and_old_branches(self):
        root=Path(__file__).resolve().parents[2]
        for name in ('aerialvg','aerialsense'):
            path=root/'configs'/name/('PropVG-'+name+'.py');source=path.read_text()
            actual={};exec(compile(source,str(path),'exec'),actual)
            selected={};exec(compile(re.sub(r'(?m)^birs_version = "[^"]+"','birs_version = "v10"',source),str(path),'exec'),selected)
            config=selected['model']['head']['birs']
            m=RelationalResidualCRSScoring(**config)
            self.assertEqual(m.version,'v10');self.assertTrue(m.use_cf_gate)
            self.assertFalse(m.detach_inputs);self.assertNotIn('rescale_queries',config)
            self.assertEqual(config['bce_loss_weight'],1.)
            for key in ('enable_birs','enable_bcem','enable_grab','teacher','work_dir'):
                self.assertEqual(actual[key],selected[key])

    def test_real_head_combinations_train_eval_bce_weight_and_original_detection(self):
        for grab,topk,bcem in ((False,False,False),(False,True,True),(True,True,True)):
            with self.subTest(grab=grab,topk=topk,bcem=bcem):
                options=test_birs.BIRSTests().head_options()
                options.update(enable_birs=True,enable_grab=grab,enable_detector_topk=topk,detector_topk=3,
                    enable_bcem=bcem,bcem=dict(context_dim=16,num_heads=4,sampling_mode='ray',num_rays=8,
                        geometry_mode='direction_distance',avoid_foreground=True),
                    birs=dict(version='v10',model_dim=16,num_heads=4,reference_topk=8,num_groups=1,
                              bce_loss_weight=.5,checkpoint_chunks=True))
                torch.manual_seed(721);head=build_head(options)
                x=torch.randn(1,768,8,8)
                metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
                targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
                args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                    lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
                with patch.object(head.mrsm,'forward',wraps=head.mrsm.forward) as call, \
                     patch.object(head.detrloss,'forward',wraps=head.detrloss.forward) as det, \
                     patch.object(head.birs,'forward',wraps=head.birs.forward) as binding, \
                     patch.object(head,'prepare_referring_targets',wraps=head.prepare_referring_targets) as matched:
                    losses,pred,extra=head.forward_train(x,targets,**args)
                self.assertEqual(call.call_count,1)
                self.assertEqual(det.call_args.args[0].shape[2],8)
                self.assertEqual(binding.call_args.kwargs['reference_queries'].shape,(1,8,256))
                labels=head.prepare_referring_targets(*matched.call_args.args)
                if topk:labels=labels.gather(1,extra['grounding_source_indices'])
                expected=.5*head.loss_weight['refer']*F.binary_cross_entropy(pred['refer_label'].reshape(-1),labels.reshape(-1))
                torch.testing.assert_close(losses['loss_refer'],expected)
                self.assertNotIn('candidate_output_mask',pred)
                self.assertIn('refer_logits',pred)
                sum(v for k,v in losses.items() if k.startswith('loss_')).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
                head.eval()
                with torch.no_grad():pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
                self.assertTrue(torch.isfinite(pred['refer_label']).all())

    def test_v9_and_disabled_head_still_match_committed_pre_v10_code(self):
        root=Path(__file__).resolve().parents[2]
        source=subprocess.check_output(['git','show','HEAD:propvg/models/heads/REFHead.py'],cwd=str(root),text=True)
        if 'RelationalResidualCRSScoring' in source:self.skipTest('HEAD already contains v10; compare its pre-v10 parent')
        module=types.ModuleType('propvg.models.heads._pre_v10_regression');module.__package__='propvg.models.heads'
        with patch.object(HEADS,'register_module',return_value=lambda cls:cls):exec(compile(source,'git:HEAD/REFHead.py','exec'),module.__dict__)
        for version in (None,'v1','v2','v3','v4','v5','v6','v7','v8','v9'):
            with self.subTest(version=version):
                options=test_birs.BIRSTests().head_options();options['enable_birs']=version is not None
                if version is not None:
                    options['birs']=dict(version=version,model_dim=16,num_heads=4,num_groups=2,reference_topk=8)
                    if version not in ('v1','v2'):options['birs']['checkpoint_chunks']=False
                old_options=dict(options);old_options.pop('type')
                torch.manual_seed(431);old=module.REFHead(**old_options);rng=torch.get_rng_state()
                torch.manual_seed(431);new=build_head(options)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                self.assertEqual(old.state_dict().keys(),new.state_dict().keys())
                for key,value in old.state_dict().items():
                    torch.testing.assert_close(value,new.state_dict()[key],rtol=0,atol=0)
                new.load_state_dict(old.state_dict(),strict=True)
                x=torch.randn(1,768,8,8)
                targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],
                    img_metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])])
                args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                    lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
                torch.manual_seed(221);a,pa,_=old.forward_train(x,targets,**args)
                torch.manual_seed(221);b,pb,_=new.forward_train(x,targets,**args)
                self.assertEqual(a.keys(),b.keys())
                for key,value in a.items():torch.testing.assert_close(value,b[key],rtol=0,atol=0)
                self.assertEqual(pa.keys(),pb.keys())
                for key,value in pa.items():
                    if value is not None:torch.testing.assert_close(value,pb[key],rtol=0,atol=0)
                sum(v for k,v in a.items() if k.startswith('loss_')).backward()
                sum(v for k,v in b.items() if k.startswith('loss_')).backward()
                for (_,p),(_,q) in zip(old.named_parameters(),new.named_parameters()):
                    if p.grad is None:self.assertIsNone(q.grad)
                    else:torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)
                old.eval();new.eval()
                with torch.no_grad():
                    pa,_=old.forward_test(x,targets=targets,with_mask=False,**args)
                    pb,_=new.forward_test(x,targets=targets,with_mask=False,**args)
                self.assertEqual(pa.keys(),pb.keys())
                for key,value in pa.items():
                    if value is not None:torch.testing.assert_close(value,pb[key],rtol=0,atol=0)

    def test_invalid_config_rejected(self):
        for options in ({'version':'v9'},{'use_cf_gate':1},{'rescale_queries':True},{'rescale_queries':False},
                        {'binding_loss_weight':-1},{'bce_loss_weight':float('nan')}):
            with self.subTest(options=options),self.assertRaises(ValueError):self.branch(**options)


class _DistributedV10Smoke(test_birs_v9._DistributedV9Smoke):
    def __init__(self):
        super().__init__()
        self.birs=RelationalResidualCRSScoring(hidden_channels=16,model_dim=16,num_heads=4,
                     num_groups=1,reference_topk=8,chunk_size=2,checkpoint_chunks=True)


def _distributed_v10_worker(rank,rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',rank=rank,world_size=2,
        init_method='file://'+rendezvous,timeout=timedelta(seconds=45))
    try:
        model=torch.nn.parallel.DistributedDataParallel(_DistributedV10Smoke(),find_unused_parameters=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        for step in range(3):
            optimizer.zero_grad();loss=model(rank,step);assert torch.isfinite(loss)
            loss.backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.module.birs.parameters())
            optimizer.step()
        weight=model.module.birs.relation_projection.weight.detach().clone()
        copies=[torch.empty_like(weight),torch.empty_like(weight)]
        torch.distributed.all_gather(copies,weight)
        torch.testing.assert_close(copies[0],copies[1],rtol=0,atol=0)
        assert weight.abs().sum()>0
    finally:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    if '--ddp-smoke' in sys.argv:
        with tempfile.TemporaryDirectory(prefix='propvg_v10_ddp_') as folder:
            torch.multiprocessing.spawn(_distributed_v10_worker,args=(str(Path(folder)/'rendezvous'),),nprocs=2,join=True)
        print('V10 CPU DDP: three optimizer steps, uneven supervision, synchronized learned relation projection: OK')
    else:
        unittest.main()
