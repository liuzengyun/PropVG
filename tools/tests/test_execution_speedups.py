"""Equivalence and isolation for packed logging and batched BIRS/BCEM execution."""
import copy
import sys
import tempfile
import types
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from mmcv import Config
from torch import nn
from torch.utils.checkpoint import checkpoint

import test_bcem_ray
import test_birs
from propvg.apis.train import collect_training_metrics, train_model
from propvg.models.heads.REFHead import CRS
from propvg.models.heads.background_context import BackgroundContextEnhancement
from propvg.models.heads.binding_residual_v9 import CounterfactualCRSScoring
from propvg.models.heads.binding_residual_v10 import RelationalResidualCRSScoring


def serial_interventions(self, target, reference, geometry, text, padding,
                         sentence, legal, source, reader=None):
    """Pre-optimization oracle: encode and read each intervention separately."""
    reader = self._score_local if reader is None else reader
    scores, attentions, extras, changes = [], [], [], []
    for number in range(self.permutations+1):
        positions = geometry
        if number:
            perm = self.permutation_indices(legal, source, number-1)
            positions = geometry.gather(2, perm[..., None].expand_as(geometry))
            changes.append(self.changed_control(geometry, positions, legal))
        args = (target, reference, self.geometry_projection(positions), text, padding, sentence, legal)
        if self.training and self.checkpoint_chunks:
            score, attention, extra = checkpoint(reader, *args, use_reentrant=False)
        else:
            score, attention, extra = reader(*args)
        scores.append(score); attentions.append(attention); extras.append(extra)
    return (torch.stack(scores, 2), torch.stack(attentions, 2),
            torch.stack(extras, 2), torch.stack(changes, -1))


class ExecutionSpeedupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_log_scalars_one_collective_and_gradients_untouched(self):
        x = torch.tensor(3., requires_grad=True)
        metrics = dict(loss_det=x.square(), loss_refer=x/3,
                       birs_corrected_count=torch.tensor([4.]))
        with patch('propvg.apis.train.reduce_mean', side_effect=lambda v:v/2) as reduce:
            actual = collect_training_metrics(metrics, distributed=True)
        self.assertEqual(reduce.call_count, 1)
        self.assertEqual(reduce.call_args.args[0].shape, (3,))
        self.assertFalse(reduce.call_args.args[0].requires_grad)
        self.assertEqual(actual, dict(loss_det=4.5, loss_refer=.5, birs_corrected_count=2.))
        (metrics['loss_det']+metrics['loss_refer']).backward()
        torch.testing.assert_close(x.grad, torch.tensor(6+1/3))
        self.assertEqual(float(metrics['loss_det']),9.)

    def test_log_mixed_dtypes_keep_precision_and_original_key_order(self):
        values = dict(a=torch.tensor(1/3,dtype=torch.float64),
                      b=torch.tensor([2.],dtype=torch.float32),
                      c=torch.tensor(1e-12,dtype=torch.float64))
        with patch('propvg.apis.train.reduce_mean',side_effect=lambda v:v.clone()) as reduce:
            result = collect_training_metrics(values,distributed=True)
        self.assertEqual(reduce.call_count,2)
        self.assertEqual(list(result),list(values))
        self.assertEqual(result,{k:v.item() for k,v in values.items()})
        self.assertEqual(collect_training_metrics({}),{})
        with self.assertRaises(ValueError):collect_training_metrics(dict(invalid=torch.ones(2)))

    def test_train_logs_and_updates_match_scalar_reductions(self):
        class Model(nn.Module):
            def __init__(self):
                super().__init__();self.weight=nn.Parameter(torch.tensor(1.))
            def forward(self,**kwargs):
                x=self.weight.square()
                return dict(loss_det=x,loss_mask=x*.1,loss_label_nt=x*0,
                            loss_refer=x*.2,loss_filter=x*0),None
        class Loader(list):
            sampler=types.SimpleNamespace(set_epoch=Mock())
        cfg=Config(dict(distributed=True,use_fp16=False,grad_norm_clip=.15,log_interval=2,
                        world_size=2,data=dict(samples_per_gpu=4)))
        def scalar(metrics,distributed=False):
            return {key:(value.detach()/2).item() for key,value in metrics.items()}
        models=[Model(),Model()];histories=[]
        for model,collector in zip(models,(collect_training_metrics,scalar)):
            optimizer=torch.optim.Adam(model.parameters(),lr=.001)
            with patch('propvg.apis.train.collect_training_metrics',side_effect=collector), \
                 patch('propvg.apis.train.reduce_mean',side_effect=lambda v:v/2), \
                 patch('propvg.apis.train.is_main',return_value=True), \
                 patch('propvg.apis.train.get_root_logger'), \
                 patch('propvg.apis.train.set_tracking_context'), \
                 patch('propvg.apis.train.log_metrics') as tracking:
                train_model(0,cfg,model,optimizer,Loader([{}, {}, {}]))
            histories.append([{k:v for k,v in call.args[0].items()
                               if k.startswith(('train/','train_current/','train_window/'))}
                              for call in tracking.call_args_list])
        self.assertEqual(histories[0],histories[1])
        torch.testing.assert_close(models[0].weight,models[1].weight,rtol=0,atol=0)

    def test_bcem_forward_local_context_once_and_no_new_state(self):
        for mode in ('ray','sector'):
            m=BackgroundContextEnhancement(hidden_channels=16,context_dim=8,sampling_mode=mode,
                geometry_mode='direction_distance',chunk_size=1,checkpoint_chunks=True)
            keys=set(m.state_dict())
            args=test_bcem_ray.BCEMRayTests().inputs(count=3)
            with patch.object(m,'_sampling_context',wraps=m._sampling_context) as prepare:
                output,_=m(*args)
                output.square().mean().backward()
            self.assertEqual(prepare.call_count,1)
            self.assertEqual(keys,set(m.state_dict()))
            # Changing image dimensions in the next batch must not reuse stale geometry.
            with patch.object(m,'_sampling_context',wraps=m._sampling_context) as prepare:
                other=list(args);other[-1]=[dict(img_shape=(60,100),pad_shape=(100,100))]
                m(*other)
            self.assertEqual(prepare.call_count,1)

    def test_bcem_cached_vs_direct_sampling_exact(self):
        for mode in ('ray','sector'):
            m=BackgroundContextEnhancement(hidden_channels=16,context_dim=8,sampling_mode=mode,
                geometry_mode='direction_distance',checkpoint_chunks=False)
            visual=torch.randn(2,8,20,20,requires_grad=True)
            sizes=torch.tensor([[80.,100.],[100.,60.]])
            pads=torch.full_like(sizes,100.)
            boxes=torch.tensor([[[.5,.5,.1,.1],[.1,.2,.05,.1]]]*2)
            mask=m._feature_mask(visual,sizes,pads)
            expected=m._sample_sectors(visual,boxes,sizes,pads,mask)
            ctx=m._sampling_context(sizes,pads)
            ctx.update(visual_float=visual.float(),support_map=(~mask[:,None]).float())
            actual=m._sample_sectors(visual,boxes,sizes,pads,mask,sampling_context=ctx)
            for a,b in zip(actual,expected):torch.testing.assert_close(a,b,rtol=0,atol=0)
            first=torch.autograd.grad(actual[0].square().sum(),visual,retain_graph=True)[0]
            second=torch.autograd.grad(expected[0].square().sum(),visual)[0]
            torch.testing.assert_close(first,second,rtol=0,atol=0)

    def branch(self, version, checkpointed=False):
        cls=CounterfactualCRSScoring if version=='v9' else RelationalResidualCRSScoring
        m=cls(hidden_channels=16,model_dim=16,num_heads=4,num_groups=1,reference_topk=8,
              chunk_size=3,checkpoint_chunks=checkpointed)
        nn.init.normal_(m.support[-1].weight,std=.2)
        if version=='v10':nn.init.normal_(m.relation_projection.weight,std=.1)
        return m

    def compare(self,a,b):
        if a.dtype==torch.bool or not a.is_floating_point():
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        else:torch.testing.assert_close(a,b,rtol=3e-4,atol=3e-6)

    def _check_full_birs_serial_parity(self,device):
        for version in ('v9','v10'):
            for cp in (False,True):
                with self.subTest(version=version,checkpoint=cp):
                    batched=self.branch(version,cp).to(device);serial=copy.deepcopy(batched)
                    serial._score_interventions=types.MethodType(serial_interventions,serial)
                    c1=CRS(16).to(device).eval();c2=copy.deepcopy(c1)
                    args=list(test_birs.BIRSTests().inputs())
                    args=[v.detach().to(device).requires_grad_(v.requires_grad) if torch.is_tensor(v)
                          else v for v in args]
                    args2=[v.detach().clone().requires_grad_(v.requires_grad) if torch.is_tensor(v)
                           else copy.deepcopy(v) for v in args]
                    results=[]
                    for model,crs,inputs in ((batched,c1,args),(serial,c2,args2)):
                        q,boxes,classes,text,mask,_,_,metas=inputs
                        out=model(q,boxes,classes,text,mask,metas,crs,
                                  reference_queries=q,reference_boxes=boxes,reference_classes=classes)
                        targets,labels=test_birs.BIRSTests().supervision()
                        targets=[value.to(device) for value in targets];labels=labels.to(device)
                        losses,_=model.loss(out,targets,metas,labels)
                        objective=out['final_logits'].square().mean()+sum(losses.values())
                        objective.backward();results.append((out,losses))
                    for key in results[0][0]:
                        if torch.is_tensor(results[0][0][key]):
                            self.compare(results[0][0][key],results[1][0][key])
                    self.compare(results[0][1]['loss_birs_binding'],results[1][1]['loss_birs_binding'])
                    for (name,p),(_,q) in zip(batched.named_parameters(),serial.named_parameters()):
                        self.assertEqual(p.grad is None,q.grad is None,name)
                        if p.grad is not None:self.compare(p.grad,q.grad)
                    for p,q in zip(c1.parameters(),c2.parameters()):
                        if p.grad is not None:self.compare(p.grad,q.grad)
                    for index in (0,3):self.compare(args[index].grad,args2[index].grad)
                    serial.load_state_dict(batched.state_dict(),strict=True)

    def test_full_birs_serial_parity_outputs_losses_and_all_gradients(self):
        self._check_full_birs_serial_parity('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA not visible')
    def test_cuda_full_birs_serial_parity(self):
        self._check_full_birs_serial_parity('cuda:0')

    def test_scene_axes_masks_call_count_and_reference_permutation(self):
        for version in ('v9','v10'):
            m=self.branch(version)
            b,c,h,d=2,3,4,16
            target=torch.randn(b,c,d,requires_grad=True)
            ref=torch.randn(b,c,h,d,requires_grad=True)
            geo=torch.randn(b,c,h,3)
            text=torch.randn(b,7,d,requires_grad=True)
            padding=torch.tensor([[0,0,0,1,1,1,1],[0,0,0,0,0,1,1]],dtype=torch.bool)
            sentence=torch.randn(b,d)
            legal=torch.tensor([[[1,1,1,1],[1,0,0,0],[0,0,0,0]],
                                [[1,1,0,0],[1,1,1,0],[0,0,0,0]]],dtype=torch.bool)
            source=torch.tensor([[1,5,8],[2,7,9]])
            reader=m._score_local if version=='v9' else m._read_local
            with patch.object(m.geometry_projection,'forward',wraps=m.geometry_projection.forward) as proj, \
                 patch.object(m.text_attention,'forward',wraps=m.text_attention.forward) as attention:
                actual=m._score_interventions(target,ref,geo,text,padding,sentence,legal,source,reader)
            self.assertEqual(proj.call_count,1);self.assertEqual(attention.call_count,1)
            self.assertEqual(attention.call_args.args[0].shape,(b*c*3,h,d))
            expected=serial_interventions(m,target,ref,geo,text,padding,sentence,legal,source,reader)
            for x,y in zip(actual,expected):self.compare(x,y)
            # A changed sentence for image 1 cannot alter image 0's support.
            modified=text.detach().clone();modified[1]+=100
            other=m._score_interventions(target,ref,geo,modified,padding,sentence,legal,source,reader)
            self.compare(actual[0][0],other[0][0])


def _distributed_metrics_worker(rank,rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group('gloo',rank=rank,world_size=2,
        init_method='file://'+rendezvous,timeout=timedelta(seconds=45))
    try:
        value=torch.tensor(float(rank+1),requires_grad=True)
        for step in range(3):
            result=collect_training_metrics(dict(loss_det=value.square(),
                count=torch.tensor(float(rank+step)),precise=torch.tensor(rank+1/3,dtype=torch.float64)),True)
            assert result['loss_det']==2.5
            assert result['count']==step+.5
            assert abs(result['precise']-5/6)<1e-15
        value.square().backward()
        assert value.grad==2*(rank+1)
    finally:
        torch.distributed.destroy_process_group()


if __name__=='__main__':
    if '--ddp-smoke' in sys.argv:
        with tempfile.TemporaryDirectory(prefix='propvg_packed_metrics_ddp_') as folder:
            torch.multiprocessing.spawn(_distributed_metrics_worker,
                args=(str(Path(folder)/'rendezvous'),),nprocs=2,join=True)
        print('Packed metrics CPU DDP: mixed dtypes, three iterations, means and local gradients: OK')
    else:
        unittest.main()
