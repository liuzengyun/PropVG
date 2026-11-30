"""V5 latest-batch integer counts follow original log_interval and evaluation."""
import unittest
from unittest.mock import patch
import torch
from mmcv import Config
import test_birs
import test_birs_v5
from propvg.models.heads.binding_residual import pairwise_iou
from propvg.apis.train import train_model


class V5IterationLoggingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def test_counts_are_global_sums_and_loss_values_unchanged(self):
        m=test_birs_v5.BIRSV5Tests().branch()
        args=test_birs.BIRSTests().inputs()
        out=test_birs_v5.BIRSV5Tests().forward(m,args)
        targets,labels=test_birs.BIRSTests().supervision()
        h,w=args[-1][0]['img_shape'][:2]
        gt=targets[0][0]/torch.tensor([w,h,w,h])
        iou=pairwise_iou(out['boxes'][0],gt[None]).squeeze(-1)
        p=int((iou>=.5).nonzero()[0]);n=int((iou==0).nonzero()[0])
        for corrected in (True,False):
            out['before_orders']=[torch.tensor([n if corrected else p])]
            out['after_orders']=[torch.tensor([p if corrected else n])]
            from propvg.models.heads.binding_residual_v3 import AdaptiveBindingResidualScoring
            expected_losses,_=AdaptiveBindingResidualScoring.loss(m,out,targets,args[-1],labels)
            losses,local=m.loss(out,targets,args[-1],labels)
            for key in losses:torch.testing.assert_close(losses[key],expected_losses[key],rtol=0,atol=0)
            self.assertEqual(float(local['corrected_count']),int(corrected))
            self.assertEqual(float(local['harmed_count']),int(not corrected))
            self.assertEqual(float(local['batch_samples']),1)
            with patch('torch.distributed.is_initialized',return_value=True), \
                 patch('torch.distributed.get_world_size',return_value=3), \
                 patch('torch.distributed.all_reduce',side_effect=lambda value:value.mul_(3)):
                _,global_metrics=m.loss(out,targets,args[-1],labels)
            self.assertEqual(float(global_metrics['corrected_count']),3*int(corrected))
            self.assertEqual(float(global_metrics['harmed_count']),3*int(not corrected))
            self.assertEqual(float(global_metrics['batch_samples']),3)

    def test_original_log_interval_reports_latest_counts_not_epoch_averages(self):
        class Branch(torch.nn.Module):
            def __init__(self):
                super().__init__();self.weight=torch.nn.Parameter(torch.tensor(.2));self.version='v5';self.detach_inputs=False
            def mark_optimizer_step(self):pass
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__();self.base=torch.nn.Parameter(torch.tensor(1.));self.head=torch.nn.Module()
                self.head.birs=Branch();self.iteration=0
            def forward(self,**kwargs):
                i=self.iteration;self.iteration+=1
                return dict(loss_det=self.base.square(),loss_birs_final=self.head.birs.weight.square(),
                            metric_birs_supervised_samples=torch.tensor(1.),
                            metric_birs_corrected_count=torch.tensor(float(i)),
                            metric_birs_harmed_count=torch.tensor(float(2-i)),
                            metric_birs_batch_samples=torch.tensor(4.)),None
        model=Model();optimizer=torch.optim.Adam(model.parameters(),lr=.001)
        cfg=Config(dict(distributed=False,use_fp16=False,grad_norm_clip=.15,log_interval=2,
                        world_size=1,data=dict(samples_per_gpu=4)))
        with patch('propvg.apis.train.extract_data',side_effect=lambda value:value), \
             patch('propvg.apis.train.is_main',return_value=True), \
             patch('propvg.apis.train.get_root_logger') as logger, \
             patch('propvg.apis.train.log_metrics'),patch('propvg.apis.train.set_tracking_context'):
            train_model(20,cfg,model,optimizer,[{},{},{}])
        all_messages=[call.args[0] for call in logger.return_value.info.call_args_list]
        self.assertFalse(any(message.startswith('BIRS v5 train') for message in all_messages))
        messages=[message for message in all_messages if message.startswith('train - epoch')]
        self.assertEqual(len(messages),2)
        for i,message in zip((1,2),messages):
            self.assertIn(f'epoch [21]-[{i+1}/3]',message)
            self.assertIn(f'birs_corrected_count: {i},',message)
            self.assertIn(f'birs_harmed_count: {2-i},',message)
            self.assertIn('birs_batch_samples: 4,',message)


if __name__=='__main__':unittest.main()
