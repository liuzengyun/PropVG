"""All post-CRS losses must leave BASE gradients and optimizer updates intact."""
import unittest

import torch

import test_birs
import test_birs_v6
from propvg.models import build_head
from propvg.apis.train import clip_training_gradients


class BIRSV6IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        return test_birs_v6.BIRSV6Tests().branch(isolate_upstream=True, **kwargs)

    def test_policy_forces_detach_and_separate_clipping(self):
        m = self.branch(detach_inputs=False, separate_gradient_clip=False)
        self.assertTrue(m.detach_inputs)
        self.assertTrue(m.separate_gradient_clip)
        self.assertEqual(int(m.schema_version), 10)
        with self.assertRaises(ValueError):
            test_birs_v6.BIRSV6Tests().branch(isolate_upstream='yes')

    def test_each_added_loss_and_their_sum_have_no_upstream_gradient(self):
        for key in ('loss_birs_final', 'loss_birs_independent', 'loss_birs_rank', 'all'):
            with self.subTest(loss=key):
                m = self.branch(supervision_mode='iou_balanced', detach_inputs=False)
                args = test_birs.BIRSTests().inputs()
                reference = args[0].detach().clone().requires_grad_(True)
                out = m(*args, reference_queries=reference,
                        reference_boxes=args[1], reference_classes=args[2])
                targets, labels = test_birs.BIRSTests().supervision()
                losses, _ = m.loss(out, targets, args[-1], labels)
                loss = (sum(losses[name] for name in ('loss_birs_final','loss_birs_independent','loss_birs_rank'))
                        if key == 'all' else losses[key])
                self.assertGreater(float(loss), 0)
                loss.backward()
                for tensor in (*args[:7], reference):
                    if torch.is_tensor(tensor) and tensor.is_leaf and tensor.requires_grad:
                        self.assertTrue(tensor.grad is None or tensor.grad.count_nonzero() == 0)
                self.assertGreater(sum(float(p.grad.abs().sum()) for p in m.parameters()
                                       if p.grad is not None), 0)

    def test_original_crs_objective_keeps_its_gradient(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        out = test_birs_v6.BIRSV6Tests().forward(m, args)
        targets, labels = test_birs.BIRSTests().supervision()
        losses, _ = m.loss(out, targets, args[-1], labels)
        losses['loss_birs_crs'].backward()
        self.assertGreater(float(args[6].grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None or p.grad.count_nonzero() == 0 for p in m.parameters()))

    def test_real_head_base_gradients_and_one_adam_update_are_exact(self):
        options = test_birs.BIRSTests().head_options()
        options.update(enable_birs=False, enable_detector_topk=False)
        torch.manual_seed(100); base = build_head(options)
        options.update(enable_birs=True, birs=dict(version='v6', model_dim=16, num_heads=4,
                       reference_topk=8, max_targets=6, checkpoint_chunks=True,
                       geometry_mode='direction_distance', supervision_mode='iou_balanced',
                       isolate_upstream=True, detach_inputs=False, separate_gradient_clip=False))
        torch.manual_seed(100); added = build_head(options)
        x = torch.randn(1,768,8,8)
        targets = dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],
                       img_metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])])
        args = dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                    lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        base_opt = torch.optim.Adam(base.parameters(), lr=.001, amsgrad=True)
        added_opt = torch.optim.Adam(added.parameters(), lr=.001, amsgrad=True)
        torch.manual_seed(71); old,_,_ = base.forward_train(x,targets,**args)
        old_rng = torch.get_rng_state()
        torch.manual_seed(71); new,_,_ = added.forward_train(x,targets,**args)
        torch.testing.assert_close(old_rng,torch.get_rng_state(),rtol=0,atol=0)
        for key in old:
            torch.testing.assert_close(old[key],new[key],rtol=0,atol=0)
        sum(old.values()).backward()
        sum(value for key,value in new.items() if key.startswith('loss_')).backward()
        def compare_gradients():
            for name,p in base.named_parameters():
                q = dict(added.named_parameters())[name]
                self.assertEqual(p.grad is None, q.grad is None, name)
                if p.grad is not None:
                    torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0,msg=name)
        compare_gradients()
        clip_training_gradients(base,.15); clip_training_gradients(added,.15)
        compare_gradients()
        base_opt.step();added_opt.step()
        for name,p in base.named_parameters():
            torch.testing.assert_close(p,dict(added.named_parameters())[name],rtol=0,atol=0,msg=name)
        self.assertTrue(any(p.grad is not None and bool(p.grad.count_nonzero()) for p in added.birs.parameters()))


if __name__ == '__main__':
    unittest.main()
