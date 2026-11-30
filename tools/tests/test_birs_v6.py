"""CPU checks for v6 probabilities, losses, gradient boundaries and old models."""
from pathlib import Path
import re
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import test_birs as legacy
from propvg.models import build_head
from propvg.models.heads.binding_residual_v5 import LocalBindingResidualScoring
from propvg.models.heads.binding_residual_v6 import ProbabilityBindingResidualScoring
from propvg.utils.checkpoint import _validate_birs_checkpoint
from propvg.apis.train import format_birs_log_fields


class BIRSV6Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, **kwargs):
        torch.manual_seed(122)
        options = dict(hidden_channels=16, model_dim=16, num_heads=4, reference_topk=8,
                       seed_topk=2, min_targets=3, max_targets=7, num_groups=2,
                       chunk_size=2, checkpoint_chunks=False, geometry_mode="direction_distance")
        options.update(kwargs)
        return ProbabilityBindingResidualScoring(**options)

    def forward(self, m, args=None, **refs):
        args = legacy.BIRSTests().inputs() if args is None else args
        values = dict(reference_queries=args[0], reference_boxes=args[1], reference_classes=args[2])
        values.update(refs)
        return m(*args, **values)

    def test_no_beta_or_new_fusion_parameter(self):
        m = self.branch()
        self.assertNotIn('strength_logit', m.state_dict())
        old = LocalBindingResidualScoring(hidden_channels=16, model_dim=16, geometry_mode='direction_distance')
        self.assertEqual(set(m.state_dict()), set(old.state_dict())-{'strength_logit'})
        self.assertEqual(int(m.schema_version), 8)
        for kwargs in ({'initial_strength': .1}, {'max_strength': 2.},
                       {'independent_loss_weight': -1}, {'ranking_negative_topk': 0}):
            with self.assertRaises(ValueError):
                self.branch(**kwargs)

    def test_fusion_exact_probability_mean_and_fallback(self):
        m = self.branch()
        z = torch.tensor([[[2.], [-3.], [1.], [0.]]], requires_grad=True)
        d = torch.tensor([[1., -2., 0.]], requires_grad=True)
        ids = torch.tensor([[0, 1, 2]])
        valid = torch.tensor([[True, True, False]])
        _, delta, final, p = m._fuse_binding(z, z.sigmoid(), d, valid, ids)
        expected = z.sigmoid().squeeze(-1).clone()
        expected[:, :2] = (expected[:, :2]+d[:, :2].sigmoid())/2
        torch.testing.assert_close(p, expected)
        torch.testing.assert_close(final.sigmoid(), expected)
        torch.testing.assert_close(delta[:, 2:], torch.zeros(1, 2), rtol=0, atol=0)
        final.sum().backward()
        self.assertGreater(float(z.grad.abs().sum()), 0)
        self.assertGreater(float(d.grad.abs().sum()), 0)

    def test_extreme_logits_are_finite_and_differentiable(self):
        m = self.branch()
        z = torch.tensor([[[1000.], [-1000.], [1000.]]], requires_grad=True)
        d = torch.tensor([[1000., -1000., -1000.]], requires_grad=True)
        _, _, final, p = m._fuse_binding(z, z.sigmoid(), d, torch.ones(1,3,dtype=torch.bool), torch.arange(3)[None])
        self.assertTrue(torch.isfinite(final).all())
        torch.testing.assert_close(p, torch.tensor([[1.,0.,.5]]))
        F.binary_cross_entropy_with_logits(final, torch.tensor([[0.,1.,0.]])).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertTrue(torch.isfinite(d.grad).all())

    def test_same_retrieval_controls_and_gt_free_forward(self):
        m = self.branch()
        args = list(legacy.BIRSTests().inputs())
        out = self.forward(m, args)
        torch.testing.assert_close(out['raw_binding'], out['auxiliary_birs_logits'], rtol=0, atol=0)
        torch.testing.assert_close(out['final_logits'].squeeze(-1), out['auxiliary_final_logits'], rtol=0, atol=0)
        args[-1][0]['refer_target_index'] = []
        other = self.forward(m, args)
        for key in ('scores', 'raw_binding', 'target_indices', 'local_reference_indices'):
            torch.testing.assert_close(out[key], other[key], rtol=0, atol=0)

    def test_full_candidate_original_bce_weights_preserved(self):
        m = self.branch(min_targets=3, max_targets=3)
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        out = self.forward(m, args)
        losses, metrics = m.loss(out, targets, args[-1], labels)
        valid = out['valid']
        torch.testing.assert_close(losses['loss_birs_crs'], F.binary_cross_entropy_with_logits(args[6].squeeze(-1)[valid], labels[valid]))
        torch.testing.assert_close(losses['loss_birs_final'], .5*F.binary_cross_entropy_with_logits(out['final_logits'].squeeze(-1)[valid], labels[valid]))
        self.assertEqual(set(losses), {'loss_birs_crs', 'loss_birs_final', 'loss_birs_independent', 'loss_birs_rank'})
        self.assertNotIn('strength', metrics)
        losses['loss_birs_final'].backward()
        self.assertGreater(float(args[6].grad.abs().sum()), 0)
        self.assertGreater(float(args[0].grad.abs().sum()), 0)
        self.assertGreater(float(args[3].grad.abs().sum()), 0)

    def test_auxiliary_losses_only_train_shared_birs(self):
        for key in ('loss_birs_independent', 'loss_birs_rank'):
            with self.subTest(loss=key):
                m = self.branch()
                args = legacy.BIRSTests().inputs()
                targets, labels = legacy.BIRSTests().supervision()
                out = self.forward(m, args)
                losses, metrics = m.loss(out, targets, args[-1], labels)
                self.assertGreater(float(losses[key]), 0)
                losses[key].backward()
                for index in (0,1,2,3,6):
                    self.assertTrue(args[index].grad is None or args[index].grad.count_nonzero()==0, index)
                self.assertGreater(float(m.geometry_projection[0].weight.grad.abs().sum()), 0)
                self.assertGreater(float(m.support[0].weight.grad.abs().sum()), 0)

    def test_auxiliary_bce_exact_labels_and_eligible_mask(self):
        m = self.branch()
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        out = self.forward(m, args)
        losses, _ = m.loss(out, targets, args[-1], labels)
        mask = out['birs_probability_mask']
        expected = .1*F.binary_cross_entropy_with_logits(out['auxiliary_birs_logits'][mask], labels[mask])
        torch.testing.assert_close(losses['loss_birs_independent'], expected)

    def test_ranking_formula_and_only_refer_gt_is_read(self):
        from propvg.models.heads.binding_residual import pairwise_iou
        m = self.branch()
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        out = self.forward(m, args)
        losses, metrics = m.loss(out, targets, args[-1], labels)
        gt = targets[0][0]/torch.tensor([200.,100.,200.,100.])
        iou = pairwise_iou(out['boxes'][0], gt[None]).squeeze(-1)
        mask = out['birs_probability_mask'][0]
        positive = (mask & (iou>.5)).nonzero(as_tuple=True)[0]
        negative = (mask & (iou==0)).nonzero(as_tuple=True)[0]
        negative = negative[args[6][0,negative,0].detach().argsort(descending=True,stable=True)[:8]]
        z = out['auxiliary_final_logits'][0]
        expected = .1*F.softplus(z[negative][None]-z[positive][:,None]).mean()
        torch.testing.assert_close(losses['loss_birs_rank'], expected)
        # Change/remove other annotated boxes, keeping the only refer GT fixed.
        other, _ = m.loss(out, [targets[0][:1]], args[-1], labels)
        for key in losses:
            torch.testing.assert_close(losses[key], other[key], rtol=0, atol=0)

    def test_iteration_counts_and_global_sum(self):
        m = self.branch()
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        out = self.forward(m, args)
        _, local = m.loss(out, targets, args[-1], labels)
        self.assertEqual(float(local['batch_samples']), 1)
        self.assertEqual(float(local['corrected_count']), round(float(local['corrected'])))
        self.assertEqual(float(local['harmed_count']), round(float(local['harmed'])))
        # Simulate an additional rank with 2 corrected, 3 harmed, batch size 8.
        def reduce_counts(value):
            if value.numel() == 6:
                value[3:] += value.new_tensor([2, 3, 8])
        with patch('torch.distributed.is_initialized',return_value=True), \
             patch('torch.distributed.get_world_size',return_value=2), \
             patch('torch.distributed.all_reduce',side_effect=reduce_counts):
            _, global_metrics = m.loss(out, targets, args[-1], labels)
        self.assertEqual(float(global_metrics['corrected_count']), float(local['corrected_count'])+2)
        self.assertEqual(float(global_metrics['harmed_count']), float(local['harmed_count'])+3)
        self.assertEqual(float(global_metrics['batch_samples']), 9)

    def test_text_log_reports_latest_integer_counts_and_final_loss(self):
        text = format_birs_log_fields(dict(
            loss_birs_final=[.2,.4], loss_birs_independent=[.1,.3],
            birs_corrected_count=[9,2], birs_harmed_count=[7,1], birs_batch_samples=[32,16]))
        self.assertIn('loss_birs_final: 0.3000', text)
        self.assertIn('birs_corrected_count: 2,', text)
        self.assertIn('birs_harmed_count: 1,', text)
        self.assertIn('birs_batch_samples: 16,', text)
        self.assertNotIn('birs_corrected_count: 5.5', text)
        # Legacy versions retain their existing quiet log behavior.
        self.assertEqual(format_birs_log_fields({'loss_birs_final':[.2], 'birs_corrected':[.1]}), '')

    def test_zero_auxiliary_weights_avoid_second_pass(self):
        m = self.branch(independent_loss_weight=0, ranking_loss_weight=0)
        out = self.forward(m)
        self.assertNotIn('auxiliary_birs_logits', out)
        targets, labels = legacy.BIRSTests().supervision()
        losses, _ = m.loss(out, targets, legacy.BIRSTests().inputs()[-1], labels)
        self.assertEqual(float(losses['loss_birs_independent']), 0)
        self.assertEqual(float(losses['loss_birs_rank']), 0)

    def test_missing_gt_and_empty_reference_are_safe(self):
        for kind in ('missing', 'references', 'invalid', 'one_reference', 'padding'):
            with self.subTest(kind=kind):
                m = self.branch(neighbour_topk=1 if kind=='one_reference' else 8)
                args = list(legacy.BIRSTests().inputs())
                targets, labels = legacy.BIRSTests().supervision()
                refs = {}
                if kind == 'missing':
                    args[-1][0]['refer_target_index'] = []; labels.zero_(); targets = [torch.empty(0,4)]
                if kind == 'references': refs['reference_queries'] = torch.full_like(args[0], float('nan'))
                if kind == 'invalid': args[1] = torch.zeros_like(args[1])
                if kind == 'padding': args[4] = torch.ones_like(args[4])
                out = self.forward(m, args, **refs)
                losses, _ = m.loss(out, targets, args[-1], labels)
                self.assertEqual(float(losses['loss_birs_independent']), 0)
                self.assertEqual(float(losses['loss_birs_rank']), 0)
                self.assertTrue(torch.isfinite(out['final_logits']).all())
                sum(losses.values()).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))

    def test_independent_positive_outside_prefix_is_skipped(self):
        m = self.branch(min_targets=3, max_targets=3)
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        labels.zero_(); labels[0,6] = 1
        out = self.forward(m, args)
        losses, _ = m.loss(out, targets, args[-1], labels)
        self.assertFalse(out['candidate_mask'][0,6])
        self.assertEqual(float(losses['loss_birs_independent']), 0)
        self.assertGreater(float(losses['loss_birs_crs']), 0)

    def test_ddp_global_normalization_and_empty_rank(self):
        m = self.branch()
        args = legacy.BIRSTests().inputs()
        targets, labels = legacy.BIRSTests().supervision()
        out = self.forward(m, args)
        single, _ = m.loss(out, targets, args[-1], labels)
        with patch('torch.distributed.is_initialized', return_value=True), \
             patch('torch.distributed.get_world_size', return_value=2), \
             patch('torch.distributed.all_reduce', side_effect=lambda x:x.mul_(2)):
            double, _ = m.loss(out, targets, args[-1], labels)
        for key in single:
            torch.testing.assert_close(single[key], double[key])
        args[-1][0]['refer_target_index']=[]; labels.zero_()
        with patch('torch.distributed.is_initialized', return_value=True), \
             patch('torch.distributed.get_world_size', return_value=2), \
             patch('torch.distributed.all_reduce', side_effect=lambda x:x.add_(1)):
            losses, _ = m.loss(out, [torch.empty(0,4)], args[-1], labels)
        self.assertTrue(all(float(v)==0 for v in losses.values()))

    def test_untrained_eval_fallback_and_one_pass(self):
        m = self.branch().eval(); args = legacy.BIRSTests().inputs()
        with torch.no_grad():
            before = self.forward(m, args)
            torch.testing.assert_close(before['scores'], args[5], rtol=0, atol=0)
            m.mark_optimizer_step()
            out = self.forward(m, args)
        self.assertNotIn('auxiliary_birs_logits', out)
        mask = out['birs_probability_mask']
        torch.testing.assert_close(out['scores'][...,0][mask],
            (args[5][...,0][mask]+out['raw_binding'][mask].sigmoid())/2)

    def test_checkpoint_version_guard_and_round_trip(self):
        m = self.branch()
        wrapper = SimpleNamespace(head=SimpleNamespace(birs=m))
        state = {'head.birs.'+k:v for k,v in m.state_dict().items()}
        _validate_birs_checkpoint(wrapper, state)
        other = self.branch(); other.load_state_dict(m.state_dict(), strict=True)
        incompatible = dict(state); incompatible['head.birs.schema_version'] = torch.tensor(7)
        with self.assertRaises(ValueError): _validate_birs_checkpoint(wrapper, incompatible)

    def test_v6_config_preserves_other_user_settings(self):
        path = Path(__file__).resolve().parents[2]/'configs/aerialvg/PropVG-aerialvg.py'
        source = path.read_text(); old = {}; new = {}
        select=lambda version: re.sub(r'(?m)^birs_version = "[^"]+"', 'birs_version = "'+version+'"', source)
        exec(compile(select('v5'),str(path),'exec'),old)
        exec(compile(select('v6'),str(path),'exec'),new)
        self.assertEqual(old['birs_version'], 'v5')
        self.assertEqual(old['enable_birs'],new['enable_birs'])
        self.assertEqual(new['model']['head']['birs']['version'], 'v6')
        self.assertNotIn('initial_strength',new['birs'])
        for key in ('teacher','enable_bcem','enable_grab','work_dir'):
            self.assertEqual(old[key],new[key])

    def test_real_head_baseline_rng_and_train_test(self):
        options = legacy.BIRSTests().head_options(); options.pop('birs',None); options['enable_birs']=False
        torch.manual_seed(100); baseline=build_head(options); rng=torch.get_rng_state()
        options.update(enable_birs=True,birs=dict(version='v6',model_dim=16,num_heads=4,
                       reference_topk=8,max_targets=6,checkpoint_chunks=True,geometry_mode='direction_distance'))
        torch.manual_seed(100); head=build_head(options)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        for key,value in baseline.state_dict().items():
            self.assertTrue(torch.equal(value,head.state_dict()[key]),key)
        x=torch.randn(1,768,8,8)
        metas=[dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets=dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args=dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                  lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        losses,pred,_=head.forward_train(x,targets,**args)
        self.assertIn('candidate_output_mask',pred)
        self.assertIn('loss_birs_independent',losses)
        self.assertIn('loss_birs_rank',losses)
        self.assertNotIn('loss_birs_crs',losses)
        sum(value for key,value in losses.items() if key.startswith('loss_')).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
        head.birs.mark_optimizer_step(); head.eval()
        with torch.no_grad(): pred,_=head.forward_test(x,targets=targets,with_mask=False,**args)
        self.assertLessEqual(int(pred['candidate_output_mask'].sum()),6)


if __name__ == '__main__':
    unittest.main()
