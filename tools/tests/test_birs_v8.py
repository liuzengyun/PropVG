"""V8 input-only change; reuse v7 objective/edge-case regression checks."""
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

import test_birs
import test_birs_v5
import test_birs_v7
from propvg.models import build_head
from propvg.models.heads.binding_residual_v5 import LocalBindingResidualScoring
from propvg.models.heads.binding_residual_v7 import ReferenceOnlyBindingResidualScoring
from propvg.models.heads.binding_residual_v8 import CandidateBindingResidualScoring
from propvg.utils.checkpoint import _validate_birs_checkpoint


class BIRSV8Tests(test_birs_v7.BIRSV7Tests):
    def branch(self, **kwargs):
        torch.manual_seed(122)
        options = dict(hidden_channels=16, model_dim=16, num_heads=4,
                       reference_topk=8, seed_topk=2, min_targets=3, max_targets=7,
                       num_groups=2, chunk_size=2, checkpoint_chunks=False,
                       geometry_mode='direction_distance')
        options.update(kwargs)
        return CandidateBindingResidualScoring(**options)

    # Override only the v7 assertions that explicitly require no target input.
    def test_shapes_and_no_target_projection_or_null_parameters(self):
        m = self.branch()
        self.assertEqual(m.version, 'v8')
        self.assertEqual(int(m.schema_version), 17)
        self.assertEqual(m.target_projection.in_features, 16)
        self.assertEqual(m.pair_encoder[0].in_features, 48)
        self.assertEqual(m.support[0].in_features, 48)
        self.assertEqual(list(m.null_logit.parameters()), [])
        self.assertFalse(m.detach_inputs)
        self.assertFalse(m.use_pair_product)
        self.assertIs(CandidateBindingResidualScoring.loss, ReferenceOnlyBindingResidualScoring.loss)
        out = self.forward(m)
        self.assertEqual(out['scores'].shape, (1, 8, 1))

    def test_scorer_is_exactly_invariant_to_target_appearance(self):
        # v8 must now respond to the target; v7 remains invariant separately.
        m = self.branch()
        reference, geometry = torch.randn(1, 2, 4, 16), torch.randn(1, 2, 4, 16)
        target = torch.randn(1, 2, 16, requires_grad=True)
        text, padding = torch.randn(1, 6, 16), torch.zeros(1, 6, dtype=torch.bool)
        sentence = torch.randn(1, 16)
        legal = torch.ones(1, 2, 4, dtype=torch.bool)
        a = m._score_local(target, reference, geometry, text, padding, sentence, legal)[0]
        b = m._score_local(target + 3, reference, geometry, text, padding, sentence, legal)[0]
        self.assertGreater(float((a-b).abs().sum()), 0)
        self.assertGreater(float(torch.autograd.grad(a.sum(), target)[0].abs().sum()), 0)

    def test_forward_support_uses_references_and_text_not_target_appearance(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        refs = torch.randn_like(args[0], requires_grad=True)
        out = self.forward(m, args, reference_queries=refs)
        out['selected_support'].sum().backward()
        for tensor in (args[0], refs, args[3]):
            self.assertGreater(float(tensor.grad.abs().sum()), 0)
        self.assertIsNone(args[1].grad)  # Existing box geometry detach preserved.

    def test_binding_loss_alone_trains_scorer_and_shared_inputs(self):
        m = self.branch()
        args = test_birs.BIRSTests().inputs()
        refs = torch.randn_like(args[0], requires_grad=True)
        out = self.forward(m, args, reference_queries=refs)
        out['groups'] = torch.zeros_like(out['groups'])
        targets, labels = test_birs.BIRSTests().supervision()
        losses, metrics = m.loss(out, targets, args[-1], labels)
        self.assertGreater(float(metrics['binding_pairs']), 0)
        losses['loss_birs_binding'].backward()
        for module in (m.target_projection, m.reference_projection, m.geometry_projection,
                       m.pair_encoder, m.text_attention, m.support):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()), 0)
        for tensor in (args[0], refs, args[3]):
            self.assertGreater(float(tensor.grad.abs().sum()), 0)
        self.assertEqual(float(m.strength_logit.grad.abs().sum()), 0)

    def test_config_selection_and_legacy_default_preserved(self):
        path = Path(__file__).resolve().parents[2]/'configs/aerialvg/PropVG-aerialvg.py'
        source = path.read_text()
        configs = {}
        for version in ('v7', 'v8'):
            ns = {}
            code = re.sub(r'(?m)^birs_version = "[^"]+"', 'birs_version = "'+version+'"', source)
            exec(compile(code, str(path), 'exec'), ns)
            configs[version] = ns
        a, b = (dict(configs[v]['model']['head']['birs']) for v in ('v7', 'v8'))
        self.assertEqual(a.pop('version'), 'v7')
        self.assertEqual(b.pop('version'), 'v8')
        self.assertEqual(a, b)  # All user-set numerical options retained.
        self.assertFalse(b['detach_inputs'])
        for key in ('enable_birs', 'enable_bcem', 'enable_grab', 'teacher', 'work_dir'):
            self.assertEqual(configs['v7'][key], configs['v8'][key])
        CandidateBindingResidualScoring(hidden_channels=256, version='v8', **b)

    def test_real_head_train_eval_and_baseline_initialization_unchanged(self):
        options = test_birs.BIRSTests().head_options()
        options.pop('birs', None)
        options['enable_birs'] = False
        torch.manual_seed(100)
        baseline = build_head(options)
        rng = torch.get_rng_state()
        options.update(enable_birs=True, birs=dict(version='v8', model_dim=16, num_heads=4,
                       reference_topk=8, max_targets=6, checkpoint_chunks=True))
        torch.manual_seed(100)
        head = build_head(options)
        self.assertIsInstance(head.birs, CandidateBindingResidualScoring)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for key, value in baseline.state_dict().items():
            torch.testing.assert_close(value, head.state_dict()[key], rtol=0, atol=0)
        x = torch.randn(1, 768, 8, 8)
        metas = [dict(img_shape=(96, 128), pad_shape=(128, 128), refer_target_index=[0])]
        targets = dict(mask=None, bbox=[torch.tensor([[40., 30., 64., 50.]])], img_metas=metas)
        args = dict(cls_feat=torch.zeros(1, 768), lan_feat=torch.randn(1, 8, 768),
                    lan_mask=torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]), img=torch.zeros(1, 3, 128, 128))
        losses, pred, _ = head.forward_train(x, targets, **args)
        self.assertIn('candidate_output_mask', pred)
        self.assertIn('loss_birs_binding', losses)
        self.assertIn('loss_refer', losses)
        self.assertNotIn('loss_birs_crs', losses)
        sum(v for key, v in losses.items() if key.startswith('loss_')).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.birs.parameters()))
        head.birs.mark_optimizer_step()
        head.eval()
        with torch.no_grad():
            pred, _ = head.forward_test(x, targets=targets, with_mask=False, **args)
        self.assertLessEqual(int(pred['candidate_output_mask'].sum()), 6)
        q, raw = torch.randn(1, 8, 256), torch.randn(1, 8, 256)
        boxes, classes = torch.rand(1, 8, 4), torch.randn(1, 8, 2)
        with patch.object(head.birs, 'forward', return_value={}) as call:
            head._binding_residual(q, boxes, classes, torch.randn(1, 8, 256), args['lan_mask'],
                torch.rand(1, 8, 1), torch.rand(1, 8, 1), metas, raw, boxes, classes, None)
        torch.testing.assert_close(call.call_args.kwargs['reference_queries'], head.refer_adapter(raw))

    def test_compact_v5_scoring_exactly_restored(self):
        a = self.branch()
        b = test_birs_v5.BIRSV5Tests().branch(geometry_mode='direction_distance', neighbour_topk=4,
                reference_confidence_threshold=.2, use_pair_product=False, allow_null=False)
        with torch.no_grad():
            for name, parameter in a.named_parameters():
                dict(b.named_parameters())[name].copy_(parameter)
        args = test_birs.BIRSTests().inputs()
        out_a, out_b = self.forward(a, args), self.forward(b, args)
        for key in ('selected_support', 'selected_controls', 'raw_binding', 'scores',
                    'selected_attention', 'output_mask', 'local_reference_indices'):
            torch.testing.assert_close(out_a[key], out_b[key], rtol=0, atol=0)
        self.assertIs(CandidateBindingResidualScoring._score_local, LocalBindingResidualScoring._score_local)

    def test_v7_v8_checkpoint_signatures_differ(self):
        a, b = self.branch(), test_birs_v7.BIRSV7Tests().branch()
        for source, target in ((a, b), (b, a)):
            state = {'head.birs.'+k: v for k, v in source.state_dict().items()}
            with self.assertRaises(ValueError):
                _validate_birs_checkpoint(SimpleNamespace(head=SimpleNamespace(birs=target)), state)

    def test_v8_with_bcem_and_optional_detector_topk(self):
        for shortlist in (False, True):
            with self.subTest(detector_topk=shortlist):
                options = test_birs.BIRSTests().head_options()
                options.update(enable_birs=True, enable_bcem=True,
                    enable_detector_topk=shortlist, detector_topk=3,
                    bcem=dict(context_dim=16, num_heads=4, sampling_mode='ray', num_rays=8,
                              geometry_mode='direction_distance', avoid_foreground=True,
                              checkpoint_chunks=True, chunk_size=4),
                    birs=dict(version='v8', model_dim=16, num_heads=4, reference_topk=8,
                              max_targets=6, checkpoint_chunks=True, detach_inputs=False))
                head = build_head(options)
                x = torch.randn(1, 768, 8, 8)
                targets = dict(mask=None, bbox=[torch.tensor([[40., 30., 64., 50.]])],
                    img_metas=[dict(img_shape=(96, 128), pad_shape=(128, 128), refer_target_index=[0])])
                args = dict(cls_feat=torch.zeros(1, 768), lan_feat=torch.randn(1, 8, 768),
                    lan_mask=torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1]]), img=torch.zeros(1, 3, 128, 128))
                losses, pred, _ = head.forward_train(x, targets, **args)
                self.assertEqual(pred['refer_label'].shape[1], 3 if shortlist else 8)
                self.assertIn('candidate_output_mask', pred)
                sum(v for key, v in losses.items() if key.startswith('loss_')).backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in head.birs.parameters()))
                head.birs.mark_optimizer_step()
                head.eval()
                with torch.no_grad():
                    pred, _ = head.forward_test(x, targets=targets, with_mask=False, **args)
                self.assertIn('candidate_output_mask', pred)


if __name__ == '__main__':
    unittest.main()
