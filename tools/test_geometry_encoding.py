"""CPU checks for compact geometry, gradients and legacy checkpoint isolation."""
import copy
from types import SimpleNamespace
import unittest

import torch
from mmcv import Config

import test_bcem
import test_birs
from propvg.models.heads.geometry_encoding import direction_distance
from propvg.models.heads.background_context import BackgroundContextEnhancement
from propvg.models.heads.binding_residual import BindingInteractionResidualScoring
from propvg.models.heads.binding_residual_v3 import AdaptiveBindingResidualScoring
from propvg.models.heads.binding_residual_v4 import CompetitiveBindingResidualScoring
from propvg.models.heads.binding_residual_v5 import LocalBindingResidualScoring
from propvg.utils.checkpoint import _validate_bcem_geometry, _validate_birs_checkpoint


class GeometryEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def branch(self, cls=AdaptiveBindingResidualScoring, **kwargs):
        options = dict(hidden_channels=16, model_dim=16, num_heads=4,
                       reference_topk=8, chunk_size=2, geometry_mode="direction_distance")
        if cls is not BindingInteractionResidualScoring:
            options.update(seed_topk=2, min_targets=3, max_targets=7,
                           num_groups=2, checkpoint_chunks=False)
        options.update(kwargs)
        return cls(**options)

    def test_known_directions_distances_and_zero(self):
        offset = torch.tensor([[.3,.4],[-.3,-.4],[0.,0.],[.6,.8]])
        geo = direction_distance(offset)
        torch.testing.assert_close(geo[:2,:2], torch.tensor([[.6,.8],[-.6,-.8]]))
        torch.testing.assert_close(geo[0,2], torch.tensor(.5).log1p())
        torch.testing.assert_close(geo[0,:2], geo[3,:2])
        self.assertGreater(float(geo[3,2]), float(geo[0,2]))
        self.assertEqual(geo[2].count_nonzero(), 0)

    def test_birs_uses_isotropic_center_distance_not_size(self):
        m = self.branch()
        target = torch.tensor([[[.1,.2,.3,.4]]])
        reference = torch.tensor([[[.4,.6,.6,.8]]])
        aspect = torch.tensor([[2.,1.]])  # 200x100 valid image, not padded image.
        expected = direction_distance(torch.tensor([[[[.6,.4]]]]))
        torch.testing.assert_close(m.encode_geometry(target, reference, aspect), expected)
        expanded = torch.tensor([[[.35,.55,.65,.85]]])  # Same reference center.
        torch.testing.assert_close(m.encode_geometry(target, expanded, aspect), expected)
        torch.testing.assert_close(m.encode_geometry(target+.05, reference+.05, aspect), expected)

    def test_bcem_samples_and_validity_unchanged(self):
        args = test_bcem.BCEMTests().inputs()
        common = dict(hidden_channels=16, context_dim=8, sampling_mode="ray", num_rays=8,
                      checkpoint_chunks=False, chunk_size=2)
        torch.manual_seed(32)
        old = BackgroundContextEnhancement(**common)
        torch.manual_seed(32)
        new = BackgroundContextEnhancement(geometry_mode="direction_distance", **common)
        image, pad = old._image_sizes(args[-1], args[0])
        mask = old._feature_mask(args[0], image, pad)
        a = old._sample_sectors(old.visual_projection(args[0]), args[1], image, pad, mask)
        b = new._sample_sectors(new.visual_projection(args[0]), args[1], image, pad, mask)
        for idx in (0,2,3):
            torch.testing.assert_close(a[idx], b[idx], rtol=0, atol=0)
        expected = direction_distance(a[1][...,:2]).masked_fill(~b[2][...,None],0)
        torch.testing.assert_close(b[1], expected)
        self.assertEqual(b[1].shape[-1],3)
        self.assertEqual(new.position_mlp[0].in_features,3)
        self.assertEqual(new.pair_position[0].in_features,6)

    def test_bcem_forward_backward_and_empty_evidence(self):
        args = test_bcem.BCEMTests().inputs()
        m = BackgroundContextEnhancement(hidden_channels=16, context_dim=8, sampling_mode="ray",
                num_rays=8, geometry_mode="direction_distance", checkpoint_chunks=True, chunk_size=2)
        args[0].requires_grad_()
        args[2].requires_grad_()
        enhanced, _ = m(*args)
        enhanced.square().mean().backward()
        for gradient in (args[0].grad, args[2].grad, m.position_mlp[0].weight.grad,
                         m.pair_position[0].weight.grad):
            self.assertIsNotNone(gradient)
            self.assertTrue(torch.isfinite(gradient).all())
        empty = copy.deepcopy(args)
        empty[1] = torch.tensor([[[.5,.5,2.,2.]]*5]*2)
        output, info = m(*empty)
        torch.testing.assert_close(output,empty[2],rtol=0,atol=0)
        self.assertEqual(info['bcem_context'].count_nonzero(),0)

    def test_all_birs_versions_forward_loss_backward(self):
        cases = ((BindingInteractionResidualScoring, dict(version="v1")),
                 (BindingInteractionResidualScoring, dict(version="v2")),
                 (AdaptiveBindingResidualScoring, {}),
                 (CompetitiveBindingResidualScoring, {}), (LocalBindingResidualScoring, {}))
        for cls, options in cases:
            with self.subTest(version=cls.__name__, options=options):
                args = test_birs.BIRSTests().inputs()
                m = self.branch(cls, **options)
                out = m(*args, reference_queries=args[0], reference_boxes=args[1], reference_classes=args[2])
                targets, labels = test_birs.BIRSTests().supervision()
                losses, _ = m.loss(out, targets, args[-1], labels)
                sum(losses.values()).backward()
                self.assertEqual(m.geometry_projection[0].in_features,3)
                self.assertTrue(torch.isfinite(out['final_logits']).all())
                gradient = m.geometry_projection[0].weight.grad
                self.assertIsNotNone(gradient)
                self.assertTrue(torch.isfinite(gradient).all())

    def test_v4_control_moves_direction_distance_without_size_channels(self):
        m = self.branch(CompetitiveBindingResidualScoring)
        target = torch.tensor([[[.2,.2,.3,.3]]])
        reference = torch.tensor([[[.4,.4,.5,.5],[.6,.5,.8,.7]]])
        aspect = torch.tensor([[2.,1.]])
        geo = m.encode_geometry(target,reference,aspect)
        perm = torch.tensor([[[1,0]]])
        moved = m.control_positions(geo,perm,target,reference,aspect)
        torch.testing.assert_close(moved,geo.flip(-2))

    def test_legacy_default_strict_load_rng_and_checkpoint_mode_guard(self):
        for cls in (BackgroundContextEnhancement, BindingInteractionResidualScoring,
                    AdaptiveBindingResidualScoring, CompetitiveBindingResidualScoring,
                    LocalBindingResidualScoring):
            with self.subTest(cls=cls.__name__):
                kwargs = dict(hidden_channels=16)
                if cls is BackgroundContextEnhancement:
                    kwargs['context_dim']=8
                else:
                    kwargs['model_dim']=16
                torch.manual_seed(87)
                a=cls(**kwargs)
                rng=torch.get_rng_state()
                torch.manual_seed(87)
                b=cls(geometry_mode="legacy",**kwargs)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                b.load_state_dict(a.state_dict(),strict=True)
                for key,value in a.state_dict().items():
                    torch.testing.assert_close(value,b.state_dict()[key],rtol=0,atol=0)
        old=BackgroundContextEnhancement(hidden_channels=16,context_dim=8)
        new=BackgroundContextEnhancement(hidden_channels=16,context_dim=8,geometry_mode="direction_distance")
        state={'head.bcem.'+k:v for k,v in old.state_dict().items()}
        _validate_bcem_geometry(SimpleNamespace(head=SimpleNamespace(bcem=old)),state)
        with self.assertRaisesRegex(ValueError,'geometry_mode'):
            _validate_bcem_geometry(SimpleNamespace(head=SimpleNamespace(bcem=new)),state)
        old=self.branch(geometry_mode="legacy")
        new=self.branch()
        self.assertFalse(torch.equal(old.policy_signature,new.policy_signature))
        state={'head.birs.'+k:v for k,v in old.state_dict().items()}
        with self.assertRaises(ValueError):
            _validate_birs_checkpoint(SimpleNamespace(head=SimpleNamespace(birs=new)),state)

    def test_config_enables_both_and_invalid_mode_fails(self):
        cfg=Config.fromfile('configs/aerialvg/PropVG-aerialvg.py')
        self.assertEqual(cfg.model.head.bcem.geometry_mode,'direction_distance')
        self.assertEqual(cfg.model.head.birs.geometry_mode,'direction_distance')
        for cls in (BackgroundContextEnhancement,AdaptiveBindingResidualScoring):
            with self.assertRaisesRegex(ValueError,'geometry_mode'):
                cls(geometry_mode='wrong')


if __name__ == '__main__':
    unittest.main()
