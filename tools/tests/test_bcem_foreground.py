"""CPU checks for detector Top-64 exclusion and same-stage local relocation."""
import unittest

import torch

import test_bcem_ray
import test_birs
from propvg.models import build_head
from propvg.models.heads.background_context import BackgroundContextEnhancement


class BCEMForegroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def module(self, **kwargs):
        options = dict(hidden_channels=16, context_dim=8, num_heads=4, sampling_mode='ray',
                       num_rays=4, avoid_foreground=True, geometry_mode='direction_distance',
                       checkpoint_chunks=False, chunk_size=2)
        options.update(kwargs)
        return BackgroundContextEnhancement(**options)

    def geometry(self, m):
        image = torch.tensor([[100.,100.]])
        box = torch.tensor([[[.5,.5,.2,.2]]])
        points, _, centers, sizes, bounds, _ = m._sampling_geometry(box,image,image,(100,100))
        return box, image, points, centers, sizes

    def test_disabled_has_exact_same_parameters_rng_and_forward(self):
        torch.manual_seed(37); default = BackgroundContextEnhancement(hidden_channels=16,context_dim=8,sampling_mode='ray')
        rng = torch.get_rng_state()
        torch.manual_seed(37); explicit = BackgroundContextEnhancement(hidden_channels=16,context_dim=8,sampling_mode='ray',avoid_foreground=False)
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        self.assertEqual(set(default.state_dict()),set(explicit.state_dict()))
        for key,value in default.state_dict().items():
            torch.testing.assert_close(value,explicit.state_dict()[key],rtol=0,atol=0)
        args = test_bcem_ray.BCEMRayTests().inputs()
        a, ad = default(*args)
        b, bd = explicit(*args,foreground_boxes=torch.zeros(1),foreground_classes=torch.zeros(1))
        torch.testing.assert_close(a,b,rtol=0,atol=0)
        for key in ad:
            torch.testing.assert_close(ad[key],bd[key],rtol=0,atol=0)

    def test_top64_is_detector_ranked_without_nms(self):
        boxes = torch.tensor([[[.5,.5,.1,.1]]*70],requires_grad=True)
        logits = torch.stack((torch.arange(70.),torch.zeros(70)),-1)[None].requires_grad_()
        # Avoid saturation of confidence ranks in float32.
        logits = logits/10
        bounds, valid, ids = self.module()._foreground_bank(boxes,logits,torch.tensor([[100.,200.]]))
        self.assertEqual(ids.tolist(),[list(range(69,5,-1))])
        self.assertEqual(int(valid.sum()),64)  # Identical rectangles are not NMS-pruned.
        torch.testing.assert_close(bounds[0,0],torch.tensor([90.,45.,110.,55.]))
        self.assertFalse(bounds.requires_grad)

    def test_nearest_outside_position_preserves_direction_and_stage(self):
        m = self.module()
        _, image, points, centers, sizes = self.geometry(m)
        foreground = torch.tensor([[[62.,49.,63.,51.]]])
        moved, keep, blocked = m._relocate_foreground_points(
            points,centers,sizes,image,image,(100,100),foreground,torch.ones(1,1,dtype=torch.bool))
        self.assertEqual(int(blocked.sum()),1)
        self.assertTrue(keep.all())
        torch.testing.assert_close(moved[~blocked],points[~blocked],rtol=0,atol=0)
        torch.testing.assert_close(moved[0,0,1,0,2],torch.tensor([61.5,50.]))
        old = points-centers[:,:,None,None,None]
        new = moved-centers[:,:,None,None,None]
        cross = old[...,0]*new[...,1]-old[...,1]*new[...,0]
        torch.testing.assert_close(cross,torch.zeros_like(cross),atol=1e-4,rtol=0)
        self.assertTrue((moved[0,0,1,0,:,0]>=60).all())
        self.assertTrue((moved[0,0,1,0,:,0]<64).all())

    def test_union_of_overlapping_boxes_and_no_space_fallback(self):
        m = self.module(); _,image,points,centers,sizes = self.geometry(m)
        fg = torch.tensor([[[61.,49.,63.,51.],[62.,49.,64.,51.]]])
        moved,keep,blocked = m._relocate_foreground_points(
            points,centers,sizes,image,image,(100,100),fg,torch.ones(1,2,dtype=torch.bool))
        inside = ((moved[...,None,:]>=fg[:,None,None,None,None,:,:2])
                  & (moved[...,None,:]<=fg[:,None,None,None,None,:,2:])).all(-1).any(-1)
        self.assertFalse((inside & keep).any())
        all_blocked = torch.tensor([[[60.,48.,65.,52.]]])
        _,keep,blocked = m._relocate_foreground_points(
            points,centers,sizes,image,image,(100,100),all_blocked,torch.ones(1,1,dtype=torch.bool))
        self.assertTrue(blocked[0,0,1,0].all())
        self.assertFalse(keep[0,0,1,0].any())

    def test_duplicate_replacements_are_not_counted_as_distinct_anchors(self):
        m = self.module(); box,image,_,_,_ = self.geometry(m)
        visual = torch.randn(1,8,100,100)
        fg = torch.tensor([[[62.,49.,63.,51.]]])
        _,_,valid,coverage = m._sample_sectors(visual,box,image,image,
            torch.zeros(1,100,100,dtype=torch.bool),fg,torch.ones(1,1,dtype=torch.bool))
        self.assertTrue(valid[0,0,1,0])
        self.assertEqual(float(coverage[0,0,1,0]),.75)

    def test_padding_and_canvas_resolution_invariance(self):
        m = self.module(); _,image,points,centers,sizes = self.geometry(m)
        fg = torch.tensor([[[62.,49.,63.,51.]]]); valid = torch.ones(1,1,dtype=torch.bool)
        first = m._relocate_foreground_points(points,centers,sizes,image,image,(100,100),fg,valid)
        second = m._relocate_foreground_points(points,centers,sizes,image,image*2,(200,200),fg,valid)
        for a,b in zip(first,second):
            torch.testing.assert_close(a,b,rtol=0,atol=0)

    def test_random_union_exclusion_on_non_square_mixed_image_batch(self):
        torch.manual_seed(63)
        image = torch.tensor([[100.,200.],[80.,100.]])
        pad = torch.tensor([[200.,200.],[128.,128.]])
        boxes = torch.cat((torch.rand(2,5,2)*.7+.15, torch.rand(2,5,2)*.1+.05),-1)
        foreground = torch.cat((torch.rand(2,70,2),torch.rand(2,70,2)*.2+.01),-1)
        classes = torch.randn(2,70,2)
        for mode in ('ray','sector'):
            with self.subTest(mode=mode):
                m = self.module(sampling_mode=mode)
                points,_,centers,sizes,_,_ = m._sampling_geometry(boxes,image,pad,(40,40))
                fg,fg_valid,_ = m._foreground_bank(foreground,classes,image)
                moved,keep,blocked = m._relocate_foreground_points(points,centers,sizes,image,pad,(40,40),fg,fg_valid)
                self.assertTrue(blocked.any())
                inside = ((moved[...,None,:]>=fg[:,None,None,None,None,:,:2])
                          & (moved[...,None,:]<=fg[:,None,None,None,None,:,2:])).all(-1)
                inside = (inside & fg_valid[:,None,None,None,None]).any(-1)
                self.assertFalse((inside & keep).any())
                torch.testing.assert_close(moved[~blocked],points[~blocked],rtol=0,atol=0)
                original = points-centers[:,:,None,None,None]
                actual = moved-centers[:,:,None,None,None]
                cross = original[...,0]*actual[...,1]-original[...,1]*actual[...,0]
                torch.testing.assert_close(cross,torch.zeros_like(cross),atol=2e-3,rtol=0)

    def test_all_image_occluded_is_exact_identity(self):
        m = self.module()
        args = test_bcem_ray.BCEMRayTests().inputs()
        foreground = torch.tensor([[[.5,.5,2.,2.]]])
        result,info = m(*args,foreground_boxes=foreground,foreground_classes=torch.tensor([[[2.,0.]]]))
        torch.testing.assert_close(result,args[2],rtol=0,atol=0)
        self.assertEqual(info['bcem_context'].count_nonzero(),0)
        self.assertFalse(info['bcem_valid_regions'].any())

    def test_empty_invalid_bank_matches_no_foreground(self):
        enabled = self.module(); disabled = self.module(avoid_foreground=False)
        disabled.load_state_dict(enabled.state_dict(),strict=True)
        args = test_bcem_ray.BCEMRayTests().inputs()
        expected,_ = disabled(*args)
        for boxes,classes in ((torch.empty(1,0,4),torch.empty(1,0,2)),
                              (torch.full((1,2,4),float('nan')),torch.zeros(1,2,2))):
            result,info = enabled(*args,foreground_boxes=boxes,foreground_classes=classes)
            torch.testing.assert_close(result,expected,rtol=0,atol=0)
            self.assertFalse(info['bcem_foreground_valid'].any())

    def test_sampling_gradients_do_not_enter_detector_coordinates_or_confidence(self):
        m = self.module(checkpoint_chunks=True)
        args = test_bcem_ray.BCEMRayTests().inputs()
        for idx in (0,1,2,3): args[idx].requires_grad_()
        foreground = torch.tensor([[[.6,.25,.05,.05]]],requires_grad=True)
        classes = torch.tensor([[[2.,0.]]],requires_grad=True)
        result,_ = m(*args,foreground_boxes=foreground,foreground_classes=classes)
        result.square().mean().backward()
        for idx in (0,2,3):
            self.assertIsNotNone(args[idx].grad)
            self.assertTrue(torch.isfinite(args[idx].grad).all())
        self.assertIsNone(args[1].grad)
        self.assertIsNone(foreground.grad)
        self.assertIsNone(classes.grad)
        self.assertGreater(float(m.visual_projection.weight.grad.abs().sum()),0)

    def test_same_feature_bank_for_chunked_and_unchunked_runs(self):
        m = self.module(checkpoint_chunks=True)
        args = test_bcem_ray.BCEMRayTests().inputs(count=5)
        fg = torch.tensor([[[.6,.25,.05,.05]]]); classes = torch.tensor([[[2.,0.]]])
        a,ad = m(*args,foreground_boxes=fg,foreground_classes=classes)
        m.chunk_size=99; m.checkpoint_chunks=False
        b,bd = m(*args,foreground_boxes=fg,foreground_classes=classes)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(ad['bcem_valid_regions'],bd['bcem_valid_regions'])

    def test_sector_mode_and_geometry_modes_are_supported(self):
        args = test_bcem_ray.BCEMRayTests().inputs()
        for sampling_mode,geometry in (('ray','legacy'),('ray','direction_distance'),('sector','legacy'),('sector','direction_distance')):
            with self.subTest(sampling=sampling_mode,geometry=geometry):
                m = self.module(sampling_mode=sampling_mode,geometry_mode=geometry)
                result,_ = m(*args,foreground_boxes=torch.tensor([[[.6,.25,.05,.05]]]),foreground_classes=torch.tensor([[[2.,0.]]]))
                self.assertTrue(torch.isfinite(result).all())

    def test_missing_detector_bank_and_invalid_options_fail_explicitly(self):
        with self.assertRaises(ValueError): self.module(avoid_foreground='yes')
        with self.assertRaises(ValueError): self.module()(*test_bcem_ray.BCEMRayTests().inputs())

    def test_head_train_test_uses_original_decoder_bank_before_grounding_topk(self):
        options = test_birs.BIRSTests().head_options()
        options.update(enable_birs=False,enable_bcem=True,enable_detector_topk=True,detector_topk=3)
        options['bcem'].update(avoid_foreground=True,checkpoint_chunks=True)
        head = build_head(options)
        x = torch.randn(1,768,8,8)
        metas = [dict(img_shape=(96,128),pad_shape=(128,128),refer_target_index=[0])]
        targets = dict(mask=None,bbox=[torch.tensor([[40.,30.,64.,50.]])],img_metas=metas)
        args = dict(cls_feat=torch.zeros(1,768),lan_feat=torch.randn(1,8,768),
                    lan_mask=torch.tensor([[0,0,0,0,1,1,1,1]]),img=torch.zeros(1,3,128,128))
        loss,pred,extra = head.forward_train(x,targets,**args)
        self.assertEqual(pred['pred_bbox_allobj'].shape[1],3)
        self.assertEqual(extra['bcem_foreground_indices'].shape[1],8)
        sum(v for k,v in loss.items() if k.startswith('loss_')).backward()
        head.eval()
        with torch.no_grad(): pred,extra = head.forward_test(x,targets=targets,with_mask=False,**args)
        self.assertEqual(extra['bcem_foreground_indices'].shape[1],8)
        self.assertEqual(pred['pred_bbox_allobj'].shape[1],3)


if __name__ == '__main__':
    unittest.main()
