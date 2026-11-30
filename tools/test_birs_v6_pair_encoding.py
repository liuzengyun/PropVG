"""Three-part v6 binding, unchanged sparse pooling and legacy compatibility."""
import unittest
from unittest.mock import patch
import torch
import test_birs
import test_birs_v6
import test_birs_v6_fusion


class PairEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(2)

    def branch(self,**kwargs):
        return test_birs_v6.BIRSV6Tests().branch(use_pair_product=False,scoring_objective='factual',
            supervision_mode='iou',enable_factual_fusion=True,fusion_gate_mode='candidate',ranking_mode='fusion',**kwargs)

    def test_three_parts_exact_input_and_shape(self):
        m=self.branch()
        self.assertEqual(int(m.schema_version),14)
        self.assertEqual(m.pair_encoder[0].in_features,48)
        self.assertEqual(m.support[0].in_features,48)
        target,reference,geometry=[torch.randn(1,2,4,16) for _ in range(3)]
        actual=m._encode_local_pair(target,reference,geometry)
        expected=m.pair_encoder(torch.cat((target,reference,geometry),-1))
        torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_sparse_weighted_pooling_formula_unchanged(self):
        m=self.branch()
        target=torch.randn(1,2,16);reference=torch.randn(1,2,4,16);geometry=torch.randn_like(reference)
        text=torch.randn(1,6,16);padding=torch.tensor([[False,False,False,False,True,True]])
        sentence=text[:,:4].mean(1);legal=torch.tensor([[[True,True,False,True],[True,False,True,False]]])
        capture={}
        def hook(module,args,output):capture['read']=output
        handle=m.read_norm.register_forward_hook(hook)
        score,attention,count=m._score_local(target,reference,geometry,text,padding,sentence,legal)
        handle.remove()
        read=capture['read'].reshape(1,2,4,16)
        pooled=(attention[...,:-1,None]*read).sum(-2)
        expected=m.support(torch.cat((target,sentence[:,None].expand(-1,2,-1),pooled),-1)).squeeze(-1)
        torch.testing.assert_close(score,expected,rtol=0,atol=0)
        torch.testing.assert_close(attention.sum(-1),torch.ones(1,2))
        self.assertTrue(bool((attention[...,:-1][~legal]==0).all()))
        self.assertTrue(bool((count<=legal.sum(-1)).all()))

    def test_full_forward_and_backward_checkpointed(self):
        m=self.branch(neighbour_topk=4,reference_confidence_threshold=.2,checkpoint_chunks=True)
        args=test_birs.BIRSTests().inputs()
        output=test_birs_v6.BIRSV6Tests().forward(m,args)
        targets,labels=test_birs.BIRSTests().supervision()
        losses,_=m.loss(output,targets,args[-1],labels)
        sum(losses.values()).backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()))
        for value in args[:7]:
            if torch.is_tensor(value) and value.is_leaf and value.requires_grad:
                self.assertTrue(value.grad is None or value.grad.count_nonzero()==0)

    def test_legacy_default_and_explicit_true_match(self):
        helper=test_birs_v6.BIRSV6Tests()
        old=helper.branch();explicit=helper.branch(use_pair_product=True)
        explicit.load_state_dict(old.state_dict(),strict=True)
        self.assertEqual(old.pair_encoder[0].in_features,64)
        a=helper.forward(old);b=helper.forward(explicit)
        for key in ('paired','raw_binding','scores','selected_attention'):
            torch.testing.assert_close(a[key],b[key],rtol=0,atol=0)
        with self.assertRaises(RuntimeError):self.branch().load_state_dict(old.state_dict(),strict=True)
        with self.assertRaises(ValueError):helper.branch(use_pair_product=0)

    def test_real_head_preserves_upstream_adam_update(self):
        original=test_birs_v6_fusion.build_head
        def build(options):
            if options.get('enable_birs'):
                options['birs'].update(use_pair_product=False,fusion_gate_mode='candidate',
                    neighbour_topk=4,reference_confidence_threshold=.2)
            return original(options)
        with patch('test_birs_v6_fusion.build_head',side_effect=build):
            test_birs_v6_fusion.BIRSV6FusionTests().test_real_head_fused_losses_leave_base_update_identical()


if __name__=='__main__':unittest.main()
