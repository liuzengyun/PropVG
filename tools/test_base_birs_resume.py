"""CPU checks for strict BASE -> BIRS training-state extension."""
import copy
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn

from propvg.utils.checkpoint import (
    _optimizer_parameter_names, _prepare_base_birs_resume, load_checkpoint,
)


class TinyBranch(nn.Linear):
    def __init__(self):
        super().__init__(2, 1)
        self.register_buffer('schema_version', torch.tensor(9))
        self.register_buffer('policy_signature', torch.tensor([1, 2], dtype=torch.uint8))
        self.register_buffer('training_epoch', torch.tensor(-1))
        self.register_buffer('trained_steps', torch.tensor(0))

    def set_training_epoch(self, epoch):
        self.training_epoch.fill_(epoch)


class TinyGrounding(nn.Module):
    def __init__(self, birs=False):
        super().__init__()
        self.head = nn.Module()
        self.head.mrsm = nn.Linear(2, 2)
        if birs:
            self.head.birs = TinyBranch()
        self.tail = nn.Linear(2, 1)  # IDs shift when BIRS is inserted before tail.

    def forward(self, x):
        return self.tail(self.head.mrsm(x))


class BaseBIRSResumeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(391)
        self.base = TinyGrounding()
        self.opt = torch.optim.Adam(self.base.parameters(), lr=.004, amsgrad=True)
        self.scheduler = torch.optim.lr_scheduler.StepLR(self.opt, step_size=3)
        self.x = torch.randn(4, 2)
        for _ in range(20):
            self.opt.zero_grad()
            self.base(self.x).square().mean().backward()
            self.opt.step()
            self.scheduler.step()
        self.checkpoint = copy.deepcopy(dict(
            state_dict=self.base.state_dict(), optimizer=self.opt.state_dict(),
            optimizer_param_names=_optimizer_parameter_names(self.base, self.opt),
            scheduler=self.scheduler.state_dict(), epoch=19, top1_acc=88.,
            best_top1_acc=90., scheduler_state_is_next_epoch=True,
        ))
        self.model = TinyGrounding(birs=True)
        self.new_opt = torch.optim.Adam(self.model.parameters(), lr=.9, amsgrad=True)
        self.new_scheduler = torch.optim.lr_scheduler.StepLR(self.new_opt, step_size=3)

    def test_full_restore_and_next_base_step_match(self):
        initial = copy.deepcopy(self.model.head.birs.state_dict())
        with tempfile.TemporaryDirectory(prefix='propvg_base_birs_') as root:
            path = Path(root) / 'epoch_20.pth'
            torch.save(self.checkpoint, path)
            epoch, best, miou, strict, meta = load_checkpoint(
                self.model, resume_from=str(path), optimizer=self.new_opt,
                scheduler=self.new_scheduler, dataset='AerialVG',
                return_metadata=True, base_to_birs=True,
            )
        self.assertEqual(epoch, 19)
        self.assertEqual((best, miou, strict), (0., 0., True))
        self.assertEqual(meta, dict(epoch=19, scheduler_state_is_next_epoch=True, base_to_birs=True))
        self.assertEqual(self.scheduler.state_dict(), self.new_scheduler.state_dict())
        self.assertEqual(self.opt.param_groups[0]['lr'], self.new_opt.param_groups[0]['lr'])
        torch.testing.assert_close(self.base(self.x), self.model(self.x), rtol=0, atol=0)
        for key, value in initial.items():
            if key != 'training_epoch':
                torch.testing.assert_close(self.model.head.birs.state_dict()[key], value, rtol=0, atol=0)
        self.assertEqual(int(self.model.head.birs.training_epoch), 19)
        for parameter in self.model.head.birs.parameters():
            self.assertNotIn(parameter, self.new_opt.state)
        old_named = dict(self.base.named_parameters())
        for name, parameter in self.model.named_parameters():
            if name.startswith('head.birs.'):
                continue
            for key, value in self.opt.state[old_named[name]].items():
                torch.testing.assert_close(self.new_opt.state[parameter][key], value, rtol=0, atol=0)
        for model, opt in ((self.base, self.opt), (self.model, self.new_opt)):
            opt.zero_grad(); model(self.x).square().mean().backward(); opt.step()
        for name, parameter in self.base.named_parameters():
            torch.testing.assert_close(parameter, dict(self.model.named_parameters())[name], rtol=0, atol=0)

    def test_parallel_source_names_are_normalized(self):
        cp = copy.deepcopy(self.checkpoint)
        cp['state_dict'] = {'module.' + key: value for key, value in cp['state_dict'].items()}
        cp['optimizer_param_names'] = [['module.' + key for key in group]
                                       for group in cp['optimizer_param_names']]
        result = _prepare_base_birs_resume(self.model, self.new_opt, cp)
        self.model.load_state_dict(result['state_dict'], strict=True)
        self.assertEqual(int(self.model.head.birs.training_epoch), 19)

    def test_three_optimizer_groups_including_empty_group(self):
        def grouped(model):
            return torch.optim.Adam([
                dict(params=list(model.tail.parameters()), lr=.001),
                dict(params=[], lr=.002),
                dict(params=list(model.head.parameters()), lr=.003),
            ], amsgrad=True)
        old = grouped(self.base)
        self.base(self.x).sum().backward(); old.step()
        new = grouped(self.model)
        cp = dict(self.checkpoint, optimizer=old.state_dict(),
                  optimizer_param_names=_optimizer_parameter_names(self.base, old))
        converted = _prepare_base_birs_resume(self.model, new, cp)
        new.load_state_dict(converted['optimizer'])
        for before, after in zip(old.param_groups, new.param_groups):
            self.assertEqual(before['lr'], after['lr'])
        old_parameters = dict(self.base.named_parameters())
        for name, parameter in self.model.named_parameters():
            if name.startswith('head.birs.'):
                self.assertNotIn(parameter, new.state)
            else:
                for key, value in old.state[old_parameters[name]].items():
                    torch.testing.assert_close(new.state[parameter][key], value, rtol=0, atol=0)

    def test_conversion_does_not_mutate_source_checkpoint(self):
        old_names = copy.deepcopy(self.checkpoint['optimizer_param_names'])
        old_keys = list(self.checkpoint['state_dict'])
        _prepare_base_birs_resume(self.model, self.new_opt, self.checkpoint)
        self.assertEqual(self.checkpoint['optimizer_param_names'], old_names)
        self.assertEqual(list(self.checkpoint['state_dict']), old_keys)

    def test_reject_missing_training_state(self):
        for key in ('epoch', 'optimizer', 'optimizer_param_names', 'scheduler'):
            cp = copy.deepcopy(self.checkpoint); cp.pop(key)
            with self.subTest(key=key), self.assertRaises(ValueError):
                _prepare_base_birs_resume(self.model, self.new_opt, cp)

    def test_reject_nonbase_and_changed_architecture(self):
        for mutation in ('already_birs', 'missing', 'extra', 'shape'):
            cp = copy.deepcopy(self.checkpoint)
            if mutation == 'already_birs': cp['state_dict']['head.birs.weight'] = torch.zeros(1, 2)
            elif mutation == 'missing': cp['state_dict'].pop('tail.bias')
            elif mutation == 'extra': cp['state_dict']['head.bcem.weight'] = torch.zeros(2)
            else: cp['state_dict']['tail.bias'] = torch.zeros(2)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _prepare_base_birs_resume(self.model, self.new_opt, cp)
        with self.assertRaises(ValueError):
            _prepare_base_birs_resume(self.base, self.opt, self.checkpoint)

    def test_reject_optimizer_name_or_group_mismatch(self):
        for mutation in ('order', 'missing_name', 'groups'):
            cp = copy.deepcopy(self.checkpoint)
            if mutation == 'order': cp['optimizer_param_names'][0].reverse()
            elif mutation == 'missing_name': cp['optimizer_param_names'][0].pop()
            else: cp['optimizer']['param_groups'].append(copy.deepcopy(cp['optimizer']['param_groups'][0]))
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                _prepare_base_birs_resume(self.model, self.new_opt, cp)

    def test_reject_unsafe_amp_or_missing_resume(self):
        with self.assertRaisesRegex(ValueError, 'use_fp16=False'):
            load_checkpoint(self.model, resume_from='not_read.pth', optimizer=self.new_opt,
                            scheduler=self.new_scheduler, base_to_birs=True, amp=True)
        with self.assertRaises(ValueError):
            load_checkpoint(self.model, load_from='not_read.pth', optimizer=self.new_opt,
                            scheduler=self.new_scheduler, base_to_birs=True)


if __name__ == '__main__':
    unittest.main()
