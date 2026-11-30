"""Unused archived BIRS -> current BIRS: strict upstream continuation on CPU."""
import copy
from pathlib import Path
import tempfile
import unittest

import torch
from torch import nn
import test_base_birs_resume as base_tests
from test_base_birs_resume import TinyBranch
from propvg.utils.checkpoint import _optimizer_parameter_names, _prepare_birs_restart_resume, load_checkpoint


class BIRSRestartTests(unittest.TestCase):
    def setUp(self):
        fixture=base_tests.BaseBIRSResumeTests();fixture.setUp()
        self.old=fixture.base
        self.old.head.birs=TinyBranch()
        self.old.head.birs.training_epoch.fill_(19)
        old_opt=torch.optim.Adam(self.old.parameters(),lr=.004,amsgrad=True)
        for p,state in fixture.opt.state.items():old_opt.state[p]=copy.deepcopy(state)
        for group,original in zip(old_opt.param_groups,fixture.opt.param_groups):group['lr']=original['lr']
        self.source=copy.deepcopy(dict(fixture.checkpoint,state_dict=self.old.state_dict(),
                                      optimizer=old_opt.state_dict(),optimizer_param_names=_optimizer_parameter_names(self.old,old_opt)))
        self.model=fixture.model
        self.model.head.birs=TinyBranch()
        self.model.head.birs.version='v6'
        # Deliberately change the branch parameter layout and policy.
        self.model.head.birs.extra=nn.Linear(2,3)
        self.model.head.birs.schema_version.fill_(13)
        self.model.head.birs.policy_signature.copy_(torch.tensor([7,8],dtype=torch.uint8))
        self.optimizer=torch.optim.Adam(self.model.parameters(),lr=.9,amsgrad=True)
        self.scheduler=torch.optim.lr_scheduler.StepLR(self.optimizer,step_size=3)
        self.x=fixture.x

    def test_restore_epoch_scheduler_upstream_and_fresh_branch(self):
        fresh=copy.deepcopy(self.model.head.birs.state_dict())
        source=copy.deepcopy(self.source)
        with tempfile.TemporaryDirectory(prefix='propvg_restart_birs_') as folder:
            path=Path(folder)/'epoch_20.pth';torch.save(source,path)
            epoch,best,miou,strict,meta=load_checkpoint(self.model,resume_from=str(path),optimizer=self.optimizer,
                scheduler=self.scheduler,return_metadata=True,restart_birs=True,dataset='AerialVG')
        self.assertEqual((epoch,best,miou,strict),(19,0.,0.,True))
        self.assertTrue(meta['base_to_birs']);self.assertTrue(meta['birs_restart'])
        self.assertNotIn('best_top1_acc',meta)
        self.assertEqual(self.scheduler.state_dict(),source['scheduler'])
        for name,tensor in self.old.state_dict().items():
            if not name.startswith('head.birs.'):
                torch.testing.assert_close(tensor,self.model.state_dict()[name],rtol=0,atol=0)
        for name,value in fresh.items():
            if name!='training_epoch':torch.testing.assert_close(value,self.model.head.birs.state_dict()[name],rtol=0,atol=0)
        self.assertEqual(int(self.model.head.birs.training_epoch),19)
        for p in self.model.head.birs.parameters():self.assertNotIn(p,self.optimizer.state)
        # A next upstream optimizer update must match continuation of old BASE.
        old_opt=torch.optim.Adam(self.old.parameters(),lr=.004,amsgrad=True)
        old_opt.load_state_dict(source['optimizer'])
        for model,opt in ((self.old,old_opt),(self.model,self.optimizer)):
            opt.zero_grad();model(self.x).square().mean().backward();opt.step()
        for name,p in self.old.named_parameters():
            if not name.startswith('head.birs.'):
                torch.testing.assert_close(p,dict(self.model.named_parameters())[name],rtol=0,atol=0)

    def test_discards_old_branch_optimizer_slots_without_mutating_source(self):
        cp=copy.deepcopy(self.source)
        names=cp['optimizer_param_names'][0];ids=cp['optimizer']['param_groups'][0]['params']
        for name,identifier in zip(names,ids):
            if name.startswith('head.birs.'):
                cp['optimizer']['state'][identifier]={'dummy':torch.tensor(99.)}
        original_keys=list(cp['state_dict']);original_names=copy.deepcopy(cp['optimizer_param_names'])
        converted=_prepare_birs_restart_resume(self.model,self.optimizer,cp)
        self.assertEqual(list(cp['state_dict']),original_keys)
        self.assertEqual(cp['optimizer_param_names'],original_names)
        self.assertFalse(any('dummy' in state for state in converted['optimizer']['state'].values()))

    def test_parallel_names_and_group_layout(self):
        cp=copy.deepcopy(self.source)
        cp['state_dict']={'module.'+name:value for name,value in cp['state_dict'].items()}
        cp['optimizer_param_names']=[['module.'+name for name in names] for names in cp['optimizer_param_names']]
        converted=_prepare_birs_restart_resume(self.model,self.optimizer,cp)
        self.model.load_state_dict(converted['state_dict'],strict=True)

    def test_reject_trained_or_unknown_branch(self):
        for steps in (None,torch.tensor(1),torch.tensor(-1),torch.tensor(float('nan')),torch.zeros(2)):
            cp=copy.deepcopy(self.source)
            if steps is None:cp['state_dict'].pop('head.birs.trained_steps')
            else:cp['state_dict']['head.birs.trained_steps']=steps
            with self.subTest(steps=steps),self.assertRaisesRegex(ValueError,'trained_steps'):
                _prepare_birs_restart_resume(self.model,self.optimizer,cp)

    def test_reject_nonbirs_and_changed_upstream(self):
        cp=copy.deepcopy(self.source)
        cp['state_dict']['head.bcem.weight']=torch.zeros(2,2)
        with self.assertRaisesRegex(ValueError,'architecture differs'):
            _prepare_birs_restart_resume(self.model,self.optimizer,cp)
        self.model.head.birs.version='v5'
        with self.assertRaisesRegex(ValueError,'v6'):
            _prepare_birs_restart_resume(self.model,self.optimizer,self.source)

    def test_reject_missing_or_malformed_optimizer_metadata(self):
        for kind in ('scheduler','names','group','duplicate','absent_name'):
            cp=copy.deepcopy(self.source)
            if kind=='scheduler':cp.pop('scheduler')
            elif kind=='names':cp['optimizer_param_names'][0].pop()
            elif kind=='group':cp['optimizer_param_names'].append([])
            elif kind=='duplicate':cp['optimizer_param_names'][0][1]=cp['optimizer_param_names'][0][0]
            else:cp['optimizer_param_names'][0][0]='head.missing.weight'
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                _prepare_birs_restart_resume(self.model,self.optimizer,cp)

    def test_reject_amp_and_conflicting_load_modes_before_io(self):
        for kwargs in ({'amp':True},{'base_to_birs':True},{'load_from':'unused.pth'}):
            with self.subTest(kwargs=kwargs),self.assertRaises((ValueError,AssertionError)):
                load_checkpoint(self.model,resume_from='unused.pth',optimizer=self.optimizer,
                                scheduler=self.scheduler,restart_birs=True,**kwargs)


if __name__=='__main__':unittest.main()
