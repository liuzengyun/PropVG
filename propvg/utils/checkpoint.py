import torch
import shutil
import os
import os.path as osp
import re
from propvg.utils import is_main
from .logger import get_root_logger
import copy

try:
    import apex
except:
    pass


def is_paral_model(model):
    from mmcv.parallel import MMDistributedDataParallel
    from torch.nn.parallel import DistributedDataParallel

    return isinstance(model, MMDistributedDataParallel) or isinstance(model, DistributedDataParallel)


def is_paral_state(state_dict):
    return list(state_dict.keys())[0].startswith("module.")


def de_parallel(state_dict):
    new_state_dict = {}
    for key, value in state_dict.items():
        new_state_dict[key[7:]] = value
    return new_state_dict


def _optimizer_parameter_names(model, optimizer):
    names = {id(parameter): name[7:] if name.startswith("module.") else name
             for name, parameter in model.named_parameters()}
    return [[names[id(parameter)] for parameter in group["params"]] for group in optimizer.param_groups]


def _validate_crs_checkpoint(model, state):
    """Do not fall back to random CRS weights when loading a task checkpoint."""
    base = model.module if hasattr(model, "module") else model
    scorer = getattr(getattr(base, "head", None), "mrsm", None)
    if scorer is None:
        return
    normalized = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    expected = {"head.mrsm." + key for key in scorer.state_dict()}
    if not expected.issubset(normalized):
        raise ValueError("Checkpoint has incomplete CRS weights; it cannot be used for evaluation or resume. "
                         "Use a compatible CRS checkpoint, or --finetune-from to initialize new training.")


def _validate_bcem_geometry(model, state):
    """Never silently evaluate a 3D geometry branch with 9D position weights."""
    base = model.module if hasattr(model, "module") else model
    branch = getattr(getattr(base, "head", None), "bcem", None)
    if branch is None:
        return
    normalized = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    for key, value in branch.state_dict().items():
        if not key.startswith(("position_mlp.", "pair_position.")):
            continue
        name = "head.bcem." + key
        if name in normalized and normalized[name].shape != value.shape:
            raise ValueError("BCEM checkpoint geometry differs from config; match geometry_mode "
                             "('legacy' for old 9D checkpoints, 'direction_distance' for new 3D ones).")


def _validate_birs_checkpoint(model, state):
    """Enabled BIRS must not silently load random/incompatible branch weights."""
    base = model.module if hasattr(model, "module") else model
    branch = getattr(getattr(base, "head", None), "birs", None)
    if branch is None:
        return
    normalized = {key[7:] if key.startswith("module.") else key: value for key, value in state.items()}
    expected = {"head.birs." + key: value for key, value in branch.state_dict().items()}
    if not expected.keys() <= normalized.keys() or any(normalized[key].shape != value.shape for key, value in expected.items()):
        raise ValueError("Enabled BIRS requires its complete checkpoint. For baseline initialization use "
                         "--finetune-from; for old-model evaluation set enable_birs=False.")
    for key in ("schema_version", "policy_signature"):
        if not torch.equal(normalized["head.birs." + key].cpu(), getattr(branch, key).cpu()):
            raise ValueError("BIRS checkpoint policy differs from config: " + key)


def _load_optimizer_state(model, optimizer, checkpoint, model_state):
    """Resume across removal of inactive branches without shifting Adam states."""
    saved = checkpoint["optimizer"]
    current_names = _optimizer_parameter_names(model, optimizer)
    saved_names = checkpoint.get("optimizer_param_names")
    normalize = lambda name: name[7:] if name.startswith("module.") else name
    if saved_names is not None:
        saved_names = [[normalize(name) for name in group] for group in saved_names]
    elif [len(group["params"]) for group in saved["param_groups"]] == [len(group) for group in current_names]:
        optimizer.load_state_dict(saved)
        return
    else:
        # Older train.py groups parameters by backbone/language/head. Recover
        # the original order from state_dict, using known parameter names only
        # (not buffers or repeated state_dict aliases of shared parameters).
        omitted_owners = {}
        for prefix, module in model.named_modules():
            prefix = normalize(prefix)
            for name in getattr(module, "_omitted_parameter_names", []):
                full_name = prefix + "." + name if prefix else name
                omitted_owners[full_name] = prefix + "." if prefix else ""
        active_names = {name for group in current_names for name in group}
        legacy_order = [normalize(name) for name in model_state
                        if normalize(name) in active_names or normalize(name) in omitted_owners]
        saved_names = []
        for group in current_names:
            members = set(group)
            removed_members = {name for name, owner in omitted_owners.items()
                               if any(active.startswith(owner) for active in group)}
            saved_names.append([name for name in legacy_order if name in members or name in removed_members])

    if len(saved_names) != len(current_names) or len(saved["param_groups"]) != len(current_names):
        raise ValueError("Cannot safely resume optimizer: parameter group layout changed")
    groups, retained_ids = [], set()
    for old_group, names, current in zip(saved["param_groups"], saved_names, current_names):
        if len(names) != len(old_group["params"]):
            raise ValueError("Cannot recover legacy optimizer parameter names; use --finetune-from instead")
        current_set = set(current)
        retained = [(name, index) for name, index in zip(names, old_group["params"]) if name in current_set]
        if [name for name, _ in retained] != current:
            raise ValueError("Cannot safely resume optimizer: active parameter order changed")
        ids = [index for _, index in retained]
        groups.append(dict(old_group, params=ids))
        retained_ids.update(ids)
    optimizer.load_state_dict({"param_groups": groups,
                               "state": {key: value for key, value in saved["state"].items() if key in retained_ids}})


def log_loaded_info(ckpt, load_file, dataset=None):
    logger = get_root_logger()
    log_str = f"loaded checkpoint from {load_file}\n"
    best_d_acc, best_miou = 0.0, 0.0

    if "epoch" and "lr" in ckpt:
        log_str += f"epoch: {ckpt['epoch']+1} lr: {ckpt['lr']:.6f}\n"
    if dataset == "GRefCOCO":
        if "best_F1score" in ckpt:
            log_str += f"best F1score: {ckpt['best_F1score']:.2f}\n"
            best_d_acc = ckpt["best_F1score"]
        if "best_gIoU" in ckpt:
            log_str += f"best gIoU: {ckpt['best_gIoU']:.2f}\n"
            best_miou = ckpt["best_gIoU"]
    elif dataset == "RefZOM":
        if "best_mIoU" in ckpt:
            log_str += f"best best_mIoU: {ckpt['best_mIoU']:.2f}\n"
            best_d_acc = ckpt["best_F1score"]
        if "best_macc" in ckpt:
            log_str += f"best best_macc: {ckpt['best_macc']:.2f}\n"
            best_miou = ckpt["best_macc"]
    elif dataset == "AerialVG":
        best_d_acc = ckpt.get(
            "running_best_top1_acc",
            max(ckpt.get("best_top1_acc", 0.0), ckpt.get("top1_acc", 0.0)),
        )
        best_miou = ckpt.get("best_mIoU_at_top1", ckpt.get("best_mIoU", 0.0))
        log_str += f"best Top-1 Acc@0.5: {best_d_acc:.2f}\n"
        if "best_top5_acc_at_top1" in ckpt:
            log_str += f"Top-5 Acc@0.5 at best Top-1: {ckpt['best_top5_acc_at_top1']:.2f}\n"
        log_str += f"box mIoU at best Top-1: {best_miou:.2f}\n"
    logger.info(log_str)
    return best_d_acc, best_miou


# only for finetuning, if resume from pretraining, use load_checkpoint
def load_pretrained_checkpoint(model, finetune_from=None, amp=False, dataset=None):
    # assert model_ema is None, "We do not use EMA during finetuning."
    start_epoch, best_d_acc, best_miou = -1, 0.0, 0.0
    ckpt = torch.load(finetune_from, map_location=lambda storage, loc: storage.cuda())
    state = ckpt["state_dict"]
    if is_paral_state(state) and not is_paral_model(model):
        state = de_parallel(state)
    state_copy = copy.deepcopy(state)
    _validate_bcem_geometry(model, state_copy)
    if any((key[7:] if key.startswith("module.") else key).startswith("head.birs.") for key in state_copy):
        _validate_birs_checkpoint(model, state_copy)
    # state_copy.pop("lan_enc.embedding.weight")

    # model_seq_embed_dim = model.head.transformer.seq_positional_encoding.embedding.weight.size(
    #     0)
    # state_seq_embed_dim = state_copy["head.transformer.seq_positional_encoding.embedding.weight"].size(
    #     0)
    # # finetuning on RES since pretraining is only performed on REC
    # if model_seq_embed_dim != state_seq_embed_dim:
    #     state_copy.pop("head.transformer.seq_positional_encoding.embedding.weight")
    missing_keys, unexpected_keys = model.load_state_dict(state_copy, strict=False)
    if is_main():
        logger = get_root_logger()
        logger.info("missing keys:{}".format(missing_keys))
        logger.info("unexpected keys:{}".format(unexpected_keys))
    if "amp" in ckpt and amp:
        apex.amp.load_state_dict(ckpt["amp"])
    if is_main():
        best_d_acc, best_miou = log_loaded_info(ckpt, finetune_from, dataset)
    return start_epoch, best_d_acc, best_miou


def _prepare_base_birs_resume(model, optimizer, checkpoint):
    """Strictly extend a BASE checkpoint, preserving named Adam states only."""
    base = model.module if hasattr(model, "module") else model
    branch = getattr(getattr(base, "head", None), "birs", None)
    if branch is None:
        raise ValueError("base_birs_resume_from requires enable_birs=True")
    required = ("epoch", "optimizer", "optimizer_param_names", "scheduler")
    if any(key not in checkpoint for key in required):
        raise ValueError("BASE-to-BIRS resume requires epoch, scheduler and optimizer with parameter names; "
                         "weights-only/unnamed legacy checkpoints require --finetune-from instead")
    if isinstance(checkpoint['epoch'], bool) or not isinstance(checkpoint['epoch'], int) or checkpoint['epoch'] < 0:
        raise ValueError("BASE checkpoint epoch must be a nonnegative zero-based integer")
    normalize = lambda name: name[7:] if name.startswith("module.") else name
    state = {normalize(name): value for name, value in checkpoint['state_dict'].items()}
    expected = base.state_dict()
    if any(name.startswith('head.birs.') for name in state):
        raise ValueError("Source already contains BIRS; use resume_from with its matching config")
    base_expected = {name: value for name, value in expected.items() if not name.startswith('head.birs.')}
    if state.keys() != base_expected.keys() or any(state[name].shape != value.shape
                                                  for name, value in base_expected.items()):
        raise ValueError("BASE model architecture differs: only adding head.birs is allowed; "
                         "match BCEM/Grab/detector and all other model settings")
    if optimizer is None:
        raise ValueError("BASE-to-BIRS resume requires an optimizer")
    current_names = _optimizer_parameter_names(model, optimizer)
    current = optimizer.state_dict()
    saved = checkpoint['optimizer']
    saved_names = [[normalize(name) for name in group] for group in checkpoint['optimizer_param_names']]
    if not (len(current_names) == len(saved_names) == len(saved['param_groups'])):
        raise ValueError("BASE optimizer parameter group layout differs")
    groups, states = [], {}
    for names, fresh_group, old_names, old_group in zip(
            current_names, current['param_groups'], saved_names, saved['param_groups']):
        if (len(old_names) != len(old_group['params']) or len(set(old_names)) != len(old_names)
                or [name for name in names if not name.startswith('head.birs.')] != old_names):
            raise ValueError("BASE optimizer parameters differ beyond newly added BIRS; cannot safely resume")
        ids = dict(zip(names, fresh_group['params']))
        groups.append(dict(old_group, params=fresh_group['params']))
        for name, old_id in zip(old_names, old_group['params']):
            if old_id in saved['state']:
                states[ids[name]] = saved['state'][old_id]
    # Add only freshly initialized branch state; no random fallback for BASE weights.
    state.update({name: value for name, value in expected.items() if name.startswith('head.birs.')})
    if hasattr(branch, 'set_training_epoch'):
        key = 'head.birs.training_epoch'
        if key in state:
            state[key] = torch.full_like(state[key], checkpoint['epoch'])
    parallel = any(name.startswith('module.') for name in model.state_dict())
    if parallel:
        state = {'module.' + name: value for name, value in state.items()}
    converted = dict(checkpoint, state_dict=state,
                     optimizer={'state': states, 'param_groups': groups},
                     optimizer_param_names=current_names)
    return converted


def _prepare_birs_restart_resume(model, optimizer, checkpoint):
    """Discard an UNUSED archived BIRS; strictly restore all upstream state.

    Conversion is in memory only. Parameter names, not optimizer slot positions,
    distinguish the old branch from upstream parameters and from the new branch.
    """
    base = model.module if hasattr(model,'module') else model
    branch = getattr(getattr(base,'head',None),'birs',None)
    if getattr(branch,'version',None) != 'v6':
        raise ValueError('birs_restart_resume_from requires the current BIRS v6 enabled')
    required=('state_dict','epoch','optimizer','optimizer_param_names','scheduler')
    if any(key not in checkpoint for key in required):
        raise ValueError('BIRS restart requires a full checkpoint: epoch, optimizer, parameter names and scheduler')
    normalize=lambda name:name[7:] if name.startswith('module.') else name
    state={normalize(name):value for name,value in checkpoint['state_dict'].items()}
    if len(state)!=len(checkpoint['state_dict']):
        raise ValueError('Duplicate normalized checkpoint parameter names')
    steps=state.get('head.birs.trained_steps')
    if (not torch.is_tensor(steps) or steps.numel()!=1
            or not torch.isfinite(steps).all() or steps.item()!=0):
        raise ValueError('BIRS restart requires saved head.birs.trained_steps == 0; trained/unknown branches are rejected')
    saved=checkpoint['optimizer']
    names=checkpoint['optimizer_param_names']
    if len(names)!=len(saved['param_groups']):
        raise ValueError('BIRS restart optimizer parameter groups/names differ')
    groups,filtered_names,retained_ids=[],[],set()
    seen_names,seen_ids=set(),set()
    for group,group_names in zip(saved['param_groups'],names):
        normalized=[normalize(name) for name in group_names]
        ids=group['params']
        if len(normalized)!=len(ids):
            raise ValueError('BIRS restart optimizer parameter names/IDs differ')
        kept_names,kept_ids=[],[]
        for name,identifier in zip(normalized,ids):
            if name in seen_names or identifier in seen_ids:
                raise ValueError('Duplicate optimizer parameter name/ID')
            seen_names.add(name);seen_ids.add(identifier)
            if name not in state:
                raise ValueError('Optimizer parameter absent from checkpoint model: '+name)
            if not name.startswith('head.birs.'):
                kept_names.append(name);kept_ids.append(identifier);retained_ids.add(identifier)
        filtered_names.append(kept_names)
        groups.append(dict(group,params=kept_ids))
    stripped=dict(checkpoint,
                  state_dict={name:value for name,value in state.items() if not name.startswith('head.birs.')},
                  optimizer={'param_groups':groups,'state':{key:value for key,value in saved['state'].items() if key in retained_ids}},
                  optimizer_param_names=filtered_names)
    # Also checks exact upstream model layout and optimizer group/name ordering;
    # inserts only the freshly initialized current branch and its epoch buffer.
    return _prepare_base_birs_resume(model,optimizer,stripped)


def load_checkpoint(model, resume_from=None, load_from=None, amp=False, optimizer=None, scheduler=None,
                    dataset=None, return_metadata=False, base_to_birs=False, restart_birs=False):
    start_epoch, best_d_acc, best_giou, best_oiou = -1, 0.0, 0.0, 0.0
    flag = True
    assert not (resume_from is not None and load_from is not None)
    load_file = resume_from or load_from
    if base_to_birs and restart_birs:
        raise ValueError('base_to_birs and restart_birs are mutually exclusive')
    initialize_birs = base_to_birs or restart_birs
    if initialize_birs:
        if not resume_from or load_from or scheduler is None:
            raise ValueError("BASE-to-BIRS requires resume path and scheduler")
        if amp:
            raise ValueError("BASE-to-BIRS currently requires use_fp16=False (Apex master parameters cannot be extended safely)")
        prepare = _prepare_birs_restart_resume if restart_birs else _prepare_base_birs_resume
        ckpt = prepare(model, optimizer, torch.load(load_file, map_location='cpu'))
    else:
        ckpt = torch.load(load_file, map_location=lambda storage, loc: storage.cuda())
    state = ckpt["state_dict"]
    if "ema_state_dict" in ckpt:
        ema_state = ckpt["ema_state_dict"]
        if is_paral_state(ema_state) and not is_paral_model(model):
            ema_state = de_parallel(ema_state)
    if is_paral_state(state) and not is_paral_model(model):
        state = de_parallel(state)
    _validate_crs_checkpoint(model, state)
    _validate_bcem_geometry(model, state)
    _validate_birs_checkpoint(model, state)
    if initialize_birs:
        model.load_state_dict(state, strict=True)
    else:
        try:
            model.load_state_dict(state, strict=True)
        except:
            model.load_state_dict(state, strict=False)
            flag = False
    if optimizer is not None and "optimizer" in ckpt:
        _load_optimizer_state(model, optimizer, ckpt, state)
    if scheduler is not None and "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if "amp" in ckpt and amp:
        apex.amp.load_state_dict(ckpt["amp"])

    if "epoch" in ckpt:
        if load_from is None and resume_from is not None:
            start_epoch = ckpt["epoch"]
    if is_main():
        best_d_acc, best_giou = log_loaded_info(ckpt, load_file, dataset)
        if initialize_birs:
            label = 'Unused old BIRS -> fresh BIRS' if restart_birs else 'BASE -> BIRS'
            get_root_logger().info(label+": restored epoch/optimizer/scheduler; initialized only BIRS. "
                                   "Best metrics reset for the new experiment.")
    if initialize_birs:
        best_d_acc, best_giou = 0.0, 0.0
    result = (start_epoch, best_d_acc, best_giou, flag)
    if return_metadata:
        metadata_keys = (
            "epoch", "top1_acc", "top5_acc", "mIoU",
            "best_top1_acc", "running_best_top1_acc",
            "best_top5_acc_at_top1", "best_mIoU_at_top1",
            "scheduler_state_is_next_epoch",
        )
        metadata = {key: ckpt[key] for key in metadata_keys if key in ckpt}
        if initialize_birs:
            metadata = {key: value for key, value in metadata.items()
                        if key in ('epoch', 'scheduler_state_is_next_epoch')}
            metadata['base_to_birs'] = True
            if restart_birs:
                metadata['birs_restart'] = True
        return result + (metadata,)
    return result


def _prune_epoch_checkpoints(work_dir, max_keep_ckpts):
    """Keep the highest numbered epoch snapshots; never remove named best/latest."""
    snapshots = []
    with os.scandir(work_dir) as entries:
        for entry in entries:
            match = re.fullmatch(r"epoch_(\d+)\.pth", entry.name)
            if match and entry.is_file(follow_symlinks=False):
                snapshots.append((int(match.group(1)), entry.path))
    for _, path in sorted(snapshots)[:-max_keep_ckpts]:
        os.remove(path)


def save_checkpoint(
    work_dir, interval, model, optimizer, scheduler, checkpoint,
    save_key_metric={"Det": "F1score", "Seg": "gIoU"}, max_keep_ckpts=0,
):
    """Save latest/best plus periodic snapshots; 0 disables snapshot pruning."""
    if isinstance(max_keep_ckpts, bool) or not isinstance(max_keep_ckpts, int) or max_keep_ckpts < 0:
        raise ValueError("max_keep_ckpts must be a nonnegative integer")
    epoch = checkpoint["epoch"] + 1
    logger = get_root_logger()
    use_fp16 = checkpoint.pop("use_fp16", False)
    if use_fp16:
        checkpoint.update({"amp": apex.amp.state_dict()})
    checkpoint.update(
        {
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "optimizer_param_names": _optimizer_parameter_names(model, optimizer),
            "scheduler": scheduler.state_dict(),
            "scheduler_state_is_next_epoch": True,
            "lr": optimizer.param_groups[0]["lr"],
        }
    )
    latest_path = osp.join(work_dir, "latest.pth")
    det_best_name = "top1_best.pth" if save_key_metric.get("Det") == "top1_acc" else "det_best.pth"
    det_best_path = osp.join(work_dir, det_best_name)
    segm_best_path = osp.join(work_dir, "segm_best.pth")
    torch.save(checkpoint, latest_path)
    if is_main():
        logger.info(f"saved epoch {epoch} checkpoint at {latest_path}")
    if interval > 0 and epoch % interval == 0:
        shutil.copyfile(latest_path, osp.join(work_dir, f"epoch_{epoch}.pth"))
    if checkpoint[save_key_metric["Det"]] > checkpoint["best_{}".format(save_key_metric["Det"])]:
        shutil.copyfile(latest_path, det_best_path)
        if is_main():
            logger.info(f"saved epoch {epoch} checkpoint at {det_best_path}")
    seg_metric = save_key_metric.get("Seg")
    if seg_metric is not None and checkpoint[seg_metric] > checkpoint["best_{}".format(seg_metric)]:
        shutil.copyfile(latest_path, segm_best_path)
        if is_main():
            logger.info(f"saved epoch {epoch} checkpoint at {segm_best_path}")
    # Prune only after all current snapshots and best checkpoints save successfully.
    if interval > 0 and epoch % interval == 0 and max_keep_ckpts > 0:
        _prune_epoch_checkpoints(work_dir, max_keep_ckpts)
