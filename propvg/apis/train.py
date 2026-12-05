import time
import copy
import os
import numpy
import torch
import random

from propvg.apis.test import grec_evaluate_f1_nacc, gres_evaluate

from .test import accuracy
from propvg.datasets import extract_data
from propvg.utils import get_root_logger, reduce_mean, is_main
from propvg.utils.experiment_tracking import log_metrics, set_tracking_context

try:
    import apex
except:
    pass


# Only suppress these fields in the human-readable console/text log. Keep
# collecting them for optimization, trained-step bookkeeping, and tracking.
HIDDEN_BIRS_LOG_FIELDS = frozenset({
    "loss_birs_final", "birs_supervised_samples", "birs_strength",
    "birs_target_count", "birs_target_cap_rate", "birs_reference_count",
    "birs_eligible", "birs_delta_abs", "birs_null_attention",
    "birs_sparse_reference_count", "birs_refer_in_topn", "birs_reachable",
    "birs_corrected", "birs_harmed", "birs_rank_changed",
})

BIRS_ITERATION_COUNT_FIELDS = frozenset({
    "birs_corrected_count", "birs_harmed_count", "birs_batch_samples",
})


def format_birs_log_fields(history):
    """Print current global-batch counts, never an averaged sample count."""
    is_v6 = "birs_corrected_count" in history
    fields = []
    for key, values in history.items():
        if key in BIRS_ITERATION_COUNT_FIELDS:
            fields.append(f"{key}: {int(round(values[-1]))}, ")
        elif key not in HIDDEN_BIRS_LOG_FIELDS or (is_v6 and key == "loss_birs_final"):
            fields.append(f"{key}: {sum(values) / len(values):.4f}, ")
    return "".join(fields)


def collect_training_metrics(metrics, distributed=False):
    """Reduce detached log scalars together, preserving each dtype/device.

    All ranks must supply the same ordered keys, as with the previous scalar
    collectives. Losses used for backward and BIRS's own reductions are untouched.
    Normally every metric is float32 on one GPU: one collective and one D2H
    transfer rather than one of each per field. Mixed dtypes are not rounded.
    """
    groups = {}
    for name, value in metrics.items():
        if value.numel() != 1:
            raise ValueError("Training log metrics must be scalar: " + name)
        groups.setdefault((value.device, value.dtype), []).append((name, value.detach().reshape(())))
    result = {}
    for entries in groups.values():
        packed = torch.stack([value for _, value in entries])
        if distributed:
            packed = reduce_mean(packed)
        result.update(zip((name for name, _ in entries), packed.cpu().tolist()))
    return {name: result[name] for name in metrics}


def set_random_seed(seed, deterministic=False, strict=False):
    """Args:
    seed (int): Seed to be used.
    deterministic (bool): Whether to set the deterministic option for
        CUDNN backend, i.e., set `torch.backends.cudnn.deterministic`
        to True and `torch.backends.cudnn.benchmark` to False.
        Default: False.
    """
    random.seed(seed)
    numpy.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if strict:
        # Use deterministic kernels whenever PyTorch provides them. Some
        # third-party CUDA extensions used by Deformable-DETR are outside
        # PyTorch's determinism checks, so warn instead of aborting training.
        torch.use_deterministic_algorithms(True, warn_only=True)


def clip_training_gradients(model, max_norm):
    """Isolate detached/corrected-v6 auxiliary gradients from base clipping."""
    base_model = model.module if hasattr(model, "module") else model
    head = getattr(base_model, "head", base_model)
    independent = []
    birs = getattr(head, "birs", None)
    if birs is not None and (birs.detach_inputs or getattr(birs, "separate_gradient_clip", False)):
        independent.append(birs)
    if not independent:
        return torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
    independent_parameters = [list(branch.parameters()) for branch in independent]
    independent_ids = {id(parameter) for parameters in independent_parameters for parameter in parameters}
    base_parameters = [parameter for parameter in model.parameters() if id(parameter) not in independent_ids]
    torch.nn.utils.clip_grad_norm_(base_parameters, max_norm)
    for parameters in independent_parameters:
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    return norm


def train_model(epoch, cfg, model, optimizer, loader):
    model.train()
    base_model = model.module if hasattr(model, "module") else model
    branch = getattr(getattr(base_model, "head", None), "birs", None)
    if branch is not None and getattr(branch, "start_after_epoch", 0) and is_main():
        first = branch.start_after_epoch+1
        get_root_logger().info(
            f"BIRS v6 schedule: epoch {epoch+1}, "
            + (f"active (first active epoch: {first})" if epoch >= branch.start_after_epoch
               else f"inactive; original CRS only through epoch {first-1}")
        )

    if cfg.distributed:
        loader.sampler.set_epoch(epoch)

    device = list(model.parameters())[0].device

    batches = len(loader)
    end = time.time()

    loss_det_list, loss_mask_list, loss_label_nt_list, loss_refer_list, loss_filter_list = [], [], [], [], []
    auxiliary_history = {}
    iteration_times, data_times = [], []
    for batch, inputs in enumerate(loader):
        data_time = time.time() - end
        if not cfg.distributed:
            inputs = extract_data(inputs)

        losses, predictions = model(**inputs, epoch=epoch, rescale=False)

        # One shared, immutable fallback instead of five eagerly allocated
        # CUDA tensors on every iteration, even when all losses are present.
        zero_loss = torch.zeros(1, device=device)
        loss_det = losses.pop("loss_det", zero_loss)
        loss_mask = losses.pop("loss_mask", zero_loss)
        loss_label_nt = losses.pop("loss_label_nt", zero_loss)
        loss_refer = losses.pop("loss_refer", zero_loss)
        loss_filter = losses.pop("loss_filter", zero_loss)
        loss = loss_det + loss_mask + loss_label_nt + loss_refer + loss_filter
        birs_values = {}
        if any(key.startswith("loss_birs_") for key in losses):
            for key in tuple(losses):
                if key.startswith("loss_birs_"):
                    value = losses.pop(key)
                    loss = loss + value
                    birs_values[key] = value.detach()
                elif key.startswith("metric_birs_"):
                    birs_values[key[len("metric_"):]] = losses.pop(key).detach()
        # loss = loss_det
        optimizer.zero_grad()
        if cfg.use_fp16:
            with apex.amp.scale_loss(loss, optimizer) as scaled_loss:
                scaled_loss.backward()
        else:
            loss.backward()
        if cfg.grad_norm_clip:
            clip_training_gradients(model, cfg.grad_norm_clip)
        optimizer.step()
        if birs_values:
            supervised = birs_values["birs_supervised_samples"].item() > 0
            if getattr(branch, "version", None) == "v6":
                if getattr(branch, "scoring_objective", None) == 'factual':
                    supervised = any(weight > 0 and birs_values.get(key, loss.new_zeros(())).item() > 0
                                     for key,weight in (('birs_factual_samples',branch.factual_loss_weight),
                                                        ('birs_cf_samples',branch.cf_aux_loss_weight),
                                                        ('birs_factual_samples',getattr(branch,'fusion_loss_weight',0.)
                                                         if getattr(branch,'enable_factual_fusion',False) else 0.),
                                                        ('birs_gate_weight_sum',getattr(branch,'gate_loss_weight',0.))))
                else:
                    supervised |= any(birs_values.get(key, loss.new_zeros(())).item() > 0
                                      for key in ("birs_independent_samples", "birs_ranking_samples"))
            if supervised:
                base_model.head.birs.mark_optimizer_step()

        logged = collect_training_metrics(dict(
            loss_det=loss_det, loss_mask=loss_mask, loss_label_nt=loss_label_nt,
            loss_refer=loss_refer, loss_filter=loss_filter, **birs_values), cfg.distributed)
        loss_det_list.append(logged["loss_det"])
        loss_mask_list.append(logged["loss_mask"])
        loss_label_nt_list.append(logged["loss_label_nt"])
        loss_refer_list.append(logged["loss_refer"])
        loss_filter_list.append(logged["loss_filter"])
        for key in birs_values:
            auxiliary_history.setdefault(key, []).append(logged[key])

        iteration_times.append(time.time() - end)
        data_times.append(data_time)

        if is_main():
            if (batch + 1) % cfg.log_interval == 0 or batch + 1 == batches:
                logger = get_root_logger()
                logger.info(
                    f"train - epoch [{epoch+1}]-[{batch+1}/{batches}] "
                    + f"time: {(time.time()- end):.2f}, data_time: {data_time:.2f}, "
                    + f"loss_det: {sum(loss_det_list) / len(loss_det_list) :.4f}, "
                    + f"loss_mask: {sum(loss_mask_list) / len(loss_mask_list):.4f}, "
                    + f"loss_nt: {sum(loss_label_nt_list) / len(loss_label_nt_list):.4f}, "
                    + f"loss_refer: {sum(loss_refer_list) / len(loss_refer_list):.4f}, "
                    + f"loss_filter: {sum(loss_filter_list) / len(loss_filter_list):.4f}, "
                    + f"lr: {optimizer.param_groups[0]['lr']:.6f}, "
                    + format_birs_log_fields(auxiliary_history)
                )

                values = {
                        "loss_det": sum(loss_det_list) / len(loss_det_list),
                        "loss_mask": sum(loss_mask_list) / len(loss_mask_list),
                        "loss_label_nt": sum(loss_label_nt_list) / len(loss_label_nt_list),
                        "loss_refer": sum(loss_refer_list) / len(loss_refer_list),
                        "loss_filter": sum(loss_filter_list) / len(loss_filter_list),
                        "lr": optimizer.param_groups[0]["lr"],
                        **{key: (values[-1] if key in BIRS_ITERATION_COUNT_FIELDS else sum(values) / len(values))
                           for key, values in auxiliary_history.items()},
                    }
                set_tracking_context(epoch=epoch + 1, global_step=epoch * batches + batch + 1)
                # Reuse already-reduced CPU values: no new model forward,
                # tensor transfer, gradient scan or distributed collective.
                history = dict(loss_det=loss_det_list, loss_mask=loss_mask_list,
                               loss_label_nt=loss_label_nt_list, loss_refer=loss_refer_list,
                               loss_filter=loss_filter_list, **auxiliary_history)
                window = batch % cfg.log_interval + 1
                metrics = dict(values)  # Retain old chart names for comparisons.
                for key, series in history.items():
                    metrics["train/" + key] = (series[-1] if key in BIRS_ITERATION_COUNT_FIELDS
                                               else sum(series) / len(series))
                    metrics["train_current/" + key] = series[-1]
                    metrics["train_window/" + key] = sum(series[-window:]) / window
                metrics["train/loss_total"] = sum(value for key, value in values.items() if key.startswith("loss_"))
                metrics["time/iteration_seconds"] = sum(iteration_times[-window:]) / window
                metrics["time/data_seconds"] = sum(data_times[-window:]) / window
                nominal_batch = cfg.data.samples_per_gpu * (cfg.world_size if cfg.distributed else 1)
                metrics["perf/nominal_images_per_second"] = nominal_batch / max(metrics["time/iteration_seconds"], 1e-8)
                for group_index, group in enumerate(optimizer.param_groups):
                    group_name = ("backbone", "language", "head")[group_index] if len(optimizer.param_groups) == 3 else str(group_index)
                    metrics["lr/" + group_name] = group["lr"]
                if device.type == "cuda":
                    metrics["memory/allocated_mib"] = torch.cuda.memory_allocated(device) / 2**20
                    metrics["memory/reserved_mib"] = torch.cuda.memory_reserved(device) / 2**20
                    metrics["memory/peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
                log_metrics(metrics)

        end = time.time()
