"""Pre-CRS binding: self rescaling and candidate-conditioned CRS fusion.

No GT, CRS shortlist, external logit residual, or second CRS forward in forward().
The only registered CRS remains REFHead.mrsm (passed here as a callable).
"""
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .binding_residual import pairwise_iou
from .binding_residual_v5 import LocalBindingResidualScoring
from .geometry_encoding import geometry_dimension


class CounterfactualCRSScoring(LocalBindingResidualScoring):
    def __init__(self, hidden_channels=256, version="v9", num_groups=8,
                 kmeans_iters=6, reference_topk=64, duplicate_iou=0.8,
                 neighbour_topk=4, reference_confidence_threshold=0.2,
                 model_dim=128, num_heads=4, chunk_size=8, permutations=2,
                 geometry_mode="direction_distance", detach_inputs=False,
                 checkpoint_chunks=True, rescale_queries=True,
                 calibrate_crs=True, center_by_cluster=True,
                 binding_loss_weight=0.1, negative_topk=8, bce_loss_weight=1.0):
        # Do not construct legacy post-CRS beta/fusion/shortlist parameters.
        nn.Module.__init__(self)
        if version != "v9":
            raise ValueError("CounterfactualCRSScoring requires version='v9'")
        counts = (hidden_channels, num_groups, kmeans_iters, reference_topk,
                  neighbour_topk, model_dim, num_heads, chunk_size, permutations, negative_topk)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in counts):
            raise ValueError("v9 counts/dimensions must be positive integers")
        if model_dim % num_heads or not math.isfinite(duplicate_iou) or not 0 < duplicate_iou <= 1:
            raise ValueError("Invalid v9 attention dimensions/duplicate IoU")
        if (isinstance(reference_confidence_threshold, bool)
                or not math.isfinite(reference_confidence_threshold)
                or not 0 <= reference_confidence_threshold <= 1):
            raise ValueError("v9 reference_confidence_threshold must be in [0,1]")
        if (isinstance(binding_loss_weight, bool) or not math.isfinite(binding_loss_weight)
                or binding_loss_weight < 0):
            raise ValueError("v9 binding_loss_weight must be finite and nonnegative")
        if (isinstance(bce_loss_weight, bool) or not isinstance(bce_loss_weight, (int, float))
                or not math.isfinite(bce_loss_weight) or bce_loss_weight < 0):
            raise ValueError("v9 bce_loss_weight must be finite and nonnegative")
        for flag in (detach_inputs, checkpoint_chunks, rescale_queries, calibrate_crs, center_by_cluster):
            if not isinstance(flag, bool):
                raise ValueError("v9 switches must be bool")
        self.version = version
        self.num_groups, self.kmeans_iters = num_groups, kmeans_iters
        self.reference_topk, self.duplicate_iou = reference_topk, float(duplicate_iou)
        self.neighbour_topk = neighbour_topk
        self.reference_confidence_threshold = float(reference_confidence_threshold)
        self.chunk_size, self.permutations = chunk_size, permutations
        self.detach_inputs, self.checkpoint_chunks = detach_inputs, checkpoint_chunks
        self.rescale_queries, self.calibrate_crs = rescale_queries, calibrate_crs
        self.center_by_cluster = center_by_cluster
        self.binding_loss_weight, self.negative_topk = float(binding_loss_weight), negative_topk
        # Training-only multiplier: no new checkpoint keys or inference policy.
        self.bce_loss_weight = float(bce_loss_weight)
        self.geometry_mode, self.geometry_dim = geometry_mode, geometry_dimension(geometry_mode)
        self.capture_diagnostics = False
        self.allow_null, self.use_pair_product = False, False
        self.target_projection = nn.Linear(hidden_channels, model_dim)
        self.reference_projection = nn.Linear(hidden_channels, model_dim)
        self.text_projection = nn.Linear(hidden_channels, model_dim)
        self.geometry_projection = nn.Sequential(nn.Linear(self.geometry_dim, model_dim), nn.GELU(),
                                                 nn.Linear(model_dim, model_dim))
        self.pair_encoder = nn.Sequential(nn.Linear(3*model_dim, model_dim), nn.GELU(), nn.LayerNorm(model_dim))
        self.text_attention = nn.MultiheadAttention(model_dim, num_heads, dropout=0, batch_first=True)
        self.read_norm = nn.LayerNorm(model_dim)
        self.evidence_logit = nn.Linear(model_dim, 1)
        self.support = nn.Sequential(nn.Linear(3*model_dim, model_dim), nn.GELU(), nn.Linear(model_dim, 1))
        # Identity at initialization, but not gated on trained_steps at test.
        nn.init.zeros_(self.support[-1].weight)
        nn.init.zeros_(self.support[-1].bias)
        self.crs_gamma = nn.Parameter(torch.zeros(()))
        self.register_buffer("trained_steps", torch.tensor(0, dtype=torch.long))
        self.register_buffer("schema_version", torch.tensor(18, dtype=torch.long))
        policy = dict(version=version, hidden_channels=hidden_channels, num_groups=num_groups,
                      kmeans_iters=kmeans_iters, reference_topk=reference_topk, duplicate_iou=duplicate_iou,
                      neighbour_topk=neighbour_topk, reference_confidence_threshold=reference_confidence_threshold,
                      model_dim=model_dim, num_heads=num_heads, permutations=permutations,
                      geometry_mode=geometry_mode, rescale_queries=rescale_queries,
                      calibrate_crs=calibrate_crs, center_by_cluster=center_by_cluster,
                      control="changed_legal_cyclic_v1", center="eligible_group_mean_no_std",
                      routes="one_input_self_scale_and_internal_sentence_word_weight_v1")
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.register_buffer("policy_signature", torch.tensor(list(digest), dtype=torch.uint8))

    def center_binding(self, binding, groups, eligible):
        """Center against eligible same-cluster competitors, never all queries."""
        if not self.center_by_cluster:
            return binding.masked_fill(~eligible, 0), eligible
        ids = groups.clamp(min=0)
        total = binding.new_zeros(binding.shape[0], self.num_groups).scatter_add(1, ids, binding*eligible)
        count = binding.new_zeros(total.shape).scatter_add(1, ids, eligible.to(binding.dtype))
        mean = (total/count.clamp(min=1)).gather(1, ids)
        effective = eligible & (count.gather(1, ids) > 1)
        return (binding-mean).masked_fill(~effective, 0), effective

    @staticmethod
    def changed_control(geometry, control, legal):
        return (((geometry-control).abs().amax(-1) > 1e-6) & legal).any(-1) & (legal.sum(-1) >= 2)

    def _score_interventions(self, target, reference, geometry, text, padding,
                             sentence, legal, source, reader=None):
        """Batch independent factual/control scenes, keeping reference axes apart.

        Geometry MLP is pointwise and dropout-free, so encoding commutes with
        the existing permutations. Encode once without detaching gradients.
        [B,C,V,H,D] -> [B,C*V,H,D] only merges the independent candidate axis;
        attention/sparsemax still operate within each scene's H references.
        """
        encoded = self.geometry_projection(geometry)
        versions, changes = [encoded], []
        for number in range(self.permutations):
            perm = self.permutation_indices(legal, source, number)
            control = geometry.gather(2, perm[..., None].expand_as(geometry))
            changes.append(self.changed_control(geometry, control, legal))
            versions.append(encoded.gather(2, perm[..., None].expand_as(encoded)))
        b, count, refs, dim = encoded.shape
        variants = len(versions)
        expanded_target = target[:, :, None].expand(-1, -1, variants, -1).reshape(b, count*variants, dim)
        expanded_ref = reference[:, :, None].expand(-1, -1, variants, -1, -1).reshape(b, count*variants, refs, dim)
        expanded_legal = legal[:, :, None].expand(-1, -1, variants, -1).reshape(b, count*variants, refs)
        positions = torch.stack(versions, 2).reshape(b, count*variants, refs, dim)
        inputs = (expanded_target, expanded_ref, positions, text, padding, sentence, expanded_legal)
        reader = self._score_local if reader is None else reader
        if self.training and self.checkpoint_chunks:
            support, attention, extra = checkpoint(reader, *inputs, use_reentrant=False)
        else:
            support, attention, extra = reader(*inputs)
        support = support.reshape(b, count, variants)
        attention = attention.reshape(b, count, variants, *attention.shape[2:])
        extra = extra.reshape(b, count, variants, *extra.shape[2:])
        return support, attention, extra, torch.stack(changes, -1)

    def forward(self, queries, boxes, classes, text, text_mask, img_metas, crs,
                reference_queries=None, reference_boxes=None, reference_classes=None, source_indices=None):
        if reference_queries is None or reference_boxes is None or reference_classes is None:
            raise ValueError("v9 requires the explicit original pre-BCEM decoder reference pool")
        if queries.shape[1] == 0 or reference_queries.shape[1] == 0 or text.shape[1] == 0:
            raise ValueError("v9 requires nonempty candidate/reference/text tensor axes")
        # This optional switch detaches upstream inputs, NOT the shared CRS.
        # Default joint mode passes gradients through all feature paths.
        if self.detach_inputs:
            queries, reference_queries, text = queries.detach(), reference_queries.detach(), text.detach()
        xyxy, valid = self.clipped_boxes(boxes, img_metas)
        valid &= torch.isfinite(queries).all(-1)
        groups = self.cluster(queries, valid)
        b, n, _ = queries.shape
        source = (torch.arange(n, device=queries.device)[None].expand(b, -1)
                  if source_indices is None else source_indices)
        ref_xyxy, ref_valid = self.clipped_boxes(reference_boxes, img_metas)
        ref_valid &= torch.isfinite(reference_queries).all(-1)
        indices, ref_keep, ref_boxes, confidence = self.select_references(ref_xyxy, reference_classes, ref_valid)
        reference = self.reference_projection(torch.nan_to_num(reference_queries.gather(
            1, indices[..., None].expand(-1, -1, reference_queries.shape[-1])), nan=0, posinf=0, neginf=0))
        target = self.target_projection(torch.nan_to_num(queries, nan=0, posinf=0, neginf=0))
        # All-padding samples get a finite zero fallback, but no binding effect.
        padding = text_mask.bool().clone()
        text_valid = (~padding).any(-1) & torch.isfinite(text).all(-1).all(-1)
        padding[:, 0] &= text_valid
        safe_text = torch.nan_to_num(text, nan=0, posinf=0, neginf=0).masked_fill(~text_valid[:, None, None], 0)
        t = self.text_projection(safe_text).masked_fill(~text_valid[:, None, None], 0)
        sentence = t.masked_fill(text_mask.bool()[..., None], 0).sum(1)/(~text_mask.bool()).sum(1).clamp(min=1)[:, None]
        aspect = queries.new_tensor([[m['img_shape'][1]/min(m['img_shape'][:2]),
                                     m['img_shape'][0]/min(m['img_shape'][:2])] for m in img_metas])
        factual, controls, changed, local_indices, local_valid, attentions = [], [], [], [], [], []
        dim = reference.shape[-1]
        for start in range(0, n, self.chunk_size):
            stop = min(n, start+self.chunk_size)
            legal = ref_keep[:, None] & valid[:, start:stop, None] & text_valid[:, None, None]
            legal &= source[:, start:stop, None] != indices[:, None]
            ids, keep, _ = self.select_local_references(xyxy[:, start:stop], ref_boxes, legal, aspect)
            ref = reference[:, None].expand(-1, stop-start, -1, -1).gather(
                2, ids[..., None].expand(-1, -1, -1, dim))
            geo = self.encode_geometry(xyxy[:, start:stop], ref_boxes, aspect).gather(
                2, ids[..., None].expand(-1, -1, -1, self.geometry_dim))
            scores, attention, _, changes = self._score_interventions(
                target[:, start:stop], ref, geo, t, padding, sentence, keep, source[:, start:stop])
            factual.append(scores[..., 0]); controls.append(scores[..., 1:])
            attentions.append(attention[:, :, 0]); changed.append(changes)
            local_indices.append(indices[:, None].expand(-1, stop-start, -1).gather(2, ids).masked_fill(~keep, -1))
            local_valid.append(keep)
        actual, counter, control_valid = torch.cat(factual, 1), torch.cat(controls, 1), torch.cat(changed, 1)
        eligible = control_valid.any(-1) & valid & text_valid[:, None]
        counter_mean = counter.masked_fill(~control_valid, 0).sum(-1)/control_valid.sum(-1).clamp(min=1)
        binding = (actual-counter_mean).masked_fill(~eligible, 0)
        centered, effective = self.center_binding(binding, groups, eligible)
        scale = 1+centered.tanh() if self.rescale_queries else torch.ones_like(centered)
        enhanced = torch.nan_to_num(queries, nan=0, posinf=0, neginf=0)*scale[..., None]
        offset = self.crs_gamma*centered[..., None] if self.calibrate_crs else None
        crs_details = {} if self.capture_diagnostics else None
        # Preserve original valid-text mask dtype/values for baseline parity.
        safe_mask = text_mask.clone()
        safe_mask[:, 0] = torch.where(text_valid, safe_mask[:, 0], torch.zeros_like(safe_mask[:, 0]))
        scores, attention, logits = crs(enhanced, safe_text, safe_mask, return_logits=True,
                                       binding_offset=offset, binding_diagnostics=crs_details)
        output = dict(scores=scores, attention=attention, final_logits=logits, boxes=xyxy,
                      valid=valid, groups=groups, eligible=eligible, effective=effective,
                      raw_binding=binding, centered_binding=centered, query_scale=scale,
                      selected_support=actual, selected_controls=counter, control_valid=control_valid,
                      reference_indices=indices, reference_valid=ref_keep,
                      local_reference_indices=torch.cat(local_indices, 1),
                      local_reference_valid=torch.cat(local_valid, 1),
                      selected_attention=torch.cat(attentions, 1))
        if self.capture_diagnostics:
            output['diagnostics'] = {k: v.detach().cpu() for k, v in output.items() if torch.is_tensor(v)}
            output['diagnostics'].update(reference_boxes=ref_boxes.detach().cpu(),
                                         reference_confidence=confidence.detach().cpu(),
                                         crs_gamma=self.crs_gamma.detach().cpu(), **crs_details)
        return output

    def loss(self, output, targets, img_metas, refer_labels):
        """Auxiliary binding ranking ONLY; REFHead keeps its original BCE."""
        drop = output['raw_binding'].float()
        labels = refer_labels.detach().to(drop)
        zero = sum(p.sum()*0 for p in self.parameters())+torch.nan_to_num(drop).sum()*0
        terms, pairs = [], 0
        wins, gap = drop.new_zeros(()), drop.new_zeros(())
        diagnostic_pairs = []
        if self.binding_loss_weight:
            for bi, meta in enumerate(img_metas):
                referred = meta['refer_target_index']
                if not len(referred):
                    continue
                h, w = meta['img_shape'][:2]
                gt = targets[bi].detach().reshape(-1, 4)[referred[0]].to(drop)/drop.new_tensor([w,h,w,h])
                iou = pairwise_iou(output['boxes'][bi].detach(), gt[None]).squeeze(-1)
                eligible = output['valid'][bi] & output['eligible'][bi]
                positive = ((labels[bi] > 0) & (iou >= .5) & eligible).nonzero(as_tuple=True)[0]
                per_positive = []
                for pos in positive:
                    negative = ((labels[bi] == 0) & (iou == 0) & eligible
                                & (output['groups'][bi] == output['groups'][bi, pos])).nonzero(as_tuple=True)[0]
                    order = output['final_logits'][bi, negative, 0].detach().argsort(descending=True, stable=True)
                    negative = negative[order[:self.negative_topk]]
                    if not len(negative):
                        continue
                    advantage = drop[bi, pos]-drop[bi, negative]
                    per_positive.append(F.softplus(-advantage).mean())
                    pairs += len(negative)
                    wins += (advantage.detach() > 0).float().sum()+.5*(advantage.detach() == 0).float().sum()
                    gap += advantage.detach().sum()
                    if self.capture_diagnostics:
                        diagnostic_pairs.append(dict(sample=bi, positive=int(pos), negative=negative.detach().cpu()))
                if per_positive:
                    terms.append(torch.stack(per_positive).mean())
        counts = torch.stack((drop.new_tensor(len(terms)), drop.new_tensor(pairs), wins, gap))
        world = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world = torch.distributed.get_world_size()
            torch.distributed.all_reduce(counts)
        summed = torch.stack(terms).sum() if terms else zero
        losses = dict(loss_birs_binding=self.binding_loss_weight*(summed*world/counts[0].clamp(min=1)+zero))
        metrics = dict(supervised_samples=counts[0], binding_samples=counts[0], binding_pairs=counts[1],
                       binding_win_rate=counts[2]/counts[1].clamp(min=1), binding_gap=counts[3]/counts[1].clamp(min=1),
                       eligible=output['eligible'].float().mean(), effective=output['effective'].float().mean(),
                       binding_abs=drop.detach().abs().mean(), centered_abs=output['centered_binding'].detach().abs().mean(),
                       query_scale=output['query_scale'].detach().mean(), crs_gamma=self.crs_gamma.detach(),
                       reference_count=output['local_reference_valid'].float().sum(-1).mean())
        if self.capture_diagnostics and 'diagnostics' in output:
            output['diagnostics'].update(binding_pairs=diagnostic_pairs, refer_labels=labels.detach().cpu())
        return losses, metrics
