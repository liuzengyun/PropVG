"""V10: inject factual relational content before the single shared CRS pass.

V9 retrieval, grouping, controls and auxiliary objective are reused unchanged.
Counterfactual drops gate a *vector residual*, never signed query rescaling.
"""
import hashlib
import json

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .binding_residual_v9 import CounterfactualCRSScoring


class RelationalResidualCRSScoring(CounterfactualCRSScoring):
    def __init__(self, version="v10", use_cf_gate=True, **kwargs):
        if version != "v10":
            raise ValueError("RelationalResidualCRSScoring requires version='v10'")
        if not isinstance(use_cf_gate, bool):
            raise ValueError("v10 use_cf_gate must be bool")
        if "rescale_queries" in kwargs:
            raise ValueError("v10 replaces query rescaling; remove rescale_queries from its config")
        super().__init__(version="v9", rescale_queries=False, **kwargs)
        self.version, self.use_cf_gate = "v10", use_cf_gate
        dim = self.text_projection.out_features
        self.relation_norm = nn.LayerNorm(dim)
        self.relation_projection = nn.Linear(dim, self.target_projection.in_features, bias=False)
        # sigmoid(drop)=.5 initially, so this projection CAN learn from BCE on
        # step one, even when binding_loss_weight=0. Do not zero both factors.
        nn.init.zeros_(self.relation_projection.weight)
        policy = dict(parent_signature=self.policy_signature.tolist(), version="v10",
                      content="factual_sparse_relation_pool_only_v1",
                      injection="query_plus_masked_sigmoid_drop_linear_ln_pool_v1",
                      use_cf_gate=use_cf_gate, fallback="no_effective_counterfactual_no_injection")
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.policy_signature.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        self.schema_version.fill_(19)

    def _read_local(self, target, reference, geometry, text, padding, sentence, legal):
        """Same V9 support scorer, additionally return its factual pooled vector."""
        b, k, h, dim = geometry.shape
        expanded_target = target[:, :, None].expand(-1, -1, h, -1)
        pair = self._encode_local_pair(expanded_target, reference, geometry)
        tokens = pair.reshape(b*k, h, dim)
        t = text[:, None].expand(-1, k, -1, -1).reshape(b*k, text.shape[1], dim)
        mask = padding[:, None].expand(-1, k, -1).reshape(b*k, -1)
        read, _ = self.text_attention(tokens, t, t, key_padding_mask=mask, need_weights=False)
        read = self.read_norm(tokens+read).reshape(b, k, h, dim)
        evidence = self.evidence_logit(read).squeeze(-1)
        fallback = evidence.new_zeros(b, k, 1)
        attention = self.sparse_weights(torch.cat((evidence, fallback), -1),
                                       torch.cat((legal, ~legal.any(-1, keepdim=True)), -1))
        pooled = (attention[..., :-1, None]*read).sum(-2)
        sentence = sentence[:, None].expand(-1, k, -1)
        support = self.support(torch.cat((target, sentence, pooled), -1)).squeeze(-1)
        return support, attention, pooled

    def _inject_relations(self, queries, pooled, centered, effective):
        # No learned negative gate: lower binding reduces injection; it never
        # reverses a factual relation vector. The vector itself can be signed.
        gate = centered.sigmoid() if self.use_cf_gate else torch.full_like(centered, .5)
        gate = gate.masked_fill(~effective, 0)
        projected = self.relation_projection(self.relation_norm(pooled))
        residual = projected*gate[..., None]
        safe_queries = torch.nan_to_num(queries, nan=0, posinf=0, neginf=0)
        return safe_queries+residual, residual, gate

    def forward(self, queries, boxes, classes, text, text_mask, img_metas, crs,
                reference_queries=None, reference_boxes=None, reference_classes=None, source_indices=None):
        if reference_queries is None or reference_boxes is None or reference_classes is None:
            raise ValueError("v10 requires the explicit original pre-BCEM decoder reference pool")
        if queries.shape[1] == 0 or reference_queries.shape[1] == 0 or text.shape[1] == 0:
            raise ValueError("v10 requires nonempty candidate/reference/text tensor axes")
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
        padding = text_mask.bool().clone()
        text_valid = (~padding).any(-1) & torch.isfinite(text).all(-1).all(-1)
        padding[:, 0] &= text_valid
        safe_text = torch.nan_to_num(text, nan=0, posinf=0, neginf=0).masked_fill(~text_valid[:, None, None], 0)
        t = self.text_projection(safe_text).masked_fill(~text_valid[:, None, None], 0)
        sentence = t.masked_fill(text_mask.bool()[..., None], 0).sum(1)/(~text_mask.bool()).sum(1).clamp(min=1)[:, None]
        aspect = queries.new_tensor([[m['img_shape'][1]/min(m['img_shape'][:2]),
                                     m['img_shape'][0]/min(m['img_shape'][:2])] for m in img_metas])
        factual, controls, changed, pools, attentions, local_indices, local_valid = [], [], [], [], [], [], []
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
            scores, changes = [], []
            for number in range(self.permutations+1):
                positions = geo
                if number:
                    perm = self.permutation_indices(keep, source[:, start:stop], number-1)
                    positions = geo.gather(2, perm[..., None].expand_as(geo))
                    changes.append(self.changed_control(geo, positions, keep))
                inputs = (target[:, start:stop], ref, self.geometry_projection(positions), t, padding, sentence, keep)
                if self.training and self.checkpoint_chunks:
                    score, attention, pooled = checkpoint(self._read_local, *inputs, use_reentrant=False)
                else:
                    score, attention, pooled = self._read_local(*inputs)
                scores.append(score)
                if number == 0:
                    pools.append(pooled); attentions.append(attention)
            factual.append(scores[0]); controls.append(torch.stack(scores[1:], -1))
            changed.append(torch.stack(changes, -1))
            local_indices.append(indices[:, None].expand(-1, stop-start, -1).gather(2, ids).masked_fill(~keep, -1))
            local_valid.append(keep)
        actual, counter, control_valid = torch.cat(factual, 1), torch.cat(controls, 1), torch.cat(changed, 1)
        eligible = control_valid.any(-1) & valid & text_valid[:, None]
        counter_mean = counter.masked_fill(~control_valid, 0).sum(-1)/control_valid.sum(-1).clamp(min=1)
        binding = (actual-counter_mean).masked_fill(~eligible, 0)
        centered, effective = self.center_binding(binding, groups, eligible)
        relation_features = torch.cat(pools, 1)
        enhanced, residual, gate = self._inject_relations(queries, relation_features, centered, effective)
        offset = self.crs_gamma*centered[..., None] if self.calibrate_crs else None
        crs_details = {} if self.capture_diagnostics else None
        safe_mask = text_mask.clone()
        safe_mask[:, 0] = torch.where(text_valid, safe_mask[:, 0], torch.zeros_like(safe_mask[:, 0]))
        scores, attention, logits = crs(enhanced, safe_text, safe_mask, return_logits=True,
                                       binding_offset=offset, binding_diagnostics=crs_details)
        output = dict(scores=scores, attention=attention, final_logits=logits, boxes=xyxy,
                      valid=valid, groups=groups, eligible=eligible, effective=effective,
                      raw_binding=binding, centered_binding=centered, relation_features=relation_features,
                      relation_residual=residual, relation_gate=gate,
                      query_norm=torch.nan_to_num(queries, nan=0, posinf=0, neginf=0).float().norm(dim=-1),
                      selected_support=actual, selected_controls=counter, control_valid=control_valid,
                      reference_indices=indices, reference_valid=ref_keep,
                      local_reference_indices=torch.cat(local_indices, 1),
                      local_reference_valid=torch.cat(local_valid, 1),
                      selected_attention=torch.cat(attentions, 1))
        if self.capture_diagnostics:
            output['diagnostics'] = {k: v.detach().cpu() for k, v in output.items() if torch.is_tensor(v)}
            output['diagnostics'].update(reference_boxes=ref_boxes.detach().cpu(),
                                         reference_confidence=confidence.detach().cpu(),
                                         enhanced_queries=enhanced.detach().cpu(),
                                         crs_gamma=self.crs_gamma.detach().cpu(), **crs_details)
        return output

    def loss(self, output, targets, img_metas, refer_labels):
        # Reuse V9's exact ranking objective/DDP normalization. Its historical
        # scale metric is not meaningful for vector injection and is removed.
        losses, metrics = super().loss(dict(output, query_scale=torch.ones_like(output['raw_binding'])),
                                       targets, img_metas, refer_labels)
        metrics.pop('query_scale')
        valid = output['effective'].detach()
        count = valid.float().sum().clamp(min=1)
        residual_norm = output['relation_residual'].detach().float().norm(dim=-1)
        ratio = residual_norm/output['query_norm'].detach().clamp(min=1e-6)
        metrics.update(relation_gate=(output['relation_gate'].detach()*valid).sum()/count,
                       relation_residual_norm=(residual_norm*valid).sum()/count,
                       relation_residual_ratio=(ratio*valid).sum()/count)
        return losses, metrics
