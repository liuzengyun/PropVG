"""V5 retrieval/controls with reference-only scoring and V1 binding ranking.

Target appearance remains available for detached shortlist selection, never
for support scoring. Existing v1-v6 modules and checkpoint signatures stay put.
"""
import hashlib
import json
import math

import torch
from torch import nn
from torch.nn import functional as F

from .binding_residual import pairwise_iou
from .binding_residual_v5 import LocalBindingResidualScoring


class ReferenceOnlyBindingResidualScoring(LocalBindingResidualScoring):
    def __init__(self, version="v7", binding_loss_weight=0.5, negative_topk=8,
                 neighbour_topk=4, reference_confidence_threshold=0.2,
                 use_pair_product=False, allow_null=False, **kwargs):
        if version != "v7":
            raise ValueError("ReferenceOnlyBindingResidualScoring requires version='v7'")
        if (isinstance(binding_loss_weight, bool)
                or not isinstance(binding_loss_weight, (int, float))
                or not math.isfinite(binding_loss_weight) or binding_loss_weight < 0):
            raise ValueError("binding_loss_weight must be finite and non-negative")
        if (isinstance(negative_topk, bool) or not isinstance(negative_topk, int)
                or negative_topk < 1):
            raise ValueError("negative_topk must be a positive integer")
        if use_pair_product is not False or allow_null is not False:
            raise ValueError("v7 removes target appearance: use_pair_product=False, allow_null=False required")
        super().__init__(version="v5", neighbour_topk=neighbour_topk,
                         reference_confidence_threshold=reference_confidence_threshold,
                         use_pair_product=False, allow_null=False, **kwargs)
        self.version = "v7"
        self.binding_loss_weight = float(binding_loss_weight)
        self.negative_topk = negative_topk
        dim = self.text_projection.out_features
        # Parent forward still supplies a target-shaped tensor for chunking;
        # no target projection/target-conditioned null parameters are needed.
        self.target_projection = nn.Identity()
        self.null_logit = nn.Identity()
        self.pair_encoder[0] = nn.Linear(2*dim, dim)
        self.support[0] = nn.Linear(2*dim, dim)
        policy = dict(parent_signature=self.policy_signature.tolist(), version="v7",
                      pair="reference_geometry_only_v1", support="text_mean_pooled_relations_only_v1")
        # Loss-only options are saved in config, not inference compatibility.
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.policy_signature.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        self.schema_version.fill_(16)

    def _encode_local_pair(self, _target, reference, geometry):
        return self.pair_encoder(torch.cat((reference, geometry), -1))

    def _score_local(self, _target, reference, geometry, text, padding, sentence, legal):
        """Exact v5 attention/pooling, except both target-appearance inputs removed."""
        b, k, h, d = geometry.shape
        tokens = self._encode_local_pair(None, reference, geometry).reshape(b*k, h, d)
        t = text[:, None].expand(-1, k, -1, -1).reshape(b*k, text.shape[1], d)
        mask = padding[:, None].expand(-1, k, -1).reshape(b*k, -1)
        read, _ = self.text_attention(tokens, t, t, key_padding_mask=mask, need_weights=False)
        read = self.read_norm(tokens+read).reshape(b, k, h, d)
        evidence = self.evidence_logit(read).squeeze(-1)
        # Empty-only zero fallback, just as current no-null v5. No learned null.
        null = evidence.new_zeros(b, k, 1)
        attention = self.sparse_weights(torch.cat((evidence, null), -1),
                                       torch.cat((legal, ~legal.any(-1, keepdim=True)), -1))
        pooled = (attention[..., :-1, None]*read).sum(-2)
        sentence = sentence[:, None].expand(-1, k, -1)
        support = self.support(torch.cat((sentence, pooled), -1)).squeeze(-1)
        return support, attention, (attention[..., :-1] > 0).sum(-1)

    def loss(self, output, targets, img_metas, refer_labels):
        # Keeps v5 full-valid CRS BCE and fusion BCE (1 and final_mix).
        losses, metrics = super().loss(output, targets, img_metas, refer_labels)
        drop = output['raw_binding'].float()
        labels = refer_labels.detach().to(drop)
        zero = sum(p.sum()*0 for p in self.parameters())+torch.nan_to_num(drop).sum()*0
        terms, pair_count, wins, gap_sum = [], 0, drop.new_zeros(()), drop.new_zeros(())
        diagnostic_pairs = []
        if self.binding_loss_weight:
            for bi, meta in enumerate(img_metas):
                referred = meta['refer_target_index']
                if not len(referred):
                    continue
                h, w = meta['img_shape'][:2]
                gt = targets[bi].detach().reshape(-1, 4)[referred[0]].to(drop)
                gt = gt/drop.new_tensor([w, h, w, h])
                iou = pairwise_iou(output['boxes'][bi].detach(), gt[None]).squeeze(-1)
                eligible = output['valid'][bi] & output['candidate_mask'][bi] & output['eligible'][bi]
                positive = ((labels[bi] > 0) & (iou >= .5) & eligible).nonzero(as_tuple=True)[0]
                per_positive = []
                for pos in positive:
                    negative = ((labels[bi] == 0) & (iou == 0) & eligible
                                & (output['groups'][bi] == output['groups'][bi, pos])).nonzero(as_tuple=True)[0]
                    order = output['base_scores'][bi, negative].detach().argsort(descending=True, stable=True)
                    negative = negative[order[:self.negative_topk]]
                    if not len(negative):
                        continue
                    advantage = drop[bi, pos]-drop[bi, negative]
                    per_positive.append(F.softplus(-advantage).mean())
                    pair_count += len(negative)
                    wins += (advantage.detach() > 0).float().sum()+.5*(advantage.detach() == 0).float().sum()
                    gap_sum += advantage.detach().sum()
                    if self.capture_diagnostics:
                        diagnostic_pairs.append(dict(sample=bi, positive=int(pos), negative=negative.detach().cpu()))
                if per_positive:
                    terms.append(torch.stack(per_positive).mean())
        batch = drop.new_tensor(len(img_metas))
        counts = torch.stack((drop.new_tensor(len(terms)), drop.new_tensor(pair_count), wins, gap_sum,
                              (metrics['corrected'].detach()*batch).round(),
                              (metrics['harmed'].detach()*batch).round(), batch))
        world = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world = torch.distributed.get_world_size()
            torch.distributed.all_reduce(counts)
        summed = torch.stack(terms).sum() if terms else zero
        losses['loss_birs_binding'] = self.binding_loss_weight*(summed*world/counts[0].clamp(min=1)+zero)
        metrics.update(binding_samples=counts[0], binding_pairs=counts[1],
                       binding_win_rate=counts[2]/counts[1].clamp(min=1),
                       binding_gap=counts[3]/counts[1].clamp(min=1),
                       corrected_count=counts[4], harmed_count=counts[5], batch_samples=counts[6])
        if self.capture_diagnostics and 'diagnostics' in output:
            output['diagnostics'].update(binding_pairs=diagnostic_pairs, refer_labels=labels.detach().cpu())
        return losses, metrics
