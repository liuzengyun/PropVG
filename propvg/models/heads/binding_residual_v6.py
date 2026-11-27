"""BIRS v6: independently supervised binding probabilities, parameter-free fusion.

Retrieval and interventions are exactly v5's. Only loss() reads the referring GT.
The auxiliary pass shares all BIRS weights but detaches upstream features/logits.
"""
import hashlib
import json
import math

import torch
from torch.nn import functional as F

from .binding_residual import pairwise_iou
from .binding_residual_v5 import LocalBindingResidualScoring


class ProbabilityBindingResidualScoring(LocalBindingResidualScoring):
    def __init__(self, version="v6", independent_loss_weight=0.1,
                 ranking_loss_weight=0.1, ranking_negative_topk=8, **kwargs):
        if version != "v6":
            raise ValueError("ProbabilityBindingResidualScoring requires version='v6'")
        for name, value in (("independent_loss_weight", independent_loss_weight),
                            ("ranking_loss_weight", ranking_loss_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(name + " must be finite and nonnegative")
        if (isinstance(ranking_negative_topk, bool) or int(ranking_negative_topk) != ranking_negative_topk
                or ranking_negative_topk < 1):
            raise ValueError("ranking_negative_topk must be a positive integer")
        if "initial_strength" in kwargs or "max_strength" in kwargs:
            raise ValueError("BIRS v6 has no learnable strength; remove initial_strength/max_strength")
        super().__init__(version="v5", **kwargs)
        del self.strength_logit
        self.version = "v6"
        self.independent_loss_weight = float(independent_loss_weight)
        self.ranking_loss_weight = float(ranking_loss_weight)
        self.ranking_negative_topk = int(ranking_negative_topk)
        policy = dict(parent_signature=self.policy_signature.tolist(), version="v6",
                      fusion="equal_probability_mean_valid_interventions_v1",
                      auxiliary="shared_scorer_detached_inputs_v1",
                      independent_loss_weight=self.independent_loss_weight,
                      ranking_loss_weight=self.ranking_loss_weight,
                      ranking_negative_topk=self.ranking_negative_topk,
                      ranking="iou_gt_0.5_vs_exact_zero_softplus_zero_margin_v1")
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.policy_signature.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        self.schema_version.fill_(8)

    def _fuse_binding(self, logits, scores, evidence, eligible, selected):
        # Work in float32 under AMP. Compute logit(mean(sigmoid(z),sigmoid(d)))
        # using log probabilities, avoiding clamping saturated probabilities.
        base = logits.squeeze(-1).float()
        binding = base.new_zeros(base.shape).scatter(1, selected, evidence.float())
        mask = torch.zeros_like(base, dtype=torch.bool).scatter(1, selected, eligible)
        if not self.training and int(self.trained_steps) == 0:
            mask = torch.zeros_like(mask)
        log_p = torch.logaddexp(F.logsigmoid(base), F.logsigmoid(binding))-math.log(2)
        log_not_p = torch.logaddexp(F.logsigmoid(-base), F.logsigmoid(-binding))-math.log(2)
        final = torch.where(mask, log_p-log_not_p, base)
        probability = torch.where(mask, (scores.squeeze(-1).float()+binding.sigmoid())/2,
                                  scores.squeeze(-1).float())
        # "delta" remains an additive logit correction for existing audit tools.
        # Fixed placeholder consumed by inherited diagnostics, NOT a fusion beta.
        # v6 removes the strength parameter and the corresponding training metric.
        return base.new_tensor(1.), final-base, final, probability

    def forward(self, queries, boxes, classes, text, text_mask, scores, logits, img_metas,
                reference_queries=None, reference_boxes=None, reference_classes=None, source_indices=None):
        refs = dict(reference_queries=reference_queries, reference_boxes=reference_boxes,
                    reference_classes=reference_classes, source_indices=source_indices)
        output = super().forward(queries, boxes, classes, text, text_mask, scores, logits, img_metas, **refs)
        output['birs_logits'] = output['raw_binding'][..., None]
        output['birs_probabilities'] = output['birs_logits'].sigmoid()
        output['birs_probability_mask'] = output['eligible'] & output['candidate_mask'] & output['valid']
        if self.training and torch.is_grad_enabled() and (self.independent_loss_weight or self.ranking_loss_weight):
            detach = lambda value: value.detach() if torch.is_tensor(value) else value
            # No backbone/decoder pass, and no extra parameters. All retrieval,
            # masks and cyclic controls are deterministic and GT-free.
            auxiliary = super().forward(
                queries.detach(), boxes.detach(), classes.detach(), text.detach(), text_mask,
                scores.detach(), logits.detach(), img_metas, **{key: detach(value) for key, value in refs.items()})
            if not (torch.equal(output['target_indices'], auxiliary['target_indices'])
                    and torch.equal(output['local_reference_indices'], auxiliary['local_reference_indices'])):
                raise RuntimeError("BIRS v6 auxiliary pass changed candidate/reference selection")
            output['auxiliary_birs_logits'] = auxiliary['raw_binding']
            output['auxiliary_final_logits'] = auxiliary['final_logits'].squeeze(-1)
        if self.capture_diagnostics:
            for key in ('birs_logits', 'birs_probabilities', 'birs_probability_mask'):
                output['diagnostics'][key] = output[key].detach().cpu()
        return output

    def loss(self, output, targets, img_metas, refer_labels):
        # Keeps original full-valid-candidate CRS BCE and final BCE, including
        # their upstream gradients, weight conventions and distributed reduction.
        losses, metrics = super().loss(output, targets, img_metas, refer_labels)
        metrics.pop('strength', None)  # No learned beta exists in v6.
        independent = output.get('auxiliary_birs_logits')
        ranked = output.get('auxiliary_final_logits')
        if independent is None:
            if self.training and torch.is_grad_enabled() and (self.independent_loss_weight or self.ranking_loss_weight):
                raise RuntimeError("BIRS v6 auxiliary losses require the detached-input training forward")
            independent = output['raw_binding']
            ranked = output['final_logits'].squeeze(-1)
        independent, ranked = independent.float(), ranked.float()
        labels = refer_labels.detach().to(independent)
        eligible = output['birs_probability_mask']
        zero = sum(p.sum()*0 for p in self.parameters()) + independent.sum()*0
        independent_terms, ranking_terms = [], []
        independent_count = independent.new_zeros(())
        ranking_count = independent.new_zeros(())
        pairs = independent.new_zeros(())
        for bi, meta in enumerate(img_metas):
            indices = meta['refer_target_index']
            if not len(indices):
                continue
            # Same Hungarian referring labels as CRS, not teacher or reference GT.
            mask = eligible[bi]
            if bool(((labels[bi] > 0) & mask).any()):
                independent_terms.append(F.binary_cross_entropy_with_logits(independent[bi, mask], labels[bi, mask]))
                independent_count += 1
            h, w = meta['img_shape'][:2]
            gt = targets[bi].detach().reshape(-1, 4)[indices[0]].to(independent)/independent.new_tensor([w,h,w,h])
            iou = pairwise_iou(output['boxes'][bi].detach(), gt[None]).squeeze(-1)
            positive = (mask & (iou > .5)).nonzero(as_tuple=True)[0]
            negative = (mask & (iou == 0)).nonzero(as_tuple=True)[0]
            if not len(positive) or not len(negative):
                continue
            base = output['crs_logits'][bi, :, 0].detach()
            negative = negative[base[negative].argsort(descending=True, stable=True)[:self.ranking_negative_topk]]
            # All eligible positives vs high-CRS, zero-overlap hard distractors.
            # No hand-set margin: softplus(negative - positive).
            ranking_terms.append(F.softplus(ranked[bi, negative][None]-ranked[bi, positive][:, None]).mean())
            ranking_count += 1
            pairs += len(positive)*len(negative)
        # Parent metrics are local batch fractions. Recover integer counts and
        # include them in the existing global reduction (no extra collective).
        batch_samples = independent.new_tensor(len(output['before_orders']))
        corrected_count = (metrics['corrected']*batch_samples).round()
        harmed_count = (metrics['harmed']*batch_samples).round()
        counts = torch.stack((independent_count, ranking_count, pairs,
                              corrected_count, harmed_count, batch_samples))
        world = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world = torch.distributed.get_world_size()
            torch.distributed.all_reduce(counts)
        reduce = lambda terms, count: ((torch.stack(terms).sum() if terms else zero)*world/count.clamp(min=1)+zero)
        losses['loss_birs_independent'] = self.independent_loss_weight*reduce(independent_terms, counts[0])
        losses['loss_birs_rank'] = self.ranking_loss_weight*reduce(ranking_terms, counts[1])
        metrics.update(independent_samples=counts[0], ranking_samples=counts[1], ranking_pairs=counts[2])
        metrics.update(corrected_count=counts[3], harmed_count=counts[4], batch_samples=counts[5])
        return losses, metrics
