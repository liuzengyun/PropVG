"""BIRS v6: isolated factual grounding, auxiliary interventions, learned fusion.

Archived difference/no-fusion policies retain their state and forward behavior.
Only loss() reads GT; retrieval and interventions remain v5's.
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
                 ranking_loss_weight=0.1, ranking_negative_topk=8,
                 supervision_mode="legacy", start_after_epoch=0,
                 separate_gradient_clip=False, isolate_upstream=False,
                 scoring_objective="difference", ranking_mode="crs",
                 factual_loss_weight=1.0, cf_aux_loss_weight=0.1,
                 enable_factual_fusion=False, fusion_loss_weight=1.0,
                 fusion_initial_probability=0.05, fusion_gate_mode='scalar',
                 gate_loss_weight=0.1, reference_confidence_threshold=None,
                 use_pair_product=True, **kwargs):
        if not isinstance(use_pair_product,bool):
            raise ValueError('use_pair_product must be a bool')
        if reference_confidence_threshold is not None:
            if (isinstance(reference_confidence_threshold,bool)
                    or not math.isfinite(reference_confidence_threshold)
                    or not 0 <= reference_confidence_threshold <= 1):
                raise ValueError('reference_confidence_threshold must be None or a finite value in [0,1]')
        if fusion_gate_mode not in ('scalar', 'candidate'):
            raise ValueError('fusion_gate_mode must be scalar or candidate')
        if fusion_gate_mode == 'candidate' and not enable_factual_fusion:
            raise ValueError('candidate gate requires enable_factual_fusion=True')
        if not math.isfinite(gate_loss_weight) or gate_loss_weight < 0:
            raise ValueError('gate_loss_weight must be finite and nonnegative')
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
        if scoring_objective not in ('difference', 'factual'):
            raise ValueError("scoring_objective must be 'difference' or 'factual'")
        if ranking_mode not in ('crs', 'factual', 'fusion'):
            raise ValueError("ranking_mode must be 'crs', 'factual' or 'fusion'")
        if not isinstance(enable_factual_fusion, bool):
            raise ValueError('enable_factual_fusion must be a bool')
        if enable_factual_fusion and scoring_objective != 'factual':
            raise ValueError('learnable factual fusion requires factual scoring')
        if ranking_mode == 'fusion' and not enable_factual_fusion:
            raise ValueError('ranking_mode=fusion requires enable_factual_fusion=True')
        if not math.isfinite(fusion_initial_probability) or not 0 < fusion_initial_probability < 1:
            raise ValueError('fusion_initial_probability must be strictly between 0 and 1')
        for name, value in (('factual_loss_weight', factual_loss_weight), ('cf_aux_loss_weight', cf_aux_loss_weight),
                            ('fusion_loss_weight', fusion_loss_weight)):
            if not math.isfinite(value) or value < 0:
                raise ValueError(name + ' must be finite and nonnegative')
        if supervision_mode not in ("legacy", "iou_balanced", "iou"):
            raise ValueError("supervision_mode must be 'legacy', 'iou_balanced' or 'iou'")
        if scoring_objective == 'factual' and supervision_mode != 'iou':
            raise ValueError("factual scoring requires supervision_mode='iou'")
        if scoring_objective != 'factual' and supervision_mode == 'iou':
            raise ValueError("supervision_mode='iou' is reserved for factual scoring")
        if isinstance(start_after_epoch, bool) or not isinstance(start_after_epoch, int) or start_after_epoch < 0:
            raise ValueError("start_after_epoch must be a nonnegative integer (20 means first active epoch is 21)")
        if not isinstance(separate_gradient_clip, bool):
            raise ValueError("separate_gradient_clip must be a bool")
        if not isinstance(isolate_upstream, bool):
            raise ValueError("isolate_upstream must be a bool")
        if scoring_objective == 'factual':
            isolate_upstream = True
            independent_loss_weight = ranking_loss_weight = 0.0
        # The new isolated policy cannot be undone by a stale detach=False or
        # clipping setting. Absent policy retains archived v6 checkpoints.
        if isolate_upstream:
            kwargs['detach_inputs'] = True
            separate_gradient_clip = True
        super().__init__(version="v5", **kwargs)
        del self.strength_logit
        self.version = "v6"
        self.independent_loss_weight = float(independent_loss_weight)
        self.ranking_loss_weight = float(ranking_loss_weight)
        self.ranking_negative_topk = int(ranking_negative_topk)
        self.supervision_mode = supervision_mode
        self.start_after_epoch = start_after_epoch
        self.separate_gradient_clip = separate_gradient_clip
        self.isolate_upstream = isolate_upstream
        self.scoring_objective, self.ranking_mode = scoring_objective, ranking_mode
        self.factual_loss_weight, self.cf_aux_loss_weight = float(factual_loss_weight), float(cf_aux_loss_weight)
        self.enable_factual_fusion = enable_factual_fusion
        self.fusion_loss_weight = float(fusion_loss_weight)
        self.fusion_gate_mode = fusion_gate_mode
        self.gate_loss_weight = float(gate_loss_weight)
        # None preserves every archived v6 policy and reference mask exactly.
        self.reference_confidence_threshold = reference_confidence_threshold
        self.use_pair_product = use_pair_product
        if not use_pair_product:
            dim = self.pair_encoder[0].out_features
            self.pair_encoder[0] = torch.nn.Linear(3*dim,dim)
        if enable_factual_fusion and fusion_gate_mode == 'candidate':
            self.fusion_gate = torch.nn.Sequential(torch.nn.Linear(3,16), torch.nn.GELU(), torch.nn.Linear(16,1))
            torch.nn.init.zeros_(self.fusion_gate[-1].weight)
            torch.nn.init.constant_(self.fusion_gate[-1].bias, math.log(fusion_initial_probability/(1-fusion_initial_probability)))
        elif enable_factual_fusion:
            self.fusion_logit = torch.nn.Parameter(torch.tensor(math.log(fusion_initial_probability/(1-fusion_initial_probability))))
        if start_after_epoch:
            self.register_buffer("training_epoch", torch.tensor(-1, dtype=torch.long))
        policy = dict(parent_signature=self.policy_signature.tolist(), version="v6",
                      fusion="equal_probability_mean_valid_interventions_v1",
                      auxiliary="shared_scorer_detached_inputs_v1",
                      independent_loss_weight=self.independent_loss_weight,
                      ranking_loss_weight=self.ranking_loss_weight,
                      ranking_negative_topk=self.ranking_negative_topk,
                      ranking="iou_gt_0.5_vs_exact_zero_softplus_zero_margin_v1")
        # Absent settings preserve the first v6 checkpoint/state/policy exactly.
        corrected = supervision_mode != "legacy" or start_after_epoch or separate_gradient_clip
        if corrected:
            policy.update(supervision_mode=supervision_mode, start_after_epoch=start_after_epoch,
                          separate_gradient_clip=separate_gradient_clip)
        if isolate_upstream:
            policy['isolate_upstream'] = 'all_post_crs_losses_detached_original_crs_bce_v1'
        if scoring_objective == 'factual':
            # Ranking mode is inference-only and may be switched on a trained
            # checkpoint. Supervision/interventions are part of strict policy.
            policy.update(scoring_objective='factual_iou_unbalanced_bce_v1',
                          factual_loss_weight=self.factual_loss_weight, cf_aux_loss_weight=self.cf_aux_loss_weight,
                          cf_aux='relative_drop_softplus_positive_vs_zero_iou_v1',
                          fusion='none_crs_or_factual_ranking')
        if enable_factual_fusion:
            policy.update(fusion='learned_global_probability_mean_factual_v1',
                          fusion_loss_weight=self.fusion_loss_weight,
                          fusion_initial_probability=float(fusion_initial_probability))
            if fusion_gate_mode == 'candidate':
                policy.update(fusion='candidate_probability_gate_A_drop_crs_3_16_1_v1',
                              gate_loss='detached_advantage_weighted_bce_v1',
                              fusion_gradient='scorer_only_gate_detached_v1',
                              gate_loss_weight=self.gate_loss_weight)
        if reference_confidence_threshold is not None:
            policy.update(reference_confidence_threshold=float(reference_confidence_threshold),
                          reference_confidence_rule='strict_gt_after_topk_nms_before_nearest_v1')
        if not use_pair_product:
            policy['pair_encoder']='concat_target_reference_geometry_without_product_v1'
        digest = hashlib.sha256(json.dumps(policy, sort_keys=True).encode()).digest()
        self.policy_signature.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        self.schema_version.fill_(12 if enable_factual_fusion else (11 if scoring_objective == 'factual' else (10 if isolate_upstream else (9 if corrected else 8))))
        if enable_factual_fusion and fusion_gate_mode == 'candidate':
            self.schema_version.fill_(13)
        if not use_pair_product:
            self.schema_version.fill_(14)

    @torch.no_grad()
    def set_training_epoch(self, epoch):
        """The runner passes zero-based epochs. Persist phase for standalone eval."""
        if not self.start_after_epoch:
            return
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Delayed BIRS v6 training requires the zero-based epoch argument")
        self.training_epoch.fill_(epoch)

    @property
    def active(self):
        if not self.start_after_epoch:
            return True
        due = int(self.training_epoch) >= self.start_after_epoch
        return due and (self.training or int(self.trained_steps) > 0)

    def _fuse_binding(self, logits, scores, evidence, eligible, selected):
        if self.scoring_objective == 'factual':
            # Parent collects the scene scores first; no difference probability
            # is ever fused. The factual output is selected after that forward.
            base = logits.squeeze(-1).float()
            return base.new_tensor(1.), torch.zeros_like(base), base, scores.squeeze(-1).float()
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
        if not self.active:
            raise RuntimeError("BIRS v6 is warming up: REFHead must bypass the branch, including Top-N selection")
        # Parent preserves original_logits for the BASE CRS objective only.
        # No newly added loss may reach any tensor supplied by the BASE model.
        if self.isolate_upstream:
            original_logits = logits
            queries, boxes, classes, text = (value.detach() for value in (queries, boxes, classes, text))
            scores, logits = scores.detach(), logits.detach()
            reference_queries, reference_boxes, reference_classes = (
                value.detach() if torch.is_tensor(value) else value
                for value in (reference_queries, reference_boxes, reference_classes))
        refs = dict(reference_queries=reference_queries, reference_boxes=reference_boxes,
                    reference_classes=reference_classes, source_indices=source_indices)
        output = super().forward(queries, boxes, classes, text, text_mask, scores, logits, img_metas, **refs)
        if self.isolate_upstream:
            output['crs_logits'] = original_logits
        if self.scoring_objective == 'factual':
            self._prepare_factual_output(output, text_mask)
        output['birs_logits'] = (output['paired'] if self.scoring_objective == 'factual' else output['raw_binding'])[..., None]
        output['birs_probabilities'] = output['birs_logits'].sigmoid()
        output['birs_probability_mask'] = output['eligible'] & output['candidate_mask'] & output['valid']
        if self.isolate_upstream:
            # All inputs already detached: the three added losses can share
            # this deterministic graph instead of evaluating the scorer twice.
            output['auxiliary_birs_logits'] = output['raw_binding']
            output['auxiliary_final_logits'] = output['final_logits'].squeeze(-1)
        if self.training and torch.is_grad_enabled() and (self.independent_loss_weight or self.ranking_loss_weight):
            if not self.isolate_upstream:
                self._legacy_auxiliary_forward(output, queries, boxes, classes, text, text_mask,
                                               scores, logits, img_metas, refs)
        if self.capture_diagnostics:
            if self.scoring_objective == 'factual':
                output['diagnostics'].update({key:value.detach().cpu() for key,value in output.items()
                                              if torch.is_tensor(value)})
            for key in ('birs_logits', 'birs_probabilities', 'birs_probability_mask'):
                output['diagnostics'][key] = output[key].detach().cpu()
        return output

    def _fuse_factual(self, base, factual, eligible, gate_logits=None):
        """Stable logit of (1-alpha)*sigmoid(BASE.detach)+alpha*sigmoid(A)."""
        base, factual = base.detach().float(), factual.float()
        gate_logits = self.fusion_logit if gate_logits is None else gate_logits
        log_a, log_base = F.logsigmoid(gate_logits.float()), F.logsigmoid(-gate_logits.float())
        log_p = torch.logaddexp(log_base+F.logsigmoid(base), log_a+F.logsigmoid(factual))
        log_q = torch.logaddexp(log_base+F.logsigmoid(-base), log_a+F.logsigmoid(-factual))
        return torch.where(eligible,log_p-log_q,base)

    def _prepare_factual_output(self, output, text_mask):
        """Read facts with >=1 reference; controls require >=2. No GT access."""
        selected, keep = output['target_indices'], output['target_valid']
        def scatter(value):
            return value.new_zeros(output['valid'].shape).scatter_add(
                1, selected, value.masked_fill(~keep, 0))
        count = scatter(output['local_reference_valid'].sum(-1))
        text_valid = (~text_mask.bool()).any(-1)[:, None]
        mask = output['valid'] & output['candidate_mask'] & text_valid
        output['eligible'] = mask & (count >= 1)
        output['cf_eligible'] = mask & (count >= 2)
        output['paired'] = scatter(output['selected_support'])
        output['null'] = scatter(output['selected_controls'].mean(-1))
        output['raw_binding'] = torch.where(output['cf_eligible'], output['paired']-output['null'],
                                           torch.zeros_like(output['paired']))
        base = output['crs_logits'].detach().squeeze(-1).float()
        if self.enable_factual_fusion:
            if self.fusion_gate_mode == 'candidate':
                features = torch.stack((output['paired'],output['raw_binding'],base),-1).detach().float()
                gate_logits = self.fusion_gate(features).squeeze(-1)
                output['fusion_gate_logits'] = gate_logits
                output['fusion_gate'] = gate_logits.sigmoid().masked_fill(~output['eligible'],0)
                output['fusion_logits'] = self._fuse_factual(base,output['paired'],output['eligible'],gate_logits)
                output['fusion_training_logits'] = self._fuse_factual(base,output['paired'],output['eligible'],gate_logits.detach())
            else:
                output['fusion_logits'] = self._fuse_factual(base,output['paired'],output['eligible'])
                output['fusion_alpha'] = self.fusion_logit.sigmoid()
        final = base
        active = self.training or int(self.trained_steps) > 0
        if self.ranking_mode == 'factual' and active:
            # Keep the same selected prefix; candidates lacking usable references
            # are not given random factual scores. Whole-image fallback is CRS.
            final = torch.where(output['eligible'], output['paired'].float(), base)
        if self.ranking_mode == 'fusion' and active:
            final = output['fusion_logits']
        output['final_logits'] = final[..., None]
        output['scores'] = final.sigmoid()[..., None]
        output['delta'] = final-base
        if self.ranking_mode == 'crs' or not active:
            output['output_mask'] = output['valid']
        output['after_orders'] = []
        priority = torch.zeros_like(final)
        for bi, before in enumerate(output['before_orders']):
            if self.ranking_mode == 'crs' or not active:
                order = before
            else:
                pool = before[output['candidate_mask'][bi, before]]
                valid_pool = pool[output['eligible'][bi, pool]]
                if self.ranking_mode == 'fusion':
                    order = pool[final[bi,pool].argsort(descending=True,stable=True)]
                elif len(valid_pool):
                    # Do not mix uncalibrated CRS and factual logits. No-reference
                    # candidates follow factual candidates in original CRS order.
                    order = torch.cat((valid_pool[final[bi,valid_pool].argsort(descending=True,stable=True)],
                                       pool[~output['eligible'][bi,pool]]))
                else:
                    order = pool
            output['after_orders'].append(order)
            priority[bi,order] = torch.arange(len(order),0,-1,device=final.device,dtype=final.dtype)
        output['ranking_priority'] = priority[...,None]

    def _factual_loss(self, output, targets, img_metas, refer_labels):
        # Reuse only historical diagnostics. Its CRS/fusion losses are NOT used.
        _, metrics = LocalBindingResidualScoring.loss(self, output, targets, img_metas, refer_labels)
        metrics.pop('strength',None)
        factual, drop = output['paired'].float(), output['raw_binding'].float()
        zero = sum(p.sum()*0 for p in self.parameters()) + factual.sum()*0
        terms, cf_terms, fusion_terms = [], [], []
        gate_terms, gate_weights, gate_correct, gate_positive = [], [], [], []
        candidate_gate = self.enable_factual_fusion and self.fusion_gate_mode == 'candidate'
        pair_count = factual.new_zeros(())
        for bi,meta in enumerate(img_metas):
            indices = meta['refer_target_index']
            if not len(indices):
                continue
            h,w = meta['img_shape'][:2]
            gt = targets[bi].detach().reshape(-1,4)[indices[0]].to(factual)/factual.new_tensor([w,h,w,h])
            iou = pairwise_iou(output['boxes'][bi].detach(),gt[None]).squeeze(-1)
            pos = output['eligible'][bi] & (iou > .5)
            neg = output['eligible'][bi] & (iou == 0)
            if pos.any() and neg.any():
                legal = pos | neg
                # Natural selected-candidate ratio, NOT a 50:50 class-balanced
                # posterior. Still conditional on the retrieved candidate pool.
                terms.append(F.binary_cross_entropy_with_logits(factual[bi,legal],pos[legal].float()))
                if self.enable_factual_fusion:
                    # Same IoU labels/mask as factual BCE; no Hungarian/IoU
                    # disagreement between the two added localization losses.
                    fusion_terms.append(F.binary_cross_entropy_with_logits(
                        output.get('fusion_training_logits',output['fusion_logits'])[bi,legal],pos[legal].float()))
                    if candidate_gate:
                        labels = pos[legal].float()
                        base_error = F.binary_cross_entropy_with_logits(output['crs_logits'][bi,legal,0].detach().float(),labels,reduction='none')
                        fact_error = F.binary_cross_entropy_with_logits(factual[bi,legal].detach(),labels,reduction='none')
                        target = (fact_error < base_error).float()
                        weight = (base_error-fact_error).abs().detach()
                        logits = output['fusion_gate_logits'][bi,legal]
                        gate_terms.append((F.binary_cross_entropy_with_logits(logits,target,reduction='none')*weight).sum())
                        gate_weights.append(weight.sum())
                        gate_correct.append((((logits.detach()>=0)==target.bool()).float()*weight).sum())
                        gate_positive.append((target*weight).sum())
            p = (pos & output['cf_eligible'][bi]).nonzero(as_tuple=True)[0]
            n = (neg & output['cf_eligible'][bi]).nonzero(as_tuple=True)[0]
            if len(p) and len(n):
                crs = output['crs_logits'][bi,:,0].detach()
                n = n[crs[n].argsort(descending=True,stable=True)[:self.ranking_negative_topk]]
                cf_terms.append(F.softplus(drop[bi,n][None]-drop[bi,p][:,None]).mean())
                pair_count += len(p)*len(n)
        batch = factual.new_tensor(len(img_metas))
        counts = torch.stack((factual.new_tensor(len(terms)),factual.new_tensor(len(cf_terms)),pair_count,
                              (metrics['corrected']*batch).round(),(metrics['harmed']*batch).round(),batch))
        world = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world = torch.distributed.get_world_size()
            torch.distributed.all_reduce(counts)
        def mean(items,count):
            return ((torch.stack(items).sum() if items else zero)*world/count.clamp(min=1))+zero
        losses = dict(loss_birs_factual=self.factual_loss_weight*mean(terms,counts[0]),
                      loss_birs_cf=self.cf_aux_loss_weight*mean(cf_terms,counts[1]))
        if self.enable_factual_fusion:
            losses['loss_birs_fusion'] = self.fusion_loss_weight*mean(fusion_terms,counts[0])
            if candidate_gate:
                stats = torch.stack([torch.stack(items).sum() if items else factual.new_zeros(())
                                     for items in (gate_weights,gate_correct,gate_positive)])
                gate_sum = output['fusion_gate'].detach().sum()
                gate_count = output['eligible'].sum().to(factual)
                stats = torch.cat((stats,torch.stack((gate_sum,gate_count))))
                if world > 1:
                    torch.distributed.all_reduce(stats)
                denom = stats[0].clamp(min=torch.finfo(torch.float32).tiny)
                losses['loss_birs_gate'] = self.gate_loss_weight*(
                    (torch.stack(gate_terms).sum() if gate_terms else zero)*world/denom+zero)
                metrics.update(gate_weight_sum=stats[0],gate_accuracy=stats[1]/denom,
                               gate_positive=stats[2]/denom,fusion_alpha=stats[3]/stats[4].clamp(min=1))
            else:
                metrics['fusion_alpha'] = self.fusion_logit.sigmoid().detach()
        metrics.update(factual_samples=counts[0],cf_samples=counts[1],cf_pairs=counts[2],
                       corrected_count=counts[3],harmed_count=counts[4],batch_samples=counts[5])
        return losses,metrics

    def _legacy_auxiliary_forward(self, output, queries, boxes, classes, text, text_mask,
                                  scores, logits, img_metas, refs):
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

    def loss(self, output, targets, img_metas, refer_labels):
        if self.scoring_objective == 'factual':
            return self._factual_loss(output,targets,img_metas,refer_labels)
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
            mask = eligible[bi]
            if self.supervision_mode == "legacy" and bool(((labels[bi] > 0) & mask).any()):
                # Archived first-v6 reproduction only.
                independent_terms.append(F.binary_cross_entropy_with_logits(independent[bi, mask], labels[bi, mask]))
                independent_count += 1
            h, w = meta['img_shape'][:2]
            gt = targets[bi].detach().reshape(-1, 4)[indices[0]].to(independent)/independent.new_tensor([w,h,w,h])
            iou = pairwise_iou(output['boxes'][bi].detach(), gt[None]).squeeze(-1)
            positive = (mask & (iou > .5)).nonzero(as_tuple=True)[0]
            negative = (mask & (iou == 0)).nonzero(as_tuple=True)[0]
            if self.supervision_mode == "iou_balanced" and len(positive) and len(negative):
                # All sufficiently overlapping predictions are positive in BOTH
                # auxiliary objectives. Ambiguous partial overlaps are ignored.
                # Equal group means prevent the many negatives dominating BCE.
                independent_terms.append((F.softplus(-independent[bi, positive]).mean()
                                          + F.softplus(independent[bi, negative]).mean())/2)
                independent_count += 1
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
