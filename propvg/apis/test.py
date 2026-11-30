import itertools
import time
import torch
import numpy

import pycocotools.mask as maskUtils
from propvg.datasets import extract_data
from propvg.evaluations.grefcoco import grec_evaluate_f1_nacc, gres_evaluate
from propvg.evaluations.refzom import refzom_evaluate
from propvg.evaluations.rrefcoco import rrefcoco_evaluate
from propvg.models.postprocess.nms import nms
from propvg.utils import get_root_logger, reduce_mean, is_main
from torchvision.ops.boxes import box_area
from mmdet.core.bbox.iou_calculators.iou2d_calculator import bbox_overlaps
from collections import defaultdict
from mmdet.core import BitmapMasks
import numpy as np
import copy
from propvg.utils.dist import all_gather, synchronize
from tqdm import tqdm
from propvg.utils.experiment_tracking import log_evaluation, log_metrics


def mask_overlaps(gt_mask, pred_masks, is_crowd):
    """Args:
    gt_mask (list[RLE]):
    pred_mask (list[RLE]):
    """

    def computeIoU_RLE(gt_mask, pred_masks, is_crowd):
        mask_iou = maskUtils.iou(pred_masks, gt_mask, is_crowd)
        mask_iou = numpy.diag(mask_iou)
        return mask_iou

    mask_iou = computeIoU_RLE(gt_mask, pred_masks, is_crowd)
    mask_iou = torch.from_numpy(mask_iou)

    return mask_iou


def mask_overlaps_withIU_RLE(gt_masks, pred_masks, is_crowds):
    # decode the mask
    pred_mask = torch.concat([torch.from_numpy(maskUtils.decode(pred_rle)[None]) for pred_rle in pred_masks], dim=0)
    gt_mask = torch.concat([torch.from_numpy(maskUtils.decode(pred_rle)[None]) for pred_rle in gt_masks], dim=0)
    # pred_mask = pred_mask.argmax(1)
    intersection = torch.sum(torch.mul(pred_mask, gt_mask).reshape(pred_mask.shape[0], -1), dim=-1)
    union = torch.stack(
        [
            pred_mask_.sum() if is_crowd else (pred_mask_ + gt_mask_).sum() - inters
            for pred_mask_, gt_mask_, is_crowd, inters in zip(pred_mask, gt_mask, is_crowds, intersection)
        ],
        dim=0,
    )
    intersection = intersection.cuda()
    union = union.cuda()

    # union = torch.sum(torch.add(pred_mask, gt_mask).reshape(pred_mask.shape[0], -1), dim=1).cuda() - intersection
    iou = torch.tensor([i / u if u >= 1 else 0 for i, u in zip(intersection, union)]).cuda()
    return iou, intersection, union


def mask_overlaps_withIU(gt_masks, pred_masks, is_crowd):
    # decode the mask
    pred_mask = torch.from_numpy(maskUtils.decode(pred_masks)[None])
    gt_mask = torch.from_numpy(maskUtils.decode(gt_masks)[None])
    # pred_mask = torch.concat([torch.from_numpy(maskUtils.decode(pred_rle)[None]) for pred_rle in pred_masks], dim=0)
    # gt_mask = torch.concat([torch.from_numpy(maskUtils.decode(gt_rle)[None]) for gt_rle in gt_masks], dim=0)
    # pred_mask = pred_mask.argmax(1)
    intersection = torch.sum(torch.mul(pred_mask, gt_mask).reshape(pred_mask.shape[0], -1), dim=-1).cuda()
    union = torch.sum(torch.add(pred_mask, gt_mask).reshape(pred_mask.shape[0], -1), dim=1).cuda() - intersection
    iou = torch.tensor([i / u if u >= 1 else 0 for i, u in zip(intersection, union)]).cuda()
    return iou, intersection, union


def accuracy(pred_bboxes, gt_bboxes, pred_masks, gt_masks, is_crowd=None, device="cuda:0"):
    eval_det = pred_bboxes is not None
    eval_mask = pred_masks is not None

    det_acc_list, mask_iou_list, mask_acc_list, mask_I_list, mask_U_list, det_acc_at_thrs_list = [], [], [], [], [], []

    for ind, (ppred_bbox, gt_bbox, eval_sample) in enumerate(zip(pred_bboxes, gt_bboxes, pred_masks)):
        if "filtered_scores" in ppred_bbox:
            sorted_scores_boxes = sorted(
                zip(ppred_bbox["filtered_scores"].tolist(), ppred_bbox["filtered_boxes"].tolist()), reverse=True
            )
        else:
            sorted_scores_boxes = sorted(zip(ppred_bbox["scores"].tolist(), ppred_bbox["boxes"].tolist()), reverse=True)
        sorted_scores, sorted_boxes = zip(*sorted_scores_boxes)
        sorted_boxes = torch.cat([torch.as_tensor(x).view(1, 4) for x in sorted_boxes])
        sorted_scores = torch.cat([torch.as_tensor(x).view(1, 1) for x in sorted_scores])
        max_index = torch.argmax(sorted_scores)
        pred_bbox = sorted_boxes[max_index].view(1, 4)

        # pred_mask = maskUtils.decode(eval_sample["pred_masks"])[None]
        # gt_mask = maskUtils.decode(gt_masks[ind])[None]
        det_acc_at_thrs = torch.full((5,), -1.0, device=device)
        det_acc = torch.tensor([0.0], device=device)
        bbox_iou = torch.tensor([0.0], device=device)
        if eval_det:
            # gt_bbox = torch.stack(gt_bbox).to(device)
            # if isinstance(pred_bbox, list):
            #     pred_bbox = torch.stack(pred_bbox)
            bbox_iou = bbox_overlaps(gt_bbox.view(-1, 4).unsqueeze(0), pred_bbox.unsqueeze(0), is_aligned=True)
            for i, iou_thr in enumerate([0.5, 0.6, 0.7, 0.8, 0.9]):
                det_acc_at_thrs[i] = (bbox_iou >= iou_thr).float().mean() * 100.0
            det_acc = (bbox_iou >= 0.5).float().mean()
            det_acc_list.append(det_acc)
            det_acc_at_thrs_list.append(det_acc_at_thrs)
        mask_iou = torch.tensor([0.0], device=device)
        mask_acc_at_thrs = torch.full((5,), -1.0, device=device)
        I, U = torch.tensor([0.0], device=device), torch.tensor([0.0], device=device)
        if eval_mask:
            # mask_iou = mask_overlaps(gt_mask, pred_masks, is_crowd).to(device)
            mask_iou, I, U = mask_overlaps_withIU(gt_masks[ind], eval_sample["pred_masks"], is_crowd)
            for i, iou_thr in enumerate([0.5, 0.6, 0.7, 0.8, 0.9]):
                mask_acc_at_thrs[i] = (mask_iou >= iou_thr).float().mean() * 100.0
            mask_iou_list.append(mask_iou)
            mask_acc_list.append(mask_acc_at_thrs)
            mask_I_list.append(I.float())
            mask_U_list.append(U.float())

    det_acc = sum(det_acc_list) / len(det_acc_list)
    mask_miou = torch.cat(mask_iou_list).mean().item()
    mask_I = torch.cat(mask_I_list).mean().item()
    mask_U = torch.cat(mask_U_list).mean().item()
    mask_oiou = 100.0 * mask_I / mask_U
    mask_acc = torch.vstack(mask_acc_list).mean(dim=0).tolist()
    det_accs = torch.vstack(det_acc_at_thrs_list).mean(dim=0).tolist()

    return det_acc * 100.0, mask_miou * 100.0, mask_oiou, mask_acc, det_accs


def aerialvg_box_metrics(pred_bboxes, gt_bboxes):
    """Top-1/Top-5 Acc@0.5 and top-1 mean box IoU."""
    top1, top5, miou = [], [], []
    for prediction, target in zip(pred_bboxes, gt_bboxes):
        # Distributed evaluation may return predictions from different CUDA
        # devices. Metrics are small; compute them on CPU to avoid device
        # mismatch during the final reduction.
        scores = prediction.get("ranking_logits", prediction["scores"]).detach().reshape(-1).cpu()
        boxes = prediction["boxes"].detach().cpu()
        order = scores.argsort(descending=True, stable="ranking_logits" in prediction)
        boxes = boxes[order]
        if boxes.shape[0] == 0:
            top1.append(torch.tensor(0.0))
            top5.append(torch.tensor(0.0))
            miou.append(torch.tensor(0.0))
            continue
        target = torch.as_tensor(target, dtype=boxes.dtype).cpu().reshape(-1, 4)[0]
        lt = torch.maximum(boxes[:, :2], target[:2])
        rb = torch.minimum(boxes[:, 2:], target[2:])
        inter = (rb - lt).clamp(min=0).prod(dim=1)
        areas = (boxes[:, 2:] - boxes[:, :2]).clamp(min=0).prod(dim=1)
        target_area = (target[2:] - target[:2]).clamp(min=0).prod()
        ious = inter / (areas + target_area - inter).clamp(min=1e-6)
        top1.append((ious[0] >= 0.5).float())
        top5.append((ious[:5].max() >= 0.5).float())
        miou.append(ious[0])
    return tuple(torch.stack(x).mean().item() * 100.0 for x in (top1, top5, miou))


class BIRSV6RankingAudit:
    """Three rankings from ONE inference pass; GT is evaluator-only data."""
    def __init__(self, branch, device):
        self.output = None
        self.branch = branch
        self.factual_mode = getattr(branch, 'scoring_objective', None) == 'factual'
        self.ranking_mode = getattr(branch, 'ranking_mode', None)
        self.totals = torch.zeros(15 if self.factual_mode else 13, device=device, dtype=torch.float64)
        self.gate_totals = torch.zeros(2,device=device,dtype=torch.float64)
        self.handle = branch.register_forward_hook(self._capture)

    def _capture(self, module, args, output):
        self.output = {key: output[key] for key in (
            "boxes", "raw_binding", "eligible", "candidate_mask", "valid", "before_orders", "after_orders")}
        self.output['independent_logits'] = output.get('birs_logits', output['raw_binding'][...,None]).squeeze(-1)
        if 'fusion_gate' in output:
            self.output['fusion_gate'] = output['fusion_gate'].detach()

    def observe(self, targets, metas):
        if self.output is None:
            raise RuntimeError("Active BIRS v6 did not emit its ranking audit")
        output, self.output = self.output, None
        if 'fusion_gate' in output:
            self.gate_totals += torch.stack((output['fusion_gate'].sum(),output['eligible'].sum())).to(self.gate_totals)
        for bi, (target, meta) in enumerate(zip(targets, metas)):
            h, w = meta['img_shape'][:2]
            boxes = output['boxes'][bi].detach()
            target = torch.as_tensor(target).reshape(-1, 4)[0].to(boxes)/boxes.new_tensor([w,h,w,h])
            intersection = (torch.minimum(boxes[:, 2:], target[2:])-torch.maximum(boxes[:, :2], target[:2])).clamp(min=0).prod(-1)
            union = (boxes[:, 2:]-boxes[:, :2]).clamp(min=0).prod(-1)+(target[2:]-target[:2]).clamp(min=0).prod()-intersection
            iou = intersection/union.clamp(min=1e-6)
            before, after = output['before_orders'][bi], output['after_orders'][bi]
            eligible = output['eligible'][bi] & output['valid'][bi] & output['candidate_mask'][bi]
            pool = before[eligible[before]]
            no_evidence = not len(pool)
            if no_evidence:
                independent = before[output['candidate_mask'][bi, before]]
            else:
                independent = pool[output['independent_logits'][bi, pool].argsort(descending=True, stable=True)]
                if self.factual_mode:
                    remaining = before[output['candidate_mask'][bi,before] & ~eligible[before]]
                    independent = torch.cat((independent,remaining))
            values = []
            for order in (before, independent, after):
                if len(order):
                    values.extend(((iou[order[0]] >= .5).float(), (iou[order[:5]] >= .5).any().float(), iou[order[0]]))
                else:
                    values.extend((iou.new_zeros(()),)*3)
            old, new = values[0].bool(), values[6].bool()
            row = torch.stack((iou.new_ones(()), *values, (~old & new).float(), (old & ~new).float(),
                               iou.new_tensor(float(no_evidence))))
            if self.factual_mode:
                factual_correct = values[3].bool()
                row = torch.cat((row,torch.stack(((~old & factual_correct).float(),(old & ~factual_correct).float()))))
            self.totals += row.to(self.totals)

    def close(self):
        self.handle.remove()
        self.output = None

    def report(self, prefix, distributed):
        if distributed:
            torch.distributed.all_reduce(self.totals)
            torch.distributed.all_reduce(self.gate_totals)
        count = self.totals[0].clamp(min=1)
        values = (100*self.totals[1:10]/count).cpu().tolist()
        corrected, harmed, fallback = self.totals[10:13].cpu().tolist()
        if is_main():
            metrics = {}
            names = ('CRS','BIRS-factual','output-'+self.ranking_mode) if self.factual_mode else ('CRS','BIRS','fusion')
            for offset, name in enumerate(names):
                a, b, c = values[offset*3:offset*3+3]
                get_root_logger().info(f"BIRS v6 [{prefix}] {name}: Top-1={a:.2f}%, Top-5={b:.2f}%, box mIoU={c:.2f}%")
                metrics.update({f"{prefix}/birs_v6/{name}/{key}": value
                                for key, value in zip(('top1_acc','top5_acc','box_miou'), (a,b,c))})
            get_root_logger().info(f"BIRS v6 [{prefix}]: corrected={int(corrected)}, harmed={int(harmed)}, "
                                   f"net={int(corrected-harmed)}, no_evidence_fallback={int(fallback)}")
            metrics.update({f"{prefix}/birs_v6/{key}": value for key,value in
                            (('corrected',corrected),('harmed',harmed),('net',corrected-harmed))})
            if self.factual_mode:
                fixed,broken = self.totals[13:].cpu().tolist()
                get_root_logger().info(f"BIRS v6 [{prefix}] factual vs CRS: corrected={int(fixed)}, "
                                       f"harmed={int(broken)}, net={int(fixed-broken)}")
                metrics.update({f"{prefix}/birs_v6/factual_{key}": value for key,value in
                                (('corrected',fixed),('harmed',broken),('net',fixed-broken))})
                if getattr(self.branch,'enable_factual_fusion',False):
                    alpha = (float(self.gate_totals[0]/self.gate_totals[1].clamp(min=1))
                             if getattr(self.branch,'fusion_gate_mode','scalar') == 'candidate'
                             else float(self.branch.fusion_logit.detach().sigmoid()))
                    get_root_logger().info(f"BIRS v6 [{prefix}] fusion alpha={alpha:.6f}")
                    metrics[f"{prefix}/birs_v6/fusion_alpha"] = alpha
            log_metrics(metrics)


def evaluate_model(prefex, cfg, model, loader):
    started = time.time()
    base = model.module if hasattr(model, "module") else model
    branch = getattr(getattr(base, "head", None), "birs", None)
    audit = None
    if (cfg.dataset == 'AerialVG' and getattr(branch, 'version', None) == 'v6'
            and getattr(branch, 'supervision_mode', 'legacy') in ('iou_balanced','iou')):
        # eval() before reading active: untrained/warm-up checkpoints must use CRS.
        model.eval()
        if branch.active:
            audit = BIRSV6RankingAudit(branch, list(model.parameters())[0].device)
    try:
        result = (_evaluate_model(prefex, cfg, model, loader, birs_audit=audit) if audit is not None
                  else _evaluate_model(prefex, cfg, model, loader))
        if audit is not None:
            audit.report(prefex, cfg.distributed)
    finally:
        if audit is not None:
            audit.close()
    log_evaluation(prefex, cfg.dataset, result, time.time() - started)
    return result


def _evaluate_model(prefex, cfg, model, loader, birs_audit=None):
    model.eval()
    device = list(model.parameters())[0].device

    batches = len(loader)

    with_bbox, with_mask = False, False
    pred_bboxes, gt_bboxes, pred_masks, gt_masks, is_crowds, img_meta_total, cover_acc = [], [], [], [], [], [], []
    start = time.time()
    pbar = tqdm(total=batches)
    with torch.no_grad():
        for batch, inputs in enumerate(loader):
            # if batch>10:
            #     break
            gt_bbox, gt_mask = [], []
            if "gt_bbox" in inputs:
                if isinstance(inputs["gt_bbox"], torch.Tensor):
                    inputs["gt_bbox"] = [inputs["gt_bbox"][ind] for ind in range(inputs["gt_bbox"].shape[0])]
                    gt_bbox = copy.deepcopy(inputs["gt_bbox"])
                else:
                    gt_bbox = copy.deepcopy(inputs["gt_bbox"].data[0])
                with_bbox = True

            if "gt_mask_rle" in inputs:
                gt_mask = inputs.pop("gt_mask_rle").data[0]
                with_mask = True

            img_metas = inputs["img_metas"].data[0]
            refer_box = [gt_bbox_[img_meta["refer_target_index"]] for img_meta, gt_bbox_ in zip(img_metas, gt_bbox)]

            # AerialVG ground-truth boxes are evaluator-only data. Do not
            # expose either the referred box or auxiliary boxes to inference.
            if cfg.dataset == "AerialVG":
                inputs.pop("gt_bbox", None)

            if not cfg.distributed:
                inputs = extract_data(inputs)

            predictions = model(
                **inputs,
                return_loss=False,
                gt_mask=gt_mask,
                rescale=False,
                with_bbox=with_bbox,
                with_mask=with_mask,
            )
            if birs_audit is not None:
                birs_audit.observe(refer_box, img_metas)
            if cfg.distributed:
                synchronize()
                pred_bboxes.extend(list(itertools.chain(*all_gather(predictions.pop("pred_bboxes")))))
                pred_masks.extend(list(itertools.chain(*all_gather(predictions.pop("pred_masks")))))
                gt_bboxes.extend(list(itertools.chain(*all_gather(refer_box))))
                gt_masks.extend(list(itertools.chain(*all_gather(gt_mask))))
                img_meta_total.extend(list(itertools.chain(*all_gather(img_metas))))
                # cover_acc.extend(list(itertools.chain(*all_gather(predictions.pop("bs_acc_list")))))
            else:
                pred_bboxes.extend(predictions.pop("pred_bboxes"))
                pred_masks.extend(predictions.pop("pred_masks"))
                gt_bboxes.extend(refer_box)
                gt_masks.extend(gt_mask)
                img_meta_total.extend(img_metas)
                # cover_acc.extend(predictions.pop("bs_acc_list"))
            if is_main():
                pbar.update()
    # cover_ACC = sum(cover_acc) / len(cover_acc) *100.0
    if cfg.dataset == "GRefCOCO":
        F1_score_rec, N_acc, T_acc = grec_evaluate_f1_nacc(
            pred_bboxes,
            gt_bboxes,
            img_meta_total,
            thresh_score=cfg.model.post_params["score_threshold"],
            thresh_iou=0.5,
            thresh_F1=1.0,
        )
        gIoU_res, cIoU_res, T_acc_res, N_acc_res, PR_list_res = gres_evaluate(
            pred_bboxes, pred_masks, gt_masks, threshold=cfg.model.post_params["score_threshold"]
        )
        if is_main():
            logger = get_root_logger()
            logger.info(
                f"------------ validate ------------  "
                + f"time: {(time.time() - start):.2f}, "
                + f"F1score: {F1_score_rec:.2f}, "
                + f"Nacc: {N_acc:.2f}, "
                + f"Tacc: {T_acc:.2f}, "
                + f"gIoU: {gIoU_res:.2f}, "
                + f"cIoU: {cIoU_res:.2f}, "
                # + f"m_Tacc: {T_acc_res:.2f} "
                # + f"cover_ACC: {cover_ACC:.2f}, "
                + f"MaskACC@0.7-0.9: [{PR_list_res[0]:.2f}, {PR_list_res[1]:.2f}, {PR_list_res[2]:.2f}"
            )
        return F1_score_rec, N_acc, T_acc, gIoU_res, cIoU_res, PR_list_res
    elif cfg.dataset == "AerialVG":
        top1, top5, miou = aerialvg_box_metrics(pred_bboxes, gt_bboxes)
        if is_main():
            split_name = getattr(loader.dataset, "which_set", prefex)
            get_root_logger().info(
                f"------------ {split_name} ------------ time: {(time.time() - start):.2f}, "
                f"Top-1 Acc@0.5: {top1:.2f}%, Top-5 Acc@0.5: {top5:.2f}%, box mIoU: {miou:.2f}%"
            )
        return top1, top5, miou
    elif cfg.dataset == "RefZOM":
        mIoU, oIoU, macc, PR_list = refzom_evaluate(
            pred_bboxes, pred_masks, gt_masks, threshold=cfg.model.post_params["score_threshold"]
        )
        if is_main():
            logger = get_root_logger()
            logger.info(
                f"------------ validate ------------"
                + f"time: {(time.time() - start):.2f}, "
                + f"mIoU: {mIoU:.2f}, "
                + f"oIoU: {oIoU:.2f}, "
                + f"macc: {macc:.2f}, "
                # + f"cover_ACC: {cover_ACC:.2f}, "
                + f"MaskACC@0.5-0.9: [{PR_list[0]:.2f}, {PR_list[1]:.2f}, {PR_list[2]:.2f}, {PR_list[3]:.2f}, {PR_list[4]:.2f}"
            )
        return mIoU, oIoU, macc, PR_list
    elif cfg.dataset == "RRefCOCO":
        mIoU, oIoU, mRR, rIoU = rrefcoco_evaluate(
            pred_bboxes,
            pred_masks,
            gt_masks,
            threshold=cfg.model.post_params["score_threshold"],
            cur_dataset=prefex,
            instance_index_file="data/seqtr_type/annotations/rrefcoco/instance_index.json",
        )
        if is_main():
            logger = get_root_logger()
            logger.info(
                f"------------ validate ------------"
                + f"time: {(time.time() - start):.2f}, "
                + f"mIoU: {mIoU:.2f}, "
                + f"oIoU: {oIoU:.2f}, "
                + f"mRR: {mRR:.2f}, "
                # + f"cover_ACC: {cover_ACC:.2f}, "
                + f"rIoU: {rIoU:.2f}"
            )
        return mIoU, oIoU, mRR, rIoU
    # '''
    elif (
        cfg.dataset == "MixedSeg"
        or cfg.dataset == "RefCOCOUNC"
        or cfg.dataset == "RefCOCOPlusUNC"
        or cfg.dataset == "RefCOCOgUMD"
    ):
        det_acc, mask_miou, mask_oiou, mask_acc, det_accs = accuracy(
            pred_bboxes, gt_bboxes, pred_masks, gt_masks, is_crowd=None, device=device
        )

        if is_main():
            logger = get_root_logger()
            logger.info(
                f"------------ validate ------------  "
                + f"time: {(time.time() - start):.2f}, "
                + f"DetACC: {det_acc:.2f}, "
                + f"mIoU: {mask_miou:.2f}, "
                + f"oIoU: {mask_oiou:.2f}, "
                + f"MaskACC@0.5-0.9: [{mask_acc[0]:.2f}, {mask_acc[1]:.2f}, {mask_acc[2]:.2f},  {mask_acc[3]:.2f},  {mask_acc[4]:.2f}]"
                + f"DetACC@0.5-0.9: [{det_accs[0]:.2f}, {det_accs[1]:.2f}, {det_accs[2]:.2f},  {det_accs[3]:.2f},  {det_accs[4]:.2f}]"
            )
        return det_acc, mask_miou, mask_oiou, mask_acc, det_accs


# '''
