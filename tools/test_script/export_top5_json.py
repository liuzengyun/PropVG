"""Strict archived BASE/Grab/BIRS-v5/v9 inference using the AerialVG JSON schema.

No training/model changes. GT is removed before inference. Query IDs survive
post-clip degenerate-box filtering; both coordinate representations are audited.
"""
import argparse
from functools import partial
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def original_record(sample_id, annotation, meta, prediction, raw_boxes, raw_scores, topk=5,
                    output_mask=None, raw_ranking=None, raw_query_indices=None):
    """Match the historical postprocessor and preserve original query slots."""
    import numpy as np
    import torch

    boxes = raw_boxes.detach().float().cpu()
    scores = raw_scores.detach().float().reshape(-1).cpu()
    height, width = meta['img_shape'][:2]
    pixel = torch.cat((boxes[:, :2]-boxes[:, 2:]/2, boxes[:, :2]+boxes[:, 2:]/2), -1)
    pixel *= pixel.new_tensor([width, height, width, height])
    pixel[:, 0::2].clamp_(0, width)
    pixel[:, 1::2].clamp_(0, height)
    valid = torch.isfinite(pixel).all(-1) & (pixel[:, 2:] > pixel[:, :2]).all(-1)
    if output_mask is not None:
        output_mask = output_mask.detach().bool().reshape(-1).cpu()
        if output_mask.shape != valid.shape:
            raise ValueError('Output mask/query count mismatch')
        valid &= output_mask
    source = valid.nonzero(as_tuple=True)[0]
    query_ids = torch.arange(len(boxes))
    if raw_query_indices is not None:
        query_ids = raw_query_indices.detach().reshape(-1).cpu()
        if (query_ids.dtype not in (torch.int32, torch.int64)
                or query_ids.shape != valid.shape or (query_ids < 0).any()
                or query_ids.unique().numel() != query_ids.numel()):
            raise ValueError('Invalid original decoder query IDs')
    predicted_boxes = prediction['boxes'].detach().float().cpu()
    predicted_scores = prediction['scores'].detach().float().reshape(-1).cpu()
    torch.testing.assert_close(predicted_boxes, pixel[valid], atol=1e-4, rtol=1e-6)
    torch.testing.assert_close(predicted_scores, scores[valid], atol=0, rtol=0)
    if ('ranking_logits' in prediction) != (raw_ranking is not None):
        raise ValueError('Ranking metadata must be explicitly captured and audited')
    if raw_ranking is not None:
        expected_ranking = raw_ranking.detach().float().reshape(-1).cpu()[valid]
        rank_scores = prediction['ranking_logits'].detach().float().reshape(-1).cpu()
        torch.testing.assert_close(rank_scores, expected_ranking, atol=0, rtol=0)
        if not torch.isfinite(rank_scores).all():
            raise ValueError('Nonfinite ranking metadata')
    else:
        rank_scores = predicted_scores
    if not torch.isfinite(predicted_scores).all():
        raise ValueError('Nonfinite CRS scores')
    # Exactly the archived aerialvg_box_metrics CPU probability order, not a
    # new stable/logit/IoU-deduplicated order, even when probabilities tie.
    order = rank_scores.argsort(descending=True, stable=raw_ranking is not None)[:topk]
    scale = np.asarray(meta['scale_factor'], dtype=np.float64).reshape(-1)
    if scale.size == 1:
        scale = np.repeat(scale, 4)
    if scale.shape != (4,) or not np.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError('Invalid image scale factor')
    original_height, original_width = meta['ori_shape'][:2]
    ranked_pixels = predicted_boxes[order].numpy().astype(np.float64)/scale
    candidates = []
    max_error = 0.
    for rank, filtered_index in enumerate(order.tolist(), 1):
        slot = int(source[filtered_index])
        query = int(query_ids[slot])
        normalized = boxes[slot].tolist()
        cx, cy, bw, bh = normalized
        expected = np.clip(np.asarray([cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2])
                           *[original_width, original_height, original_width, original_height],
                           0, [original_width, original_height, original_width, original_height])
        actual = ranked_pixels[rank-1]
        error = float(np.max(np.abs(expected-actual)))
        max_error = max(max_error, error)
        if error > .003:
            raise ValueError('Normalized/pixel box conversion mismatch: '+str(error))
        candidates.append(dict(rank=rank, query_index=query, score=float(predicted_scores[filtered_index]),
                               bbox_cxcywh_normalized=normalized, bbox_xyxy=actual.tolist()))
    record = dict(sample_id=int(sample_id), filename=annotation['filename'],
                  caption=annotation['grounding']['caption'], width=int(original_width), height=int(original_height),
                  visualization=None, predictions=candidates)
    return record, max_error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--output', required=True, help='Fresh output directory; existing paths are refused')
    parser.add_argument('--split', choices=('val', 'test'), default='test')
    parser.add_argument('--checkpoint', default='top1_best.pth')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='0 exports the complete split')
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.limit < 0:
        parser.error('Invalid batch size, workers or limit')
    root = Path(__file__).resolve().parents[2]
    os.chdir(str(root))
    experiment, output = Path(args.experiment).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError('Refusing to overwrite '+str(output))
    if not (experiment/'propvg').is_dir():
        raise FileNotFoundError('Archived propvg source is required')
    sys.path.insert(0, str(experiment))
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate
    from tqdm import tqdm
    import propvg
    from propvg.datasets import build_dataset, extract_data
    from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401
    from propvg.models import build_model
    from propvg.apis.test import aerialvg_box_metrics

    if Path(propvg.__file__).resolve().parent != experiment/'propvg':
        raise RuntimeError('Archived model source was not imported')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for full archived-model inference')
    configs = list(experiment.glob('*_PropVG-aerialvg.py'))
    if len(configs) != 1:
        raise RuntimeError('Expected one archived configuration')
    cfg = Config.fromfile(str(configs[0]))
    for key in ('enable_crv','enable_correctness','enable_relation_scoring','enable_relation_refinement'):
        if cfg.model.head.get(key, False):
            raise ValueError('This original-query exporter requires '+key+'=False')
    legacy_topk = cfg.model.head.get('enable_detector_topk', None)
    cap = cfg.model.head.get('detector_topk', None)
    if cap is None:
        cap = 64 if legacy_topk else 0
    if legacy_topk is not False and cap > 0:
        raise ValueError('This original-query exporter requires detector_topk=0')
    birs_enabled = cfg.model.head.get('enable_birs', False)
    grab_enabled = cfg.model.head.get('enable_grab', False)
    birs_version = cfg.model.head.get('birs', {}).get('version') if birs_enabled else None
    if birs_enabled and birs_version not in ('v5', 'v9'):
        raise ValueError('Only archived BIRS v5/v9 is audited by this exporter')
    if cfg.model.post_params.get('with_nms', False):
        raise ValueError('Do not change the experiment NMS policy for export')
    torch.set_num_threads(2)
    torch.manual_seed(int(cfg.get('seed', 6666)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cfg.model.vis_enc.pretrain = None  # Complete checkpoint already includes BEiT-3.
    cfg.model.process_visual = False
    cfg.distributed, cfg.rank, cfg.world_size = False, 0, 1
    dataset = build_dataset(cfg.data[args.split])
    annotation_path = Path(cfg.data[args.split].annsfile)
    annotations = [json.loads(line) for line in annotation_path.open() if line.strip()]
    if len(dataset) != len(annotations):
        raise ValueError('Dataset filters annotation records; full export requires explicit alignment audit')
    model = build_model(cfg.model, word_emb=dataset.word_emb, num_token=dataset.num_token)
    checkpoint_path = experiment/args.checkpoint
    print('Strictly loading '+str(checkpoint_path), flush=True)
    checkpoint = torch.load(str(checkpoint_path), map_location='cpu')
    state = {k[7:] if k.startswith('module.') else k:v for k,v in checkpoint['state_dict'].items()}
    model.load_state_dict(state, strict=True)
    metadata = dict(experiment=str(experiment), configuration=str(configs[0]), checkpoint=str(checkpoint_path),
                    checkpoint_epoch=int(checkpoint.get('epoch',-1))+1, imported_source=propvg.__file__,
                    physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'), split=args.split,
                    annotation_file=str(annotation_path), batch_size=args.batch_size,
                    coordinate_system='bbox_xyxy: original image pixels; normalized cxcywh: original decoder box before clipping',
                    score=('Archived BIRS-v9-conditioned CRS referring probability' if birs_version == 'v9' else
                           'Archived final BIRS fused referring probability' if birs_enabled else
                           'Original CRS sigmoid referring score')+'; not detector foreground confidence',
                    ranking=('Archived stable final CRS logit order' if birs_version == 'v9' else
                             'Archived candidate_output_mask and stable ranking_priority order' if birs_version == 'v5' else
                             'Archived CPU torch.argsort on postprocessed CRS probabilities')+'; no added NMS/deduplication',
                    enable_birs=bool(birs_enabled), birs_version=birs_version,
                    enable_grab=bool(grab_enabled),
                    query_indices='Original detection decoder query IDs, including after Grab selection',
                    enable_bcem=bool(cfg.model.head.get('enable_bcem',False)),
                    visualization='null: JSON-only export, no image files generated', ground_truth_passed_to_model=False)
    del checkpoint, state
    gc.collect()
    model = model.cuda().eval()
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
        collate_fn=partial(collate, samples_per_gpu=args.batch_size), pin_memory=False)
    capture = {}
    grab_handle = None
    if grab_enabled:
        def capture_grab(module, inputs, result):
            capture['query_indices'] = result[3].detach().cpu()
            capture['grab_boxes'] = result[1].detach().float().cpu()
            if (capture['query_indices'] >= cfg.model.head.num_queries).any():
                raise ValueError('Grab source ID exceeds original decoder query count')
        grab_handle = model.head.grab_binding.register_forward_hook(capture_grab)
    original = model.head.forward_test
    def head_forward(*a,**kw):
        result = original(*a,**kw)
        raw = result[0]
        capture['boxes'] = raw['pred_bbox_allobj'].detach().float().cpu()
        capture['scores'] = raw['refer_label'].detach().float().cpu()
        if grab_enabled:
            torch.testing.assert_close(capture['boxes'], capture['grab_boxes'], atol=0, rtol=0)
            if capture['query_indices'].shape != capture['boxes'].shape[:2]:
                raise ValueError('Grab selection/query slot mismatch')
        if 'candidate_output_mask' in raw:
            capture['candidate_output_mask'] = raw['candidate_output_mask'].detach().cpu()
        # Mirror the archived postprocessor: v5 supplies ranking_priority;
        # v9 supplies the final CRS refer_logits, avoiding sigmoid tie loss.
        ranking = raw.get('ranking_priority', raw.get('refer_logits'))
        if ranking is not None:
            capture['ranking_priority'] = ranking.detach().cpu()
        return result
    model.head.forward_test = head_forward
    records, metric_predictions, metric_targets = [], [], []
    max_error = 0.
    output.mkdir(parents=True, exist_ok=False)
    start = time.time()
    try:
        with torch.inference_mode(), (output/'predictions.jsonl').open('w',encoding='utf-8') as stream:
            for inputs in tqdm(loader,total=math.ceil(min(args.limit or len(dataset),len(dataset))/args.batch_size),
                               desc='Exporting '+args.split+' Top-5',dynamic_ncols=True):
                metas = inputs['img_metas'].data[0]
                targets = inputs.pop('gt_bbox').data[0]
                inputs.pop('gt_mask_rle',None); inputs.pop('is_crowd',None)
                capture.clear()
                predictions = model(**extract_data(inputs),return_loss=False,with_bbox=True,with_mask=False,rescale=False)
                for bi,(pred,meta) in enumerate(zip(predictions['pred_bboxes'],metas)):
                    index = len(records)
                    if args.limit and index >= args.limit:break
                    ann = annotations[index]
                    if Path(meta['filename']).name != Path(ann['filename']).name:
                        raise ValueError('Annotation/image identity mismatch at '+str(index))
                    record,error = original_record(index,ann,meta,pred,capture['boxes'][bi],capture['scores'][bi],
                        output_mask=capture['candidate_output_mask'][bi] if 'candidate_output_mask' in capture else None,
                        raw_ranking=capture['ranking_priority'][bi] if 'ranking_priority' in capture else None,
                        raw_query_indices=capture['query_indices'][bi] if grab_enabled else None)
                    max_error = max(max_error,error)
                    records.append(record)
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
                    referred = int(np.asarray(meta['refer_target_index']).reshape(-1)[0])
                    gt = targets[bi][referred].detach().float().cpu()
                    scale = np.asarray(meta['scale_factor'],dtype=float).reshape(-1)
                    if scale.size==1:scale=np.repeat(scale,4)
                    np.testing.assert_allclose(gt.numpy()/scale,ann['grounding']['regions'][0]['bbox'],atol=.003,rtol=1e-6)
                    # Metrics use the full postprocessed pool before Top-5 truncation,
                    # preserving probability-tie ordering of the archived evaluator.
                    metric_predictions.append({k:pred[k].detach().cpu() for k in ('scores','boxes','ranking_logits') if k in pred})
                    metric_targets.append(gt)
                if len(records)%100 < args.batch_size:
                    stream.flush(); print('Exported {}/{}'.format(len(records),len(dataset)),flush=True)
                if args.limit and len(records)>=args.limit:break
    finally:
        model.head.forward_test = original
        if grab_handle is not None:
            grab_handle.remove()
    top1,top5,miou = aerialvg_box_metrics(metric_predictions,metric_targets)
    # Independently verify original-image exported boxes against the original GT.
    original_predictions = [dict(scores=torch.tensor([p['score'] for p in row['predictions']]),
                                  boxes=torch.tensor([p['bbox_xyxy'] for p in row['predictions']]).reshape(-1,4)) for row in records]
    original_targets = [torch.tensor(ann['grounding']['regions'][0]['bbox']) for ann in annotations[:len(records)]]
    # Export ranks are authoritative for probability ties; artificial rank logits
    # avoid reordering a previously truncated tied Top-5 list during verification.
    for pred in original_predictions:
        pred['ranking_logits']=torch.arange(len(pred['scores']),0,-1,dtype=torch.float32)
    exported_metrics = aerialvg_box_metrics(original_predictions,original_targets)
    np.testing.assert_allclose(exported_metrics,(top1,top5,miou),atol=.0001,rtol=0)
    final_path = output/(args.split+'set.json')
    with final_path.open('w',encoding='utf-8') as handle:json.dump(records,handle,ensure_ascii=False,indent=2,allow_nan=False)
    summary = dict(metadata,samples=len(records),complete_split=len(records)==len(dataset),
                   top1_acc=top1,top5_acc=top5,box_miou=miou,exported_metrics=list(exported_metrics),
                   max_coordinate_conversion_error_pixels=max_error,elapsed_seconds=time.time()-start,
                   peak_cuda_memory_mib=torch.cuda.max_memory_allocated()/2**20,output=str(final_path))
    with (output/'summary.json').open('w',encoding='utf-8') as handle:json.dump(summary,handle,ensure_ascii=False,indent=2)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
