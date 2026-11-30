"""Archived BIRS binding sensitivity audit. Never writes model/config weights."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

os.environ.setdefault('MPLCONFIGDIR', '/tmp/propvg_matplotlib')
warnings.filterwarnings('ignore')
import numpy as np


def roc_auc_score(labels, values):
    """Mann-Whitney AUROC with half credit for tied positive/negative scores."""
    order = np.argsort(values, kind='stable')
    values, labels = np.asarray(values)[order], np.asarray(labels, dtype=bool)[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1])+1]
    counts = np.diff(np.r_[starts, len(values)])
    positives = np.add.reduceat(labels.astype(float), starts)
    negatives = counts-positives
    below = np.cumsum(negatives)-negatives
    return float((positives*(below+.5*negatives)).sum()/(labels.sum()*(~labels).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment')
    parser.add_argument('--checkpoint', default='top1_best.pth')
    parser.add_argument('--samples', type=int, default=512)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    experiment, output = Path(args.experiment).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if args.samples < 1 or args.batch_size < 1:
        raise ValueError('samples and batch-size must be positive')
    sys.path.insert(0, str(experiment))
    import torch
    import propvg
    from mmcv import Config
    from tqdm import tqdm
    from propvg.datasets import build_dataset, build_dataloader, extract_data
    from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401
    from propvg.models import build_model
    from propvg.utils.checkpoint import _validate_birs_checkpoint
    if Path(propvg.__file__).resolve().parent != experiment/'propvg':
        raise RuntimeError('Expected archived source')
    config_path, = experiment.glob('*_PropVG-aerialvg.py')
    cfg = Config.fromfile(str(config_path))
    cfg.model.vis_enc.pretrain = None
    cfg.model.process_visual = False
    cfg.distributed, cfg.rank, cfg.world_size = False, 0, 1
    cfg.data.samples_per_gpu, cfg.data.workers_per_gpu = args.batch_size, 2
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed or 0)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = build_dataset(cfg.data.val)
    indices = np.linspace(0,len(dataset)-1,min(args.samples,len(dataset)),dtype=int).tolist()
    subset = torch.utils.data.Subset(dataset, indices)
    subset.which_set = 'val'
    loader = build_dataloader(cfg, subset)
    model = build_model(cfg.model, word_emb=dataset.word_emb, num_token=dataset.num_token)
    path = experiment/args.checkpoint
    checkpoint = torch.load(path, map_location='cpu')
    state = {k[7:] if k.startswith('module.') else k:v for k,v in checkpoint['state_dict'].items()}
    _validate_birs_checkpoint(model,state)
    model.load_state_dict(state,strict=True)
    epoch = int(checkpoint['epoch'])+1
    del state,checkpoint
    gc.collect()
    model.cuda().eval()
    stage = model.head.birs
    if stage.version != 'v6' or int(stage.trained_steps) < 1:
        raise ValueError('Expected trained v6')
    provenance = dict(experiment=str(experiment),checkpoint=str(path),epoch=epoch,
                      imported_source=propvg.__file__,config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                      physical_gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),sample_indices=indices,
                      sampling='uniform linspace over validation split; no GT-based selection')
    captured, chunks = {}, []
    original = stage._score_local
    calls = [0]
    def score_probe(target,reference,geometry,text,padding,sentence,legal):
        result = original(target,reference,geometry,text,padding,sentence,legal)
        if calls[0] % (stage.permutations+1) == 0:
            expanded_sentence = sentence[:,None].expand(-1,target.shape[1],-1)
            no_reference = stage.support(torch.cat((target,expanded_sentence,torch.zeros_like(target)),-1)).squeeze(-1)
            geometry_zero = original(target,reference,torch.zeros_like(geometry),text,padding,sentence,legal)[0]
            reference_zero = original(target,torch.zeros_like(reference),geometry,text,padding,sentence,legal)[0]
            chunks.append(dict(no_reference=no_reference.detach().cpu(),geometry_zero=geometry_zero.detach().cpu(),
                               reference_zero=reference_zero.detach().cpu()))
        calls[0] += 1
        return result
    def before(module, inputs):
        calls[0] = 0
        chunks.clear()
    def after(module, inputs, result):
        captured.clear()
        for key in ('boxes','valid','eligible','candidate_mask','target_indices','target_valid','base_scores',
                    'ranking_priority','raw_binding','paired','null','selected_support','selected_controls',
                    'local_reference_valid','selected_attention'):
            captured[key] = result[key].detach().cpu()
        for key in chunks[0]:
            captured[key] = torch.cat([part[key] for part in chunks],1)
    stage._score_local = score_probe
    handles = [stage.register_forward_pre_hook(before),stage.register_forward_hook(after)]
    output.mkdir(parents=True)
    records, query_records, pairs = [], [], []
    modes = ('crs','crs_prefix','crs_eligible','fusion','binding','factual','control','no_reference','geometry_zero','reference_zero')
    started = time.time()
    try:
        with torch.no_grad():
            for inputs in tqdm(loader,desc='Binding diagnostic',dynamic_ncols=True):
                metas = inputs['img_metas'].data[0]
                targets = [boxes.reshape(-1,4)[meta['refer_target_index'][0]].float().cpu()
                           for boxes,meta in zip(inputs['gt_bbox'].data[0],metas)]
                for key in ('gt_bbox','gt_mask_rle','is_crowd'):
                    inputs.pop(key,None)
                predictions = model(**extract_data(inputs),return_loss=False,with_bbox=True,with_mask=False,rescale=False)['pred_bboxes']
                for bi,(meta,gt,pred) in enumerate(zip(metas,targets,predictions)):
                    sample_id = indices[len(records)]
                    h,w = meta['img_shape'][:2]
                    boxes = captured['boxes'][bi]*torch.tensor([w,h,w,h])
                    inter = (torch.minimum(boxes[:,2:],gt[2:])-torch.maximum(boxes[:,:2],gt[:2])).clamp(min=0).prod(-1)
                    iou = inter/((boxes[:,2:]-boxes[:,:2]).clamp(min=0).prod(-1)+(gt[2:]-gt[:2]).clamp(min=0).prod()-inter).clamp(min=1e-6)
                    valid = captured['valid'][bi]
                    prefix = valid & captured['candidate_mask'][bi]
                    eligible = prefix & captured['eligible'][bi]
                    crs = captured['base_scores'][bi]
                    ids = valid.nonzero(as_tuple=True)[0]
                    base_order = ids[crs[ids].argsort(descending=True)]
                    ids = prefix.nonzero(as_tuple=True)[0]
                    fusion_order = ids[captured['ranking_priority'][bi,ids,0].argsort(descending=True,stable=True)]
                    actual_order = pred['ranking_logits'].reshape(-1).cpu().argsort(descending=True,stable=True)
                    torch.testing.assert_close(pred['boxes'][actual_order].float().cpu(),boxes[fusion_order],rtol=1e-5,atol=2e-3)
                    selected = captured['target_indices'][bi]
                    probe_scores = {}
                    for key in ('no_reference','geometry_zero','reference_zero'):
                        selected_valid = captured['target_valid'][bi]
                        probe_scores[key] = torch.zeros_like(crs)
                        probe_scores[key][selected[selected_valid]] = captured[key][bi,selected_valid]
                    scores = dict(binding=captured['raw_binding'][bi],factual=captured['paired'][bi],
                                  control=captured['null'][bi],**probe_scores)
                    orders = dict(crs=base_order,crs_prefix=base_order[prefix[base_order]],fusion=fusion_order)
                    # All relation probes use exactly the same eligible candidate pool.
                    eligible_ids = base_order[eligible[base_order]]
                    orders['crs_eligible'] = eligible_ids
                    for mode,score in scores.items():
                        orders[mode] = eligible_ids[score[eligible_ids].argsort(descending=True,stable=True)]
                    row = dict(dataset_index=sample_id,filename=meta['filename'],
                               eligible_count=int(eligible.sum()),prefix_count=int(prefix.sum()),
                               eligible_recall=bool(eligible.any()) and bool(iou[eligible].max()>=.5))
                    for mode,order in orders.items():
                        row[mode+'_top1'] = bool(len(order)) and bool(iou[order[0]]>=.5)
                        row[mode+'_top5'] = bool(len(order)) and bool(iou[order[:5]].max()>=.5)
                    row['corrected'] = not row['crs_top1'] and row['fusion_top1']
                    row['harmed'] = row['crs_top1'] and not row['fusion_top1']
                    for j in eligible_ids.tolist():
                        if not (float(iou[j])>.5 or float(iou[j])==0):
                            continue
                        query_records.append(dict(dataset_index=sample_id,query=j,iou=float(iou[j]),positive=float(iou[j])>.5,
                                                  crs=float(crs[j]),**{mode:float(score[j]) for mode,score in scores.items()}))
                    positive = eligible & (iou>.5)
                    negatives = base_order[eligible[base_order] & (iou[base_order]==0)]
                    if positive.any() and len(negatives):
                        pos = int(iou.masked_fill(~positive,-1).argmax())
                        neg = int(negatives[0])
                        pairs.append(dict(dataset_index=sample_id,positive_query=pos,negative_query=neg,
                                          **{mode:float(score[pos]-score[neg]) for mode,score in dict(crs=crs,**scores).items()}))
                    records.append(row)
    finally:
        stage._score_local = original
        for handle in handles:
            handle.remove()
    def write_csv(name, rows):
        if rows:
            with (output/name).open('w',newline='',encoding='utf-8-sig') as stream:
                writer = csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    write_csv('samples.csv',records);write_csv('queries.csv',query_records);write_csv('hard_pairs.csv',pairs)
    y = np.array([row['positive'] for row in query_records],dtype=bool)
    summary = dict(provenance=provenance,samples=len(records),elapsed_seconds=time.time()-started,
                   metrics={mode:{key:100*float(np.mean([row[mode+'_'+key] for row in records])) for key in ('top1','top5')} for mode in modes},
                   corrected=sum(row['corrected'] for row in records),harmed=sum(row['harmed'] for row in records),
                   eligible_recall=100*float(np.mean([row['eligible_recall'] for row in records])),
                   mean_prefix=float(np.mean([row['prefix_count'] for row in records])),
                   valid_hard_pairs=len(pairs),candidate_counts=dict(positive=int(y.sum()),negative=int((~y).sum())),scores={})
    for mode in ('crs','binding','factual','control','no_reference','geometry_zero','reference_zero'):
        values = np.array([row[mode] for row in query_records])
        summary['scores'][mode] = dict(positive_mean=float(values[y].mean()),negative_mean=float(values[~y].mean()),
                                     auroc=float(roc_auc_score(y,values)) if len(set(y))==2 else None,
                                     hard_pair_accuracy=100*float(np.mean([row[mode]>0 for row in pairs])),
                                     hard_pair_gap_mean=float(np.mean([row[mode] for row in pairs])))
    actual = np.array([row['factual'] for row in query_records])
    controls = np.array([row['control'] for row in query_records])
    summary['factual_control_correlation'] = float(np.corrcoef(actual,controls)[0,1])
    summary['limitations'] = ['512-sample uniform validation diagnostic, not full evaluation or retraining.',
                              'Relation-only modes rank the same eligible pool; CRS/full and CRS/prefix use larger pools.',
                              'Zero geometry/reference and no-reference probes can be out-of-distribution; sensitivity is not causal identification.',
                              'Target candidate features are held unchanged and already contain contextual/multimodal information.']
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


if __name__ == '__main__':
    main()
