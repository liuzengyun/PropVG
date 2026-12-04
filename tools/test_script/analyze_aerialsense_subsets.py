"""Evaluate an archived checkpoint by AerialSense source and diagnostic subsets.

Uses the configuration printed at training startup (not current configs), archived
network code, strict checkpoint loading and original postprocessing/ranking.
GT is removed before the forward call. No teacher is loaded for evaluation.
"""
import argparse
import csv
from functools import partial
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
import warnings

SOURCES = ("CODrone", "VisDrone", "AerialVG", "refGeo", "University-1652")
SIZE_BINS = ("<16 px", "16-32 px", "32-64 px", ">=64 px")
LENGTH_BINS = ("<=12 tokens", "13-20 tokens", ">20 tokens")


def logged_configuration(log_text):
    """Extract only the multiline Python config from the startup log."""
    match = re.search(r"^\d{4}-\d\d-\d\d .*? - INFO - (work_dir\s*=.*)$", log_text, re.M)
    if match is None:
        raise ValueError("No startup configuration in training log")
    remaining = log_text[match.start(1):]
    end = re.search(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,", remaining, re.M)
    return remaining[:end.start()].strip() if end else remaining.strip()


def question_index(question_dir):
    index = {}
    for path in sorted(question_dir.glob("visual_grounding_*.json")):
        match = re.fullmatch(r"visual_grounding_(\d+)(?:_.*)?", path.stem)
        if match is None:
            raise ValueError("Unexpected question filename: " + str(path))
        data = json.loads(path.read_text(encoding="utf-8"))
        key = ("visual_grounding_"+match.group(1)+".jpg", data["Question"].strip())
        if data["dataset"] not in SOURCES:
            raise ValueError("Unknown source: " + str(data["dataset"]))
        index.setdefault(key, []).append(dict(data, question_file=str(path)))
    if not index:
        raise ValueError("No original questions found")
    return index


def source_metadata(annotation, index):
    """Match image + full expression + the converter's sorted/clipped GT box."""
    key = (annotation["filename"], annotation["grounding"]["caption"].strip())
    target = annotation["grounding"]["regions"][0]["bbox"]
    matches = []
    for original in index.get(key, []):
        x1, y1, x2, y2 = map(float, original["Answer"])
        x1, x2 = sorted((x1, x2)); y1, y2 = sorted((y1, y2))
        w, h = annotation["width"], annotation["height"]
        box = [min(max(x1, 0), w), min(max(y1, 0), h),
               min(max(x2, 0), w), min(max(y2, 0), h)]
        if all(abs(a-b) < 1e-6 for a, b in zip(box, target)):
            matches.append(original)
    if not matches or len({(x["dataset"], x.get("old_image_name")) for x in matches}) != 1:
        raise ValueError("Missing/ambiguous original question for " + repr(key))
    row = matches[0]
    return dict(source=row["dataset"], original_image=row.get("old_image_name"),
                question_file=row["question_file"])


def row_metrics(prediction, target):
    """Mirror archived CPU probability/logit sorting and float32 IoU."""
    import torch
    boxes = prediction["boxes"].detach().float().cpu()
    rank_scores = prediction.get("ranking_logits", prediction["scores"]).detach().float().reshape(-1).cpu()
    if not torch.isfinite(boxes).all() or not torch.isfinite(rank_scores).all():
        raise ValueError("Nonfinite model outputs")
    if len(boxes) != len(rank_scores):
        raise ValueError("Box/score count mismatch")
    order = rank_scores.argsort(descending=True, stable="ranking_logits" in prediction)
    gt = torch.as_tensor(target, dtype=boxes.dtype).cpu().reshape(4)
    b = boxes[order]
    inter = (torch.minimum(b[:, 2:], gt[2:])-torch.maximum(b[:, :2], gt[:2])).clamp(min=0).prod(-1)
    areas = (b[:, 2:]-b[:, :2]).clamp(min=0).prod(-1)
    ious = inter/(areas+(gt[2:]-gt[:2]).clamp(min=0).prod()-inter).clamp(min=1e-6)
    first = float(ious[0]) if len(ious) else 0.
    best5 = float(ious[:5].max()) if len(ious) else 0.
    best = float(ious.max()) if len(ious) else 0.
    return dict(top1_correct=first >= .5, top5_correct=best5 >= .5,
                top1_iou=first, retained_recall=best >= .5, max_retained_iou=best,
                candidate_count=len(boxes),
                top5_indices=order[:5].tolist(), top5_ious=ious[:5].tolist())


def aggregate(rows, name):
    n = len(rows)
    out = dict(subset=name, samples=n, images=len({r["filename"] for r in rows}))
    if not n:
        return dict(out, top1=None, top5=None, miou=None, retained_recall=None)
    out.update({out_key:100*sum(float(r[key]) for r in rows)/n for out_key, key in
                (("top1", "top1_correct"), ("top5", "top5_correct"),
                 ("miou", "top1_iou"), ("retained_recall", "retained_recall"))})
    out.update(top1_hits=sum(r["top1_correct"] for r in rows),
               top5_hits=sum(r["top5_correct"] for r in rows),
               top1_wrong_top5_right=sum(not r["top1_correct"] and r["top5_correct"] for r in rows),
               top5_wrong_but_retained=sum(not r["top5_correct"] and r["retained_recall"] for r in rows),
               no_retained_match=sum(not r["retained_recall"] for r in rows))
    return out


def subset_tables(rows):
    tables = dict(overall=[aggregate(rows, "all")])
    tables["source"] = [aggregate([r for r in rows if r["source"] == s], s) for s in SOURCES]
    tables["target_size"] = [aggregate([r for r in rows if r["size_bin"] == s], s) for s in SIZE_BINS]
    tables["text_length"] = [aggregate([r for r in rows if r["length_bin"] == s], s) for s in LENGTH_BINS]
    assert sum(x["samples"] for x in tables["source"]) == len(rows)
    assert sum(x["top1_hits"] for x in tables["source"] if x["samples"]) == tables["overall"][0]["top1_hits"]
    return tables


def write_results(output, rows, metadata):
    tables = subset_tables(rows)
    summary = dict(metadata, **tables)
    (output/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with (output/"subsets.csv").open("w", encoding="utf-8", newline="") as handle:
        keys = ["group"]+list(tables["overall"][0])
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for group, values in tables.items():
            for row in values: writer.writerow(dict(group=group, **row))
    lines = ["# AerialSense 测试集分组评估", "",
             "使用训练启动日志中的配置、实验归档网络代码与 top1_best.pth；GT 仅用于离线评估，不传入模型。", "",
             "Top-1/Top-5 均以 IoU≥0.5 判断；box mIoU 是最终 Top-1 框的平均 IoU，不是 Top-5 最优 IoU。", "",
             "保留候选召回率是正常后处理返回的候选池能否覆盖GT；Grab开启时为过滤后的候选，不等于原始检测器召回率。", ""]
    titles = dict(overall="整体", source="原始数据来源", target_size="目标大小（实际缩放后短边）", text_length="描述长度（SentencePiece token数，含BOS/EOS）")
    for key, values in tables.items():
        lines += ["## "+titles[key], "", "| 子集 | 样本 | 图像 | Top-1 | Top-5 | box mIoU | 保留候选召回率 |", "|---|---:|---:|---:|---:|---:|---:|"]
        for row in values:
            numbers = ["—" if row[k] is None else "{:.2f}%".format(row[k]) for k in ("top1","top5","miou","retained_recall")]
            lines.append("| {} | {} | {} | {} |".format(row["subset"],row["samples"],row["images"]," | ".join(numbers)))
        lines.append("")
    overall = tables["overall"][0]
    lines += ["## 错误分解", "",
              "- Top-1正确：{} 条。".format(overall["top1_hits"]),
              "- Top-1错误，但Top-5内有正确框：{} 条。".format(overall["top1_wrong_top5_right"]),
              "- Top-5错误，但保留候选池内有正确框：{} 条。".format(overall["top5_wrong_but_retained"]),
              "- 保留候选池内没有IoU≥0.5的框：{} 条。".format(overall["no_retained_match"]), "",
              "## 说明与限制", "",
              "- 来源通过原始question JSON中的dataset字段匹配，同时校验图片、完整描述与GT框，不按文件编号猜测。",
              "- 原始标注没有统一可靠的目标类别字段，不将文本关键词当作官方类别标签。",
              "- 目标大小按当前输入的实际img_shape计算，排除padding；长度统计与当前tokenizer一致。",
              "- 各表是同一批样本的不同分组，表与表之间不互斥；小子集的结果需谨慎解释。",
              "- 当前val/test是同一份留出样本，以下不是独立于模型选择的全新测试集。",
              "- 场景信息保存在逐样本记录；没有可验证的统一场景分类标签，不人为标注城市/农村/昼夜类别。", "",
              "## 运行信息", "", "```json",json.dumps(metadata,ensure_ascii=False,indent=2),"```", ""]
    (output/"report.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("val","test"), default="test")
    parser.add_argument("--checkpoint", default="top1_best.pth")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0 or args.limit < 0:
        parser.error("Invalid batch size/workers/limit")
    root = Path(__file__).resolve().parents[2]
    os.chdir(str(root))
    experiment, output = Path(args.experiment).resolve(), Path(args.output).resolve()
    if output.exists(): raise FileExistsError("Refusing to overwrite "+str(output))
    if not (experiment/"propvg").is_dir(): raise FileNotFoundError("Archived propvg source required")
    sys.path.insert(0,str(experiment))
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate
    from tqdm import tqdm
    import propvg
    from propvg.datasets import build_dataset, extract_data
    from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations, _clean_text
    from propvg.models import build_model
    from propvg.apis.test import aerialvg_box_metrics
    if Path(propvg.__file__).resolve().parent != experiment/"propvg": raise RuntimeError("Not archived source")
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    logs = list(experiment.glob("*_train_log.txt"))
    if len(logs) != 1: raise ValueError("Expected one training log")
    config_text = logged_configuration(logs[0].read_text(encoding="utf-8"))
    cfg = Config.fromstring(config_text, ".py")
    if cfg.model.post_params.get("with_nms",False): raise ValueError("NMS export not audited")
    if cfg.data[args.split].get("teacher_annsfile"):
        raise ValueError("Evaluation must not load teacher boxes")
    annotations_path = Path(cfg.data[args.split].annsfile)
    annotations = [json.loads(x) for x in annotations_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    train_annotations = Path(cfg.data.train.annsfile)
    train_images = {json.loads(x)["filename"] for x in train_annotations.read_text(encoding="utf-8").splitlines() if x.strip()}
    overlap = train_images & {r["filename"] for r in annotations}
    if overlap: raise ValueError("Train/evaluation image overlap: "+str(len(overlap)))
    index = question_index(annotations_path.parents[1]/"question")
    sources = [source_metadata(r,index) for r in annotations]
    torch.set_num_threads(2);torch.manual_seed(int(cfg.get("seed",6666)))
    np.random.seed(int(cfg.get("seed",6666)))
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg.model.vis_enc.pretrain=None;cfg.model.process_visual=False
    cfg.distributed,cfg.rank,cfg.world_size=False,0,1
    dataset=build_dataset(cfg.data[args.split])
    if len(dataset)!=len(annotations):raise ValueError("Dataset filtered records; explicit alignment required")
    tokenizer = next(x.tokenizer for x in dataset.pipeline.transforms if isinstance(x,LoadAerialVGAnnotations))
    model=build_model(cfg.model,word_emb=dataset.word_emb,num_token=dataset.num_token)
    checkpoint_path=experiment/args.checkpoint
    print("Strictly loading "+str(checkpoint_path),flush=True)
    checkpoint=torch.load(str(checkpoint_path),map_location="cpu")
    state={k[7:] if k.startswith("module.") else k:v for k,v in checkpoint["state_dict"].items()}
    model.load_state_dict(state,strict=True)
    metadata=dict(experiment=str(experiment),checkpoint=str(checkpoint_path),
                  checkpoint_epoch=int(checkpoint.get("epoch",-1))+1,
                  checkpoint_bytes=checkpoint_path.stat().st_size,
                  configuration="Training startup log, not the potentially edited archived/current config",
                  configuration_log=str(logs[0]),configuration_sha256=hashlib.sha256(config_text.encode()).hexdigest(),
                  annotation_file=str(annotations_path),annotation_sha256=hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
                  imported_source=propvg.__file__,physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
                  split=args.split,batch_size=args.batch_size,ground_truth_passed_to_model=False,
                  train_evaluation_shared_filenames=len(overlap),
                  model_settings={k:cfg.model.head.get(k,False) for k in ("enable_grab","enable_bcem","enable_birs","enable_detector_topk","enable_mask")})
    # Report the resolved cap for both archived bool+K and new integer-only configs.
    topk_enabled = getattr(model.head, 'enable_detector_topk', False)
    metadata['model_settings']['detector_topk'] = model.head.detector_topk if topk_enabled else 0
    metadata['model_settings']['enable_detector_topk'] = topk_enabled
    del checkpoint,state;gc.collect();model.cuda().eval()
    loader=torch.utils.data.DataLoader(dataset,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,
        collate_fn=partial(collate,samples_per_gpu=args.batch_size),pin_memory=False)
    output.mkdir(parents=True,exist_ok=False)
    (output/"logged_config.py").write_text(config_text+"\n",encoding="utf-8")
    rows,predictions,targets=[],[],[]
    start=time.time()
    with torch.inference_mode(),(output/"samples.jsonl").open("w",encoding="utf-8") as stream:
        for inputs in tqdm(loader,total=math.ceil(min(args.limit or len(dataset),len(dataset))/args.batch_size),desc="AerialSense subsets",dynamic_ncols=True):
            metas=inputs["img_metas"].data[0]
            boxes=inputs.pop("gt_bbox").data[0]
            inputs.pop("gt_mask_rle",None);inputs.pop("is_crowd",None)
            result=model(**extract_data(inputs),return_loss=False,with_bbox=True,with_mask=False,rescale=False)
            for pred,gt_boxes,meta in zip(result["pred_bboxes"],boxes,metas):
                i=len(rows)
                if args.limit and i>=args.limit:break
                ann=annotations[i]
                if Path(meta["filename"]).name!=Path(ann["filename"]).name:raise ValueError("Image identity mismatch")
                if meta["ori_shape"][:2]!=(ann["height"],ann["width"]):raise ValueError("Original annotation/image dimensions disagree")
                refer=int(np.asarray(meta["refer_target_index"]).reshape(-1)[0])
                gt=gt_boxes[refer].detach().float().cpu()
                scale=np.asarray(meta["scale_factor"],dtype=float).reshape(-1)
                if scale.size==1:scale=np.repeat(scale,4)
                np.testing.assert_allclose(gt.numpy()/scale,ann["grounding"]["regions"][0]["bbox"],atol=.003,rtol=1e-6)
                metrics=row_metrics(pred,gt)
                text=_clean_text(ann["grounding"]["caption"].strip())
                length=len(tokenizer.tokenize(text))+2
                short=float(min(gt[2]-gt[0],gt[3]-gt[1]))
                size_bin=SIZE_BINS[sum(short>=edge for edge in (16,32,64))]
                length_bin=LENGTH_BINS[0 if length<=12 else 1 if length<=20 else 2]
                order=metrics.pop("top5_indices")
                p=pred["boxes"].detach().float().cpu()[order].numpy()/scale
                row=dict(sample_id=i,filename=ann["filename"],caption=ann["grounding"]["caption"],
                         **sources[i],**metrics,tokens_before_truncation=length,text_truncated=length>cfg.max_token,
                         length_bin=length_bin,resized_target_short_side=short,size_bin=size_bin,
                         gt_bbox_xyxy=ann["grounding"]["regions"][0]["bbox"],top5_boxes_xyxy=p.tolist(),
                         top5_scores=pred["scores"].detach().float().cpu().reshape(-1)[order].tolist())
                rows.append(row);stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")
                predictions.append({k:pred[k].detach().cpu() for k in ("boxes","scores","ranking_logits") if k in pred});targets.append(gt)
            if len(rows)%100<args.batch_size:stream.flush();print("Evaluated {}/{}".format(len(rows),len(dataset)),flush=True)
            if args.limit and len(rows)>=args.limit:break
    checked=aerialvg_box_metrics(predictions,targets)
    ours=aggregate(rows,"all")
    np.testing.assert_allclose(checked,[ours[k] for k in ("top1","top5","miou")],atol=1e-5,rtol=0)
    metadata.update(samples=len(rows),complete_split=len(rows)==len(dataset),elapsed_seconds=time.time()-start,
                    peak_cuda_memory_mib=torch.cuda.max_memory_allocated()/2**20,archived_evaluator_metrics=list(checked))
    write_results(output,rows,metadata)


if __name__=="__main__":main()
