"""Probe detector caps with one frozen BASE encoder/decoder pass per batch.

Loads startup configuration and archived source strictly. Each cap reruns only
the original CRS on its own candidate context; predictions use the archived
postprocessor. Ground truth is used only after inference for evaluation.
"""
import argparse
from functools import partial
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import MethodType
import warnings

from analyze_aerialsense_subsets import (
    aggregate, logged_configuration, question_index, row_metrics, source_metadata,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment")
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint", default="top1_best.pth")
    parser.add_argument("--caps", type=int, nargs="+", default=[32, 64, 96, 0])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=None,
                        help="Optional inference resolution; interpolate only visual position embeddings")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.workers < 0 or args.limit < 0
            or any(k < 0 for k in args.caps) or len(set(args.caps)) != len(args.caps)):
        parser.error("Invalid batch size, workers, limit, or caps")
    os.chdir(str(Path(__file__).resolve().parents[2]))
    experiment, output = Path(args.experiment).resolve(), Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    if not (experiment / "propvg").is_dir():
        raise FileNotFoundError("Archived source required")
    sys.path.insert(0, str(experiment))
    warnings.filterwarnings("ignore")
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate
    from tqdm import tqdm
    import propvg
    from propvg.datasets import build_dataset, extract_data
    from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401
    from propvg.models import build_model

    if Path(propvg.__file__).resolve().parent != experiment / "propvg":
        raise RuntimeError("Unexpected network source")
    logs = list(experiment.glob("*_train_log.txt"))
    if len(logs) != 1:
        raise ValueError("Expected one startup log")
    config_text = logged_configuration(logs[0].read_text())
    cfg = Config.fromstring(config_text, ".py")
    trained_image_size = cfg.model.vis_enc.img_size
    if args.image_size is not None:
        if args.image_size < 32:
            parser.error("image-size must be at least 32")
        cfg.model.vis_enc.img_size = args.image_size
        for transform in cfg.data.val.pipeline:
            if transform.type == "Resize":
                transform.img_scale = (args.image_size, args.image_size)
            elif transform.type == "Pad":
                transform.size = (args.image_size, args.image_size)
    if any(cfg.model.head.get(k, False) for k in
           ("enable_grab", "enable_bcem", "enable_birs", "enable_crv", "enable_correctness")):
        raise ValueError("BASE-only diagnostic")
    if cfg.model.post_params.get("with_nms", False):
        raise ValueError("NMS not supported by this audit")
    ds_cfg = cfg.data.val
    if ds_cfg.get("teacher_annsfile"):
        raise ValueError("Validation may not load teacher")
    annotations_path = Path(ds_cfg.annsfile)
    annotations = [json.loads(x) for x in annotations_path.read_text().splitlines() if x.strip()]
    train = [json.loads(x) for x in Path(cfg.data.train.annsfile).read_text().splitlines() if x.strip()]
    if {x["filename"] for x in train} & {x["filename"] for x in annotations}:
        raise ValueError("Shared training/validation image filenames")
    index = question_index(annotations_path.parents[1] / "question")
    sources = [source_metadata(x, index) for x in annotations]
    torch.set_num_threads(2)
    torch.manual_seed(cfg.get("seed", 6666))
    np.random.seed(cfg.get("seed", 6666))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = build_dataset(ds_cfg)
    if len(dataset) != len(annotations):
        raise ValueError("Filtered annotations require explicit index mapping")
    cfg.model.vis_enc.pretrain = None
    cfg.model.process_visual = False
    model = build_model(cfg.model, word_emb=dataset.word_emb, num_token=dataset.num_token)
    checkpoint_path = experiment / args.checkpoint
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")
    state = {(k[7:] if k.startswith("module.") else k): v
             for k, v in checkpoint["state_dict"].items()}
    position_interpolation = None
    key = "vis_enc.beit3.encoder.embed_positions.A.weight"
    expected = model.state_dict()[key]
    if state[key].shape != expected.shape:
        # Same bicubic rule as BEIT3.load_model_and_may_interpolate: the
        # Fairseq offset (2) and CLS position (1) must remain unchanged.
        extra = 3
        old_side = int((state[key].shape[0] - extra) ** .5)
        new_side = int((expected.shape[0] - extra) ** .5)
        if old_side ** 2 + extra != state[key].shape[0] or new_side ** 2 + extra != expected.shape[0]:
            raise ValueError("Unexpected visual positional embedding layout")
        prefix = state[key][:extra]
        grid = state[key][extra:].T.reshape(1, -1, old_side, old_side)
        grid = torch.nn.functional.interpolate(grid.float(), size=(new_side, new_side),
                                               mode="bicubic", align_corners=False)
        state[key] = torch.cat((prefix, grid.flatten(2).transpose(1, 2)[0]), dim=0)
        position_interpolation = dict(from_grid=old_side, to_grid=new_side, unchanged_prefix=extra)
    model.load_state_dict(state, strict=True)
    checkpoint_epoch = int(checkpoint.get("epoch", -1)) + 1
    del state, checkpoint
    gc.collect()
    model.cuda().eval()
    head = model.head
    if not hasattr(head, "_select_grounding_queries"):
        raise ValueError("Archived head lacks candidate-selection interface")
    original_select, original_score = head._select_grounding_queries, head._score_referring
    capture = {}

    def select(self, queries, boxes, classes, source_indices=None):
        capture["full"] = (queries, boxes, classes)
        return original_select(queries, boxes, classes, source_indices)

    def score(self, queries, text, mask):
        result = original_score(queries, text, mask)
        full_queries, full_boxes, full_classes = capture["full"]
        order = full_classes.float().softmax(-1)[..., 0].argsort(descending=True, stable=True)
        capture["predictions"] = {}
        for cap in args.caps:
            ids = order[:, :cap] if cap else torch.arange(
                full_queries.shape[1], device=full_queries.device)[None].expand(full_queries.shape[0], -1)
            def gather(value):
                return value.gather(1, ids[..., None].expand(-1, -1, value.shape[-1]))
            scores, _, _ = original_score(self.refer_adapter(gather(full_queries)), text, mask)
            capture["predictions"][cap] = dict(
                pred_class_allobj=gather(full_classes), pred_bbox_allobj=gather(full_boxes),
                pred_global_mask=None, refer_label=scores)
        return result

    head._select_grounding_queries = MethodType(select, head)
    head._score_referring = MethodType(score, head)
    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=False,
        collate_fn=partial(collate, samples_per_gpu=args.batch_size))
    output.mkdir(parents=True)
    rows = []
    start = time.time()
    with torch.inference_mode(), (output / "samples.jsonl").open("w") as handle:
        total = min(args.limit or len(dataset), len(dataset))
        for inputs in tqdm(loader, total=(total + args.batch_size - 1) // args.batch_size,
                           desc="BASE cap diagnostic", dynamic_ncols=True):
            metas = inputs["img_metas"].data[0]
            targets = inputs.pop("gt_bbox").data[0]
            inputs.pop("gt_mask_rle", None)
            inputs.pop("is_crowd", None)
            normal = model(**extract_data(inputs), return_loss=False, with_bbox=True,
                           with_mask=False, rescale=False)["pred_bboxes"]
            alternate = {cap: model.get_predictions_parts(
                pred, metas, rescale=False, with_bbox=True, with_mask=False)["pred_bboxes"]
                for cap, pred in capture["predictions"].items()}
            for j, (meta, target) in enumerate(zip(metas, targets)):
                sample_id = len(rows)
                if sample_id >= total:
                    break
                ann = annotations[sample_id]
                if Path(meta["filename"]).name != ann["filename"]:
                    raise ValueError("Image order mismatch")
                gt = target[int(np.asarray(meta["refer_target_index"]).reshape(-1)[0])].cpu()
                np.testing.assert_allclose(gt.numpy() / np.asarray(meta["scale_factor"]),
                    ann["grounding"]["regions"][0]["bbox"], atol=.003, rtol=1e-6)
                values = {str(cap): row_metrics(pred[j], gt) for cap, pred in alternate.items()}
                baseline = row_metrics(normal[j], gt)
                for v in values.values():
                    v.pop("top5_indices")
                baseline.pop("top5_indices")
                trained_cap = head.detector_topk if head.enable_detector_topk else 0
                if str(trained_cap) in values:
                    np.testing.assert_allclose(
                        [values[str(trained_cap)][k] for k in ("top1_iou", "max_retained_iou")],
                        [baseline[k] for k in ("top1_iou", "max_retained_iou")], atol=1e-6, rtol=0)
                row = dict(sample_id=sample_id, filename=ann["filename"], **sources[sample_id],
                           baseline=baseline, caps=values)
                rows.append(row)
                handle.write(json.dumps(row) + "\n")
            capture.clear()
            if len(rows) >= total:
                break
    summary = dict(experiment=str(experiment), checkpoint=str(checkpoint_path),
        checkpoint_epoch=checkpoint_epoch, split="val", samples=len(rows),
        complete_split=len(rows) == len(dataset), physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
        elapsed_seconds=time.time() - start, source=propvg.__file__,
        annotation_sha256=hashlib.sha256(annotations_path.read_bytes()).hexdigest(),
        trained_detector_cap=head.detector_topk if head.enable_detector_topk else 0,
        trained_image_size=trained_image_size, inference_image_size=cfg.model.vis_enc.img_size,
        position_interpolation=position_interpolation,
        note="Inference candidate-context ablation, NOT a retrained uncapped BASE",
        baseline=aggregate([dict(x["baseline"], filename=x["filename"]) for x in rows], "trained cap"), caps={})
    for cap in args.caps:
        cap_rows = [dict(x["caps"][str(cap)], filename=x["filename"]) for x in rows]
        summary["caps"][str(cap)] = aggregate(cap_rows, "cap=" + str(cap))
        summary["caps"][str(cap)]["corrected"] = sum(
            not x["baseline"]["top1_correct"] and x["caps"][str(cap)]["top1_correct"] for x in rows)
        summary["caps"][str(cap)]["harmed"] = sum(
            x["baseline"]["top1_correct"] and not x["caps"][str(cap)]["top1_correct"] for x in rows)
    # Aggregate helper expects filename only for image counts.
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
