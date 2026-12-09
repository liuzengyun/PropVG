# AerialSense source75 BASE: PropVG + teacher, no Grab/BCEM/BIRS.
# 完整独立配置；与20261204_171907相比，只改优化设置：学习率与每GPU batch。
from propvg.datasets.aerialvg import AerialVG
from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations
del AerialVG, LoadAerialVGAnnotations

work_dir = "/media/vision/lzy/PropVG/work_dir/aerialsense/PropVG-BASE-paper-optim"
dataset = "AerialVG"
dataset_type = "AerialVG"
seed = 6666
strict_reproducibility = False
deterministic = False

# 3567训练 / 1183留出。val与test相同，不是独立测试集。
aerialsense_annotation_dir = "data/AerialSense/annotation"
img_size = 586
max_token = 64
teacher = True
use_auxiliary_gt = False
teacher_annsfile = "data/AerialSense/teacher_aerialsense_class_only_image_source75_train_0p3.json"
teacher_max_boxes = None
teacher_max10 = True
teacher_dedup_iou = 0.5
teacher_nms_iou = 0.5
allow_empty_teacher = True
freeze_beit3 = False

enable_grab = False
enable_mask = False
aerialsense_mask_annsfile = "data/AerialSense/masks.jsonl"
enable_bcem = False
enable_birs = False
detector_topk = 0  # 原128个检测候选全部送入CRS；不额外截断。

# 论文B.1：学习率1.5e-4/1.5e-5，每GPU batch=3。
# 只对齐可确认的优化设置；检测/定位权重保留当前BASE，不能称为完整论文复现。
det_loss_weight = 0.1
refer_loss_weight = 2.0  # 保留72.07%那组BASE的原始定位BCE权重。
lr = 0.00015
backbone_lr = 0.000015

img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])
train_pipeline = [
    dict(type="LoadAerialVGAnnotations", max_token=max_token,
         use_auxiliary_boxes=use_auxiliary_gt, use_teacher_boxes=teacher),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(type="CollectData",
         keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"]
              + (["gt_mask_rle"] if enable_mask else []),
         meta_keys=["filename", "expression", "ori_shape", "img_shape", "pad_shape",
                    "scale_factor", "refer_target_index", "empty"]),
]
val_pipeline = [
    dict(type="LoadAerialVGAnnotations", max_token=max_token,
         use_auxiliary_boxes=False, use_teacher_boxes=False),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(type="CollectData",
         keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"],
         meta_keys=["filename", "expression", "ori_shape", "img_shape", "pad_shape",
                    "scale_factor", "refer_target_index", "empty"]),
]
data = dict(
    samples_per_gpu=3,  # 论文每GPU为3；三卡总batch=9，更新次数会增加，需单独报告。
    workers_per_gpu=8,
    train=dict(
        type=dataset_type, which_set="train",
        annsfile=aerialsense_annotation_dir + "/vg_train_odvg_source75.jsonl",
        imgsfile="data/AerialSense/images", pipeline=train_pipeline,
        teacher_annsfile=teacher_annsfile if teacher else None,
        mask_annsfile=aerialsense_mask_annsfile if enable_mask else None,
        teacher_dedup_iou=teacher_dedup_iou, teacher_nms_iou=teacher_nms_iou,
        teacher_max_boxes=teacher_max_boxes, teacher_max10=teacher_max10,
        allow_empty_teacher=allow_empty_teacher),
    val=dict(type=dataset_type, which_set="val",
             annsfile=aerialsense_annotation_dir + "/vg_val_odvg_source75.jsonl",
             imgsfile="data/AerialSense/images", pipeline=val_pipeline),
    test=dict(type=dataset_type, which_set="test",
              annsfile=aerialsense_annotation_dir + "/vg_val_odvg_source75.jsonl",
              imgsfile="data/AerialSense/images", pipeline=val_pipeline),
)
model = dict(
    type="MIXRefUniModel_OMG",
    vis_enc=dict(
        type="BEIT3", img_size=img_size, patch_size=16, vit_type="base",
        drop_path_rate=0.1, vocab_size=64010, freeze_layer=-1,
        freeze_beit3=freeze_beit3, vision_embed_proj_interpolate=False,
        pretrain="pretrain_weights/beit3_base_patch16_224.zip"),
    lan_enc=None, fusion=None,
    head=dict(
        type="REFHead", input_channels=768, hidden_channels=256, num_queries=128,
        detr_loss=dict(criterion=dict(loss_class=1.0, loss_bbox=5.0, loss_giou=2.0),
                       matcher=dict(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)),
        loss_weight=dict(mask=dict(dice=1.0, bce=1.0, nt=0.2, neg=0),
                         bbox=0.1, allbbox=det_loss_weight, refer=refer_loss_weight),
        MTD=dict(K=250), enable_grab=enable_grab, enable_mask=enable_mask,
        detector_topk=detector_topk, enable_bcem=enable_bcem, enable_birs=enable_birs),
    post_params=dict(score_weighted=False, mask_threshold=0.5, score_threshold=0.7,
                     with_nms=False, with_mask=False),
    process_visual=False,
)
grad_norm_clip = 0.15
use_fp16 = False
ema = False
ema_factor = 0.999
optimizer_config = dict(
    type="Adam", lr=lr, lr_vis_enc=backbone_lr, lr_lan_enc=lr,
    betas=(0.9, 0.98), eps=1e-9, weight_decay=0, amsgrad=True)
scheduler_config = dict(type="MultiStepLRWarmUp", warmup_epochs=2,
                        decay_steps=[30, 38], decay_ratio=0.1, max_epoch=45)
log_interval = 50
swanlab = dict(mode="online", project="propvg", init_timeout=30,
               finish_wait=1, stats_interval=30)
log_level = "INFO"
save_interval = -1  # 只保留latest和Top-1最佳，避免大量周期checkpoint。
resume_from = None
load_from = None
finetune_from = None  # 仅初始化通用BEiT-3，不加载AerialVG/旧AS任务权重。
evaluate_interval = 1
start_evaluate_epoch = 0
start_save_checkpoint = 0
start_test = None  # val/test相同，训练中不重复测两遍；训练结束仍按原流程测试最佳模型。
