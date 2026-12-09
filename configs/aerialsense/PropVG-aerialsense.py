# Register the AerialVG-compatible dataset adapter and pipeline components.
# AerialSense uses the same ODVG JSONL structure and processing code.
from propvg.datasets.aerialvg import AerialVG  # noqa: F401
from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401

del AerialVG, LoadAerialVGAnnotations


work_dir = "/media/vision/lzy/PropVG/work_dir/aerialsense/PropVG-aerialsense"

# Keep the AerialVG evaluation branch because AerialSense is converted to the
# same one-expression/one-referred-box visual-grounding format.
dataset = "AerialVG"
dataset_type = "AerialVG"
start_test = 22  # 1-based: test each epoch from 22, using the same GPUs as val; None/<=0 disables.
max_token = 64

# 新source75划分：3567条训练，1183条留出；val/test为同一份标注。
# 不再引用已移除的scene_seed6666目录，也不将source75等同于旧场景划分。
aerialsense_annotation_dir = "data/AerialSense/annotation"

# Fix Python, NumPy, PyTorch, CUDA, and DataLoader random sources as far as the
# current training runner supports.
strict_reproducibility = False
seed = 6666
deterministic = False

# AerialSense contains exactly one referred target per annotation.
use_auxiliary_gt = False

# Teacher boxes are optional detection targets; refer GT is always original.
teacher = True
teacher_annsfile = "data/AerialSense/teacher_aerialsense_class_only_image_source75_train_0p3.json"
# 新JSON已按0.3置信度筛选，预测数随样本变化；不再截成固定2/4/5个框。
# None保留去重/NMS/面积过滤后的全部伪框；0仅用原始refer GT。
teacher_max_boxes = None
# 4条训练样本没有teacher预测，保留这些样本，仅使用原始refer GT。
# 旧配置缺省False，仍保留原来的严格检查。
allow_empty_teacher = True
# Filter teacher boxes whose clipped pixel area is >10x the original refer GT.
# False restores previous teacher handling. Exactly 10x is not removed here.
teacher_max10 = True
teacher_dedup_iou = 0.5
teacher_nms_iou = 0.5
if teacher and use_auxiliary_gt:
    raise ValueError("teacher and use_auxiliary_gt are mutually exclusive")

# False fine-tunes the complete BEiT-3 backbone; True freezes it.
freeze_beit3 = False

# 默认实验：PropVG + teacher + 当前Grab实现；不叠加BCEM/BIRS。
enable_grab = False
# Do not allocate segmentation-only modules; shared 512-channel FPN is unchanged.
enable_mask = True
aerialsense_mask_annsfile = "data/AerialSense/masks.jsonl"

# 独立可选模块沿用当前设计，关闭时不构建、不改变默认Grab流程。
detector_topk = 0  # 0不筛选；64/128等正整数为检测后定位候选上限。
enable_bcem = False
enable_birs = False
geometry_mode = "direction_distance"
bcem_dict = dict(
    context_dim=128, num_heads=4, num_sectors=4,
    avoid_foreground=True, geometry_mode=geometry_mode,
    sampling_mode="ray", num_rays=8,
    radial_edges=(0.0, 0.10, 0.25, 0.50, 1.0),
    angular_samples=5, radial_samples=4, min_valid_points=2,
    context_strength=0.1, chunk_size=32,
    use_position=True, use_transitions=True, use_gru=True,
    use_text_attention=True, use_sparse_selection=True,
    learnable_gate=True, checkpoint_chunks=True,
)
# 默认关闭；需要BIRS实验时再单独开启。v8：候选+参考+几何，联合训练。
birs_version = "v9"  # v9自身缩放；v10关系残差注入；enable_birs=True时生效。
birs = dict(
    version=birs_version, geometry_mode=geometry_mode, num_groups=8, kmeans_iters=6,
    beta_multiplier=1.0, seed_topk=3, min_targets=5, max_targets=32,
    reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
    reference_confidence_threshold=0.2, use_pair_product=False, allow_null=False,
    model_dim=128, num_heads=4, chunk_size=8,
    permutations=2, initial_strength=0.5, max_strength=200,
    final_mix=0.5, detach_inputs=False, checkpoint_chunks=True,
    binding_loss_weight=0.01, negative_topk=8,
)
if birs_version == "v9":
    birs = dict(version="v9", geometry_mode=geometry_mode, num_groups=8, kmeans_iters=6,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,
                model_dim=128, num_heads=4, chunk_size=8, permutations=2,
                detach_inputs=False, checkpoint_chunks=True,
                rescale_queries=True, calibrate_crs=True, center_by_cluster=True,
                bce_loss_weight=1.2,  # 仅v9：最终定位BCE乘数，不影响绑定/检测/Grab过滤损失。
                binding_loss_weight=0.01, negative_topk=8)

if birs_version == "v10":
    birs = dict(version="v10", geometry_mode=geometry_mode, num_groups=8, kmeans_iters=6,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,
                model_dim=128, num_heads=4, chunk_size=8, permutations=2,
                detach_inputs=False, checkpoint_chunks=True,
                use_cf_gate=True, calibrate_crs=True, center_by_cluster=True,
                bce_loss_weight=1.0, binding_loss_weight=0.1, negative_topk=8)

img_size = 586
patch_size = 16
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53],
    std=[58.395, 57.12, 57.375],
)

train_pipeline = [
    dict(
        type="LoadAerialVGAnnotations",
        max_token=max_token,
        use_auxiliary_boxes=use_auxiliary_gt,
        use_teacher_boxes=teacher,
    ),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(
        type="CollectData",
        keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"]
              + (["gt_mask_rle"] if enable_mask else []),
        meta_keys=[
            "filename",
            "expression",
            "ori_shape",
            "img_shape",
            "pad_shape",
            "scale_factor",
            "refer_target_index",
            "empty",
        ],
    ),
]

val_pipeline = [
    dict(
        type="LoadAerialVGAnnotations",
        max_token=max_token,
        use_auxiliary_boxes=False,
        use_teacher_boxes=False,
    ),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(
        type="CollectData",
        keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"],
        meta_keys=[
            "filename",
            "expression",
            "ori_shape",
            "img_shape",
            "pad_shape",
            "scale_factor",
            "refer_target_index",
            "empty",
        ],
    ),
]

data = dict(
    samples_per_gpu=4,
    workers_per_gpu=8,
    train=dict(
        type=dataset_type,
        which_set="train",
        annsfile=aerialsense_annotation_dir + "/vg_train_odvg_source75.jsonl",
        imgsfile="data/AerialSense/images",
        pipeline=train_pipeline,
        teacher_annsfile=teacher_annsfile if teacher else None,
        mask_annsfile=aerialsense_mask_annsfile if enable_mask else None,
        teacher_dedup_iou=teacher_dedup_iou,
        teacher_nms_iou=teacher_nms_iou,
        teacher_max_boxes=teacher_max_boxes,
        teacher_max10=teacher_max10,
        allow_empty_teacher=allow_empty_teacher,
    ),
    val=dict(
        type=dataset_type,
        which_set="val",
        annsfile=aerialsense_annotation_dir + "/vg_val_odvg_source75.jsonl",
        imgsfile="data/AerialSense/images",
        pipeline=val_pipeline,
    ),
    test=dict(
        type=dataset_type,
        which_set="test",
        annsfile=aerialsense_annotation_dir + "/vg_val_odvg_source75.jsonl",
        imgsfile="data/AerialSense/images",
        pipeline=val_pipeline,
    ),
)

model = dict(
    type="MIXRefUniModel_OMG",
    vis_enc=dict(
        type="BEIT3",
        img_size=img_size,
        patch_size=patch_size,
        vit_type="base",
        drop_path_rate=0.1,
        vocab_size=64010,
        freeze_layer=-1,
        freeze_beit3=freeze_beit3,
        vision_embed_proj_interpolate=False,
        # Load only generic BEiT-3 base weights, not a PropVG task checkpoint.
        pretrain="pretrain_weights/beit3_base_patch16_224.zip",
    ),
    lan_enc=None,
    fusion=None,
    head=dict(
        type="REFHead",
        input_channels=768,
        hidden_channels=256,
        num_queries=128,
        detr_loss=dict(
            criterion=dict(loss_class=1.0, loss_bbox=5.0, loss_giou=2.0),
            matcher=dict(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0),
        ),
        loss_weight=dict(
            mask=dict(dice=1.0, bce=1.0, nt=0.2, neg=0),
            bbox=0.1,
            allbbox=0.1,
            refer=10.0,
        ),
        MTD=dict(K=250),
        enable_grab=enable_grab,
        enable_mask=enable_mask,
        detector_topk=detector_topk,
        enable_bcem=enable_bcem,
        bcem=bcem_dict,
        enable_birs=enable_birs,
        birs=birs,
    ),
    post_params=dict(
        score_weighted=False,
        mask_threshold=0.5,
        score_threshold=0.7,
        with_nms=False,
        with_mask=False,
    ),
    process_visual=False,
)

grad_norm_clip = 0.15
use_fp16 = False
ema = False
ema_factor = 0.999

lr = 0.0002
optimizer_config = dict(
    type="Adam",
    lr=lr,
    lr_vis_enc=0.00002,
    lr_lan_enc=lr,
    betas=(0.9, 0.98),
    eps=1e-9,
    weight_decay=0,
    amsgrad=True,
)

scheduler_config = dict(
    type="MultiStepLRWarmUp",
    warmup_epochs=2,
    decay_steps=[30, 38],
    decay_ratio=0.1,
    max_epoch=45,
)

log_interval = 50
swanlab = dict(mode="online", project="propvg", init_timeout=30, finish_wait=1, stats_interval=30)
log_level = "INFO"
save_interval = -1
resume_from = None
load_from = None
finetune_from = None
evaluate_interval = 1
start_evaluate_epoch = 0
start_save_checkpoint = 0

# Set this only when resuming/fine-tuning from a PropVG task checkpoint.
# finetune_from = "checkpoint.pth"
