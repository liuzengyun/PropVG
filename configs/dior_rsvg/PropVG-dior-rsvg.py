# DIOR-RSVG 官方表达式划分。原始 XML 可用 tools/convert_dior_rsvg.py 转换。
from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations

del LoadAerialVGAnnotations

work_dir = "work_dir/dior_rsvg/PropVG-bcem8+birs9"
dataset = "AerialVG"  # 复用单目标框的训练、评估及最佳 checkpoint 流程。
dataset_type = "AerialVG"
data_root = "data/DIOR-RSVG"

seed = 6666
strict_reproducibility = False
deterministic = False
img_size = 586
max_token = 64
num_queries = 128
detector_topk = 0  # 将全部检测候选送入 CRS。
freeze_beit3 = False

# 默认跑 BASE。完整方法开启下面两个开关，并为该实验设置独立 work_dir。
enable_bcem = True
enable_birs = True
geometry_mode = "direction_distance"
bcem = dict(
    context_dim=128, num_heads=4, sampling_mode="ray", num_rays=8,
    radial_edges=(0.0, 0.10, 0.25, 0.50, 1.0), radial_samples=4,
    min_valid_points=2, avoid_foreground=False, geometry_mode=geometry_mode,
    context_strength=0.1, chunk_size=32, use_position=True,
    use_transitions=True, use_gru=True, use_text_attention=True,
    use_sparse_selection=True, learnable_gate=True, checkpoint_chunks=False,
)
birs = dict(
    version="v9", geometry_mode=geometry_mode, num_groups=8, kmeans_iters=6,
    reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
    reference_confidence_threshold=0.2, model_dim=128, num_heads=4,
    chunk_size=32, permutations=2, detach_inputs=False, checkpoint_chunks=False,
    rescale_queries=True, calibrate_crs=True, center_by_cluster=True,
    bce_loss_weight=1.1, binding_loss_weight=0.01, negative_topk=8,
)

pipeline = [
    dict(type="LoadAerialVGAnnotations", max_token=max_token,
         use_auxiliary_boxes=False, use_teacher_boxes=False),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375]),
    dict(type="DefaultFormatBundle"),
    dict(type="CollectData",
         keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"],
         meta_keys=["filename", "expression", "ori_shape", "img_shape", "pad_shape",
                    "scale_factor", "refer_target_index", "empty"]),
]
data = dict(
    samples_per_gpu=8,
    workers_per_gpu=4,
    train=dict(type=dataset_type, which_set="train", pipeline=pipeline,
               imgsfile=data_root + "/JPEGImages",
               annsfile=data_root + "/annotation/vg_train_odvg.jsonl"),
    val=dict(type=dataset_type, which_set="val", pipeline=pipeline,
             imgsfile=data_root + "/JPEGImages",
             annsfile=data_root + "/annotation/vg_val_odvg.jsonl"),
    test=dict(type=dataset_type, which_set="test", pipeline=pipeline,
              imgsfile=data_root + "/JPEGImages",
              annsfile=data_root + "/annotation/vg_test_odvg.jsonl"),
)

det_loss_weight = 0.1
refer_loss_weight = 1.0
model = dict(
    type="MIXRefUniModel_OMG",
    vis_enc=dict(type="BEIT3", img_size=img_size, patch_size=16, vit_type="base",
                 drop_path_rate=0.1, vocab_size=64010, freeze_layer=-1,
                 freeze_beit3=freeze_beit3, vision_embed_proj_interpolate=False,
                 pretrain="pretrain_weights/beit3_base_patch16_224.zip"),
    lan_enc=None,
    fusion=None,
    head=dict(
        type="REFHead", input_channels=768, hidden_channels=256, num_queries=num_queries,
        detr_loss=dict(criterion=dict(loss_class=1.0, loss_bbox=5.0, loss_giou=2.0),
                       matcher=dict(cost_class=1.0, cost_bbox=5.0, cost_giou=2.0)),
        loss_weight=dict(mask=dict(dice=1.0, bce=1.0, nt=0.2, neg=0),
                         bbox=0.1, allbbox=det_loss_weight, refer=refer_loss_weight),
        MTD=dict(K=250), enable_grab=False, enable_mask=False,
        detector_topk=detector_topk, enable_bcem=enable_bcem, bcem=bcem,
        enable_birs=enable_birs, birs=birs,
    ),
    post_params=dict(score_weighted=False, mask_threshold=0.5, score_threshold=0.7,
                     with_nms=False, with_mask=False),
    process_visual=False,
)

lr = 0.0004
backbone_lr = 0.00004
grad_norm_clip = 0.15
use_fp16 = False
optimizer_config = dict(type="Adam", lr=lr, lr_vis_enc=backbone_lr, lr_lan_enc=lr,
                        betas=(0.9, 0.98), eps=1e-9, weight_decay=0, amsgrad=True)
scheduler_config = dict(type="MultiStepLRWarmUp", warmup_epochs=2,
                        decay_steps=[24, 32], decay_ratio=0.1, max_epoch=36)

log_interval = 50
log_level = "INFO"
swanlab = dict(mode="online", project="propvg", init_timeout=30,
               finish_wait=1, stats_interval=30)
save_interval = -1
resume_from = None
load_from = None
finetune_from = None
evaluate_interval = 1
start_evaluate_epoch = 0
start_save_checkpoint = 0
start_test = None  # 每轮验证，训练结束后用最佳 val checkpoint 测试。
