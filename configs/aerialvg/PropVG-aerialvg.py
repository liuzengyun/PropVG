_base_ = ["../_base_/misc.py"]
# Register the dataset-local components when this config is loaded.  This
# keeps the original train.py usable for both single- and multi-GPU runs.
from propvg.datasets.aerialvg import AerialVG  # noqa: F401
from propvg.datasets.aerialvg_pipeline import LoadAerialVGAnnotations  # noqa: F401
del AerialVG, LoadAerialVGAnnotations

work_dir = "/media/vision/lzy/PropVG/work_dir/aerialvg/PropVG-birs9"

#######################################################################################
#######################################################################################

# BIRS: 关闭时旧 CRS、Grab、BCEM 及其权重加载行为保持不变。
# v1：第一版，所有有效候选按外观聚类，簇内原型/中心化，全局重排。
# v2：第二版，CRS Top-N共用原型，只在Top-N内部重排（保留全候选BCE修复）。
# v3：聚类自适应Top-N + 稀疏关系读取 + 显式重绑定对照，仅输出Top-N。
# v4：竞争式CF监督 + 参考软读取 + 防泄漏过滤 + 聚焦位置干预。
# v5：置信度>0.2后取最近最多4个零重叠参考、三项关系编码、文本稀疏筛选；保留v3两项BCE。
# v6：事实定位BCE + 反事实辅助 + 可学习概率融合；全部新增损失与CRS/前序隔离。
# v7：v5评分器移除候选外观直接输入；新增同簇正负绑定排序，联合训练。
# v8：仅恢复v7评分器的候选外观输入；候选+参考+几何，无乘积项，损失不变。
# v9：CRS前绑定，自身缩放+CRS内部句子/词级融合；全候选原BCE+绑定排序。
# v10：真实关系汇聚特征残差注入，非负分差门控；其余检索/损失/CRS调节沿用v9。
enable_birs = True
# 两模块均仅编码单位方向(x,y)和log(1+短边归一化中心距离)。
# 旧配置缺省为legacy；复测旧9维模型时将此项设为"legacy"。
geometry_mode = "direction_distance"
birs_version = "v9"  # "v1" ... "v10"；选择版本并设置enable_birs=True。
birs_num_groups = 8  # v1/v3/v4/v5/v7/v8/v9/v10使用；不是只保留得分最高的一簇。
birs = dict(version=birs_version, geometry_mode=geometry_mode, target_topn=5,
            num_groups=birs_num_groups, kmeans_iters=6,  # 仅v1使用。
            reference_topk=64, duplicate_iou=0.8,
            model_dim=128, num_heads=4, chunk_size=32,
            initial_strength=0.1, max_strength=2.0,
            final_loss_weight=1.0, binding_loss_weight=0.1,
            negative_topk=8, detach_inputs=False)
if birs_version == "v3":
    # 对齐20261118_084936归档v3：CRS BCE=1、融合BCE=0.5，无CF损失/软混合。
    birs = dict(version="v3", geometry_mode=geometry_mode, num_groups=birs_num_groups, kmeans_iters=6,
                seed_topk=3, min_targets=5, max_targets=32,
                reference_topk=64, duplicate_iou=0.8,
                model_dim=128, num_heads=4, chunk_size=8,
                permutations=2, initial_strength=0.1, max_strength=2.0,
                final_mix=0.5, detach_inputs=False, checkpoint_chunks=True,
                cf_loss_weight=0.0, attention_soft_mix=0.0)
if birs_version == "v4":
    # v4独立策略：原CRS BCE=1，融合BCE=0.5，竞争式CF=0.1。
    birs = dict(version="v4", geometry_mode=geometry_mode, num_groups=birs_num_groups, kmeans_iters=6,
                seed_topk=3, min_targets=5, max_targets=32,
                reference_topk=64, duplicate_iou=0.8,
                model_dim=128, num_heads=4, chunk_size=8,
                permutations=2, initial_strength=0.1, max_strength=2.0,
                final_mix=0.5, detach_inputs=False, checkpoint_chunks=True,
                cf_loss_weight=0.1, cf_margin=0.2, cf_negative_topk=8,
                cf_positive_iou=0.5, attention_soft_mix=0.1,
                reference_coverage=0.5, semantic_difference=0.05,
                control_reference_topk=4)

if birs_version == "v5":
    birs = dict(version="v5", geometry_mode=geometry_mode, num_groups=birs_num_groups, kmeans_iters=6,
                beta_multiplier=1.0,
                seed_topk=3, min_targets=5, max_targets=32,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,  # Strict confidence filtering BEFORE nearest-neighbour selection.
                use_pair_product=False,  # [target, reference, geometry]: 384->128; keep sparse weighted pooling.
                allow_null=False,  # 有合法邻居必须读取；True仅用于复测旧v5模型。
                model_dim=128, num_heads=4, chunk_size=8,
                permutations=2, initial_strength=0.5, max_strength=200,
                final_mix=0.5, detach_inputs=False, checkpoint_chunks=True)

if birs_version in ("v7", "v8"):
    # 共用完全相同的参数；v8只恢复候选外观输入，不截断梯度。
    birs = dict(version=birs_version, geometry_mode=geometry_mode, num_groups=birs_num_groups, kmeans_iters=6,
                beta_multiplier=1.0, seed_topk=3, min_targets=5, max_targets=32,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2, use_pair_product=False, allow_null=False,
                model_dim=128, num_heads=4, chunk_size=8,
                permutations=2, initial_strength=0.5, max_strength=200,
                final_mix=0.5, detach_inputs=False, checkpoint_chunks=True,
                binding_loss_weight=0.05,  # 0关闭新增损失；0.1/0.5/1可做消融。
                negative_topk=8)

if birs_version == "v9":
    birs = dict(version="v9", geometry_mode=geometry_mode,
                num_groups=birs_num_groups, kmeans_iters=6,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,
                model_dim=128, num_heads=4, chunk_size=8, permutations=2,
                detach_inputs=False, checkpoint_chunks=True,
                rescale_queries=True,  # (1+tanh(同簇中心化分差))*自身query，不注入参考向量。
                calibrate_crs=True,  # 分差进入CRS内部句子/词级融合权重；gamma从0学习。
                center_by_cluster=True,  # 同簇有效竞争者均值中心化，不除标准差。
                bce_loss_weight=1.5,  # 仅v9：最终定位BCE乘数，实际权重=loss_weight.refer×此值。
                binding_loss_weight=0.01, negative_topk=8)

if birs_version == "v10":
    birs = dict(version="v10", geometry_mode=geometry_mode,
                num_groups=birs_num_groups, kmeans_iters=6,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,
                model_dim=128, num_heads=4, chunk_size=8, permutations=2,
                detach_inputs=False, checkpoint_chunks=True,
                use_cf_gate=True,  # 非负sigmoid(同簇中心化分差)；False用固定0.5作门控消融。
                calibrate_crs=True, center_by_cluster=True,  # 与v9一致，可单独消融。
                bce_loss_weight=1.0, binding_loss_weight=0.1, negative_topk=8)

if birs_version == "v6":
    birs = dict(version="v6", geometry_mode=geometry_mode, num_groups=birs_num_groups, kmeans_iters=6,
                seed_topk=3, min_targets=5, max_targets=32,
                reference_topk=64, duplicate_iou=0.8, neighbour_topk=4,
                reference_confidence_threshold=0.2,  # Strict >0.2 FIRST, then nearest max 4; never refill.
                use_pair_product=False,  # [target, reference, geometry]: 384->128; keep sparse weighted pooling.
                allow_null=False, model_dim=128, num_heads=4, chunk_size=8,
                permutations=2, detach_inputs=True, checkpoint_chunks=True,
                scoring_objective="factual", ranking_mode="fusion",  # crs / factual / fusion；同一份新权重可对照。
                factual_loss_weight=1.0, cf_aux_loss_weight=0.1,
                enable_factual_fusion=True, fusion_loss_weight=1.0, fusion_initial_probability=0.05,
                # Candidate gate reads detached [factual support, CF drop, CRS logit].
                # GT error advantage trains the gate; fusion BCE trains only the relation scorer.
                fusion_gate_mode="candidate", gate_loss_weight=0.1,
                ranking_negative_topk=8, supervision_mode="iou",
                start_after_epoch=20, separate_gradient_clip=True,
                isolate_upstream=True)
    # 原CRS BCE=1不变；事实BCE=1、反事实辅助=0.1、融合BCE=1只训练关系评分器。
    # 门控监督=0.1只训练候选级门控；融合BCE不训练门控。
    # isolate_upstream强制全部输入截断、分组裁剪，禁止CRS后损失影响前序网络。

#######################################################################################
#######################################################################################

# 背景信息嵌入的候选增强模
# Candidate background enhancement before CRS; disable for the PropVG baseline.
enable_bcem = False
bcem_dict = dict(context_dim=128, num_heads=4, num_sectors=4,
                    avoid_foreground=True,  # True: 避让原检测器置信度Top64预测框；同方向同距离段就近重采样，无位置则丢弃。
                    geometry_mode=geometry_mode,
                    sampling_mode="ray", num_rays=8,
                    radial_edges=(0.0, 0.10, 0.25, 0.50, 1.0),
                    angular_samples=5, radial_samples=4,
                    min_valid_points=2,
                    context_strength=0.1, chunk_size=32,
                    use_position=True, use_transitions=True, use_gru=True,
                    use_text_attention=True, use_sparse_selection=True,
                    learnable_gate=True, checkpoint_chunks=True)

#######################################################################################
#######################################################################################

# AerialVG provides one referred target (regions[0]); optional additional
# region boxes serve only as proposal/teacher-style supervision.
# Select the AerialVG-specific validation branch in the training runner.
dataset = "AerialVG"
dataset_type = "AerialVG"
# Maximum observed AerialVG caption length is 55 SentencePiece tokens;
# 64 leaves room for BEiT3 BOS/EOS tokens without truncation.
max_token = 64

# Fix every controllable Python/NumPy/PyTorch/DataLoader random source.
strict_reproducibility = True

# False: supervise only regions[0] (the referring target).
# True: also use regions[1:] as DETR proposal detection targets.
use_auxiliary_gt = False
# True: keep regions[0] as the referring GT and append retained predictions
# from the configured teacher JSON as proposal-only detection supervision.
# Validation and test never load teacher predictions.
teacher = True
# The teacher file must match the configured training annotation records by
# sample_id and filename. Validation and test do not read it.
teacher_annsfile = "data/AerialVG/teacher_trainset.json"
# Maximum number of extra teacher boxes per training sample after refer-GT
# deduplication and teacher NMS. 0 uses only the original refer GT; None keeps
# every available teacher box. The current JSON contains exactly 5 raw boxes
# per sample, so values above 5 cannot add supervision with this file.
teacher_max_boxes = 5
teacher_max10 = True  # Filter teacher boxes whose clipped pixel area is >10x the original refer GT.
# Teacher predictions overlapping the exact refer GT at or above this IoU are
# discarded; the original refer GT remains the only target for that instance.
teacher_dedup_iou = 0.5
# Suppress lower-ranked teacher predictions which overlap another retained
# teacher prediction. This prevents duplicate pseudo targets for one object.
teacher_nms_iou = 0.5
if teacher and use_auxiliary_gt:
    raise ValueError("teacher and use_auxiliary_gt are mutually exclusive")
# False: fine-tune all BEiT-3 parameters with lr_vis_enc.
# True: freeze the complete BEiT-3 vision-language backbone.
freeze_beit3 = False

enable_grab=False
# Do not allocate segmentation-only modules; shared 512-channel FPN is unchanged.
enable_mask = False

# 可选：检测器仍输出/监督256个query，BCEM→CRS→BIRS仅处理检测置信度Top-K。
# False（旧配置缺省同样为False）保留原行为；不改变num_queries或检测损失。
# 若开启Grab，则在Grab保留的候选中取Top-K；BIRS参考池上限也限制到K。
enable_detector_topk = True
detector_topk = 64



img_size = 586
patch_size = 16
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375])

train_pipeline = [
    dict(type="LoadAerialVGAnnotations", max_token=max_token,
         use_auxiliary_boxes=use_auxiliary_gt, use_teacher_boxes=teacher),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(type="CollectData", keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"],
         meta_keys=["filename", "expression", "ori_shape", "img_shape", "pad_shape", "scale_factor", "refer_target_index", "empty"]),
]
val_pipeline = [
    dict(type="LoadAerialVGAnnotations", max_token=max_token,
         use_auxiliary_boxes=use_auxiliary_gt, use_teacher_boxes=False),
    dict(type="Resize", img_scale=(img_size, img_size), keep_ratio=True),
    dict(type="Pad", size=(img_size, img_size)),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="DefaultFormatBundle"),
    dict(type="CollectData", keys=["img", "ref_expr_inds", "text_attention_mask", "gt_bbox"],
         meta_keys=["filename", "expression", "ori_shape", "img_shape", "pad_shape", "scale_factor", "refer_target_index", "empty"]),
]

data = dict(
    samples_per_gpu=8,
    workers_per_gpu=16,
    train=dict(type=dataset_type, which_set="train", annsfile="data/AerialVG/annotation/vg_train_odvg.jsonl",
               imgsfile="data/AerialVG/images", pipeline=train_pipeline,
               teacher_annsfile=teacher_annsfile if teacher else None,
               teacher_dedup_iou=teacher_dedup_iou,
               teacher_nms_iou=teacher_nms_iou,
               teacher_max_boxes=teacher_max_boxes,
               teacher_max10=teacher_max10),
    val=dict(type=dataset_type, which_set="val", annsfile="data/AerialVG/annotation/vg_val_odvg.jsonl",
             imgsfile="data/AerialVG/images", pipeline=val_pipeline),
    test=dict(type=dataset_type, which_set="test", annsfile="data/AerialVG/annotation/vg_test_odvg.jsonl",
              imgsfile="data/AerialVG/images", pipeline=val_pipeline),
)

model = dict(
    type="MIXRefUniModel_OMG",
    vis_enc=dict(type="BEIT3", img_size=img_size, patch_size=patch_size, vit_type="base", drop_path_rate=0.1,
                 vocab_size=64010, freeze_layer=-1, freeze_beit3=freeze_beit3,
                 vision_embed_proj_interpolate=False,
                 # Load the base BEiT-3 weights only.  This is not a PropVG
                 # task checkpoint; the AerialVG detection/referring head is
                 # still initialized and trained from scratch.
                 pretrain="pretrain_weights/beit3_base_patch16_224.zip"),
    lan_enc=None,
    fusion=None,
    head=dict(type="REFHead", input_channels=768, hidden_channels=256, num_queries=256,
              detr_loss={"criterion": {"loss_class": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
                         "matcher": {"cost_class": 1.0, "cost_bbox": 5.0, "cost_giou": 2.0}},
              loss_weight={"mask": {"dice": 1.0, "bce": 1.0, "nt": 0.2, "neg": 0},
                           "bbox": 0.1, "allbbox": 0.1, "refer": 1.0}, MTD={"K": 250},
              enable_grab=enable_grab, enable_mask=enable_mask,
              enable_detector_topk=enable_detector_topk, detector_topk=detector_topk,
              enable_birs=enable_birs, birs=birs,
              enable_bcem=enable_bcem,
              bcem=bcem_dict),
    post_params={"score_weighted": False, "mask_threshold": 0.5, "score_threshold": 0.7,
                 "with_nms": False, "with_mask": False},
    process_visual=False,
)

grad_norm_clip = 0.15
use_fp16 = False
ema = False
lr = 0.0004
optimizer_config = dict(type="Adam", lr=lr, lr_vis_enc=0.00004, lr_lan_enc=lr,
                        betas=(0.9, 0.98), eps=1e-9, weight_decay=0, amsgrad=True)
scheduler_config = dict(type="MultiStepLRWarmUp", warmup_epochs=2, decay_steps=[24, 32], decay_ratio=0.1, max_epoch=36)
log_interval = 50
swanlab = dict(mode="online", project="propvg", init_timeout=30, finish_wait=1, stats_interval=30)
start_save_checkpoint = 0
# Keep the last 10 epoch snapshots, plus top1_best.pth and latest.pth.
save_interval = 1
max_keep_ckpts = 18
# finetune_from = "PropVG-grefcoco.pth"
base_birs_resume_from = None  # BASE完整epoch_20.pth：恢复优化器/LR，从第21轮继续；只新增BIRS。
# birs_restart_resume_from = "/media/vision/lzy/PropVG/work_dir/aerialvg/PropVG-birs6/20261127_152555+val_top1=61.54+val_top5=80.11+val_miou=53.85+test_top1=61.74+test_top5=80.22+test_miou=53.93/epoch_20.pth"  # 旧BIRS trained_steps=0时：恢复前序训练状态、重建当前v6；BCEM等配置须与源实验一致。
# resume_from = '/media/vision/lzy/PropVG/work_dir/aerialvg/PropVG-bcem8-void-bkg/20261130_151119/epoch_11.pth'
start_test = 27  # 1-based: test each epoch from 27, using the same GPUs as val; None/<=0 disables.
