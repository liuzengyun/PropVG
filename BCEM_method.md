# 背景上下文嵌入的候选增强模块（BCEM-8rays）
# Background Context-Embedded Query Enhancement Module

> 更新：2026-12-07。按组内论文“问题分析 → 模块动机 → 方法概述 → 公式与解释”的方式整理，聚焦最终采用的 **8 射线、4 个距离阶段、3 维方向—距离几何**。中英文共用公式，内容对应实际代码，不代替实验验证。代码类名仍为 `BackgroundContextEnhancement`。
>
> 历史扇区、16 射线、9 维几何及详细实现记录完整保存在 [旧版文档](docs/archive/methods_before_20261207/BCEM_method.md)。本次仅整理文档，没有修改网络、训练或推理。

## 1. Introduction 对应内容 / Motivation for the Introduction

### 中文

航拍视觉定位旨在根据自然语言描述，在大范围航拍图像中确定目标的位置。由于航拍场景中的目标通常较小，同类实例在颜色、轮廓等方面又具有较高相似性，仅依赖候选目标的局部属性难以充分消除定位歧义。与此同时，道路、建筑、绿化区域及其他周围内容能够描述目标所处的环境，为判断候选是否符合完整描述提供补充依据。现有视觉—语言表示已经能够隐式编码上下文，但仍有必要进一步探索如何围绕每个候选，显式组织和选择与表达相关的空间上下文。

考虑到有用的上下文分布在候选周围不同方向和不同距离处，本文设计背景上下文嵌入的候选增强模块（BCEM）。具体而言，以候选为中心设置八个方向的射线，将候选框边界至图像边界之间的环境划分为由近及远的多个阶段，通过稀疏采样获得各阶段的视觉观测；随后联合方向与距离信息编码阶段内容，并通过有序转移建模描述沿途的环境变化。在完整文本的引导下，模块读取相关证据并自适应选择方向，最终以门控残差的方式增强候选特征，为后续视觉定位提供显式的场景上下文依据。

### English

Aerial visual grounding aims to localize an object in a large aerial image according to a natural-language expression. Objects in aerial scenes often occupy only a small number of pixels, while instances of the same category can exhibit highly similar colors and shapes. Consequently, local object attributes alone may be insufficient to resolve grounding ambiguity. Surrounding roads, buildings, vegetation, and other scene content provide complementary evidence about the environment in which a candidate appears. Although existing vision–language representations can implicitly encode context, explicitly organizing and selecting expression-relevant spatial context around each candidate remains useful.

To this end, we design a Background Context-Embedded Query Enhancement Module (BCEM), considering that informative context occurs at different directions and distances from a candidate. Eight directional rays are established around each candidate, and the region between the candidate boundary and the image boundary is divided into near-to-far stages for sparse visual sampling. Stage content is encoded together with direction and distance, while ordered transitions describe environmental changes along each ray. Guided by the complete expression, the module reads relevant evidence and adaptively selects directional paths. The resulting context is injected through a gated residual to provide explicit scene evidence for subsequent grounding.

## 2. 方法概述与符号 / Method Overview and Notation

**中文。** 图像和文本经 BEiT-3 编码，图像表示经 SimFPN 和检测解码器生成候选。BCEM 位于定位分支 `refer_adapter` 之后、BIRS v9 / CRS 之前，读取最高分辨率的检测视觉图，不改变预测框，也不重新运行检测解码器。“背景上下文”指**当前候选框外的上下文**，可以包含其他物体；最终方案 `avoid_foreground=False`，不等同于纯背景分割。

**English.** Image and text representations are extracted by BEiT-3, and proposals are generated through SimFPN and the detection decoder. BCEM is placed after the grounding `refer_adapter` and before BIRS v9 / CRS. It reads the highest-resolution detection feature map without changing boxes or rerunning the detection decoder. Background context denotes context outside the current candidate box and may include other objects. The selected `avoid_foreground=False` setting is not pure-background segmentation.

| 符号 / Symbol | 维度 / Shape | 含义 / Meaning |
|---|---|---|
| $V$ | $B\times C\times H_v\times W_v$ | 最高分辨率检测视觉图 / Highest-resolution detection feature map |
| $Q,b$ | $B\times N\times C$, $B\times N\times4$ | 适配后的候选及有效图像归一化 cxcywh 框 / Adapted queries and valid-image-normalized boxes |
| $T$ | $B\times L\times C$ | 完整表达的上下文 token / Contextual tokens of the complete expression |
| $C,D$ | $256,128$ | 主特征与上下文维度 / Main and context dimensions |
| $M,S,P$ | $8,4,4$ | 射线、阶段、每阶段采样点数 / Rays, stages, samples per stage |
| $H_a$ | $4$ | 文本读取注意力头数 / Attention heads |

$N$ 是实际进入定位分支的候选数，未筛选时 AerialVG 常用 256。$H_v,W_v$ 以实际特征图为准。文本来自现有多模态编码和语言投影，不新增外部文本模型；候选也不是严格分离的纯外观表示。以下省略 batch 下标。

Here, $N$ is the actual grounding candidate count, commonly 256 for unfiltered AerialVG. Feature-map dimensions follow the actual input. Text comes from the existing multimodal encoder and language projection, and candidate features are not strictly appearance-only. The batch index is omitted below.

## 3. 方法细节 / Method

### 3.1 候选中心的方向与远近组织 / Candidate-Centered Directional and Radial Organization

**中文：操作与目的。** 将框转换为有效图像像素坐标，记中心为 $c_j$、宽高为 $s_j=(w_j,h_j)$。从上方起顺时针设置八个单位方向，并沿每个方向计算框边界与图像边界交点。目的在于保留上下文相对候选的空间位置，避免将不同方向的内容直接混合。

**English: operation and purpose.** Boxes are expressed in valid-image pixel coordinates, with center $c_j$ and size $s_j=(w_j,h_j)$. Eight unit directions are arranged clockwise from upward. Ray intersections with the candidate and image boundaries define the observable interval, retaining directional distinctions rather than immediately mixing the surroundings.

$$
\theta_m=-\frac{\pi}{2}+\frac{2\pi m}{M},\qquad
u_m=[\cos\theta_m,\sin\theta_m],\quad m=0,\ldots,M-1.
\tag{B1}
$$

$$
r^{box}_{jm}=\min_{a:|u_{ma}|>0}\frac{s_{ja}/2}{|u_{ma}|},\qquad
r^{img}_{jm}=\min_{a:|u_{ma}|>0}\frac{\delta_{jma}}{|u_{ma}|},\qquad
\ell_{jm}=\max(r^{img}_{jm}-r^{box}_{jm},0).
\tag{B2}
$$

$a\in\{x,y\}$，$\delta_{jma}$ 是中心到相应图像边界的轴向距离。与射线平行的坐标轴不限制交点。没有框外长度的方向不会产生有效观测。

Here, $\delta_{jma}$ is the axial distance to the corresponding image boundary. An axis parallel to a ray does not constrain its intersection. Rays with no available outside-box interval yield no valid observations.

### 3.2 四阶段稀疏采样与有效性 / Four-Stage Sparse Sampling and Validity

**中文：操作与目的。** 以 $\rho=[0,0.1,0.25,0.5,1]$ 划分四个阶段，每阶段均匀设置四个中点 anchor。近处阶段较窄，远处阶段较宽，在有限观测下兼顾近邻细节和远处环境。所有点均位于中心射线，没有横向偏移，也不是完整扇区面积池化。

**English: operation and purpose.** Boundaries $\rho=[0,0.1,0.25,0.5,1]$ define four stages, each containing four uniformly spaced midpoint anchors. Narrow near stages and wider far stages allocate limited observations across local details and distant surroundings. Anchors lie on the ray centerline, without lateral offsets or full-sector pooling.

$$
\xi_{sp}=\rho_{s-1}+\frac{p-1/2}{P}(\rho_s-\rho_{s-1}),\qquad
x_{jmsp}=c_j+\big(r^{box}_{jm}+\ell_{jm}\xi_{sp}\big)u_m.
\tag{B3}
$$

$s=1,\ldots,4$，$p=1,\ldots,4$。将视觉图通过无偏置 $1\times1$ 卷积投影为 128 通道，使用 padding 画布尺寸映射采样坐标，以免混淆有效图像与补齐画布：

For $s=1,\ldots,4$ and $p=1,\ldots,4$, a bias-free $1\times1$ convolution projects the visual map to 128 channels. Sampling coordinates use the padded canvas dimensions to avoid confusing valid-image and padded coordinates:

$$
\widehat V=\operatorname{Conv}_{1\times1}(V),\quad
g(x)=\left[\frac{2x_x}{W_{pad}}-1,\frac{2x_y}{H_{pad}}-1\right],\quad
v_{jmsp}=\operatorname{Bilinear}(\widehat V,g(x_{jmsp})).
\tag{B4}
$$

采样采用 `align_corners=False`。padding 特征在投影前后均置零。有效标记 $\mu_{jmsp}$ 要求点位于有效图像内、当前框外，插值有效区域支持不低于 $1-10^{-6}$，且框尺寸、中心与射线区间有效。每段至少两个有效点；视觉观测和有效点中心计算为：

Sampling uses `align_corners=False`, and padding features are zeroed before and after projection. A validity indicator requires an in-image, outside-box point with valid interpolation support of at least $1-10^{-6}$, as well as valid box/ray geometry. Each stage needs at least two valid points:

$$
n_{jms}=\sum_p\mu_{jmsp},\quad m_{jms}=\mathbf1[n_{jms}\ge2],\quad
f_{jms}=\operatorname{LN}\left(\frac{\sum_p\mu_{jmsp}v_{jmsp}}{\max(n_{jms},1)}\right),\quad
a_{jms}=\frac{\sum_p\mu_{jmsp}x_{jmsp}}{\max(n_{jms},1)}.
\tag{B5}
$$

无效段置零并屏蔽，避免将补齐区域或无效框解释为环境证据。双线性插值及骨干感受野仍可能包含前景信息。

Invalid stages are zeroed and masked to exclude padding and invalid-box evidence. Bilinear support and backbone receptive fields may still contain foreground information.

### 3.3 视觉与方向—距离联合编码 / Joint Visual and Direction–Distance Encoding

**中文：操作与目的。** 相同的环境内容出现在不同方向或距离时，可能对应不同的描述条件。因此编码候选中心到有效采样点中心的单位方向及短边归一化距离；不附加绝对坐标、框宽高或覆盖率。

**English: operation and purpose.** The same environmental content at different directions or distances may satisfy different linguistic conditions. The valid sample centroid is encoded using its unit direction and short-side-normalized distance from the candidate center, without absolute coordinates, box size, or coverage.

$$
o_{jms}=\frac{a_{jms}-c_j}{\min(H,W)},\quad r_{jms}=\|o_{jms}\|_2,\quad
p_{jms}=\left[\frac{o_{jms,x}}{\max(r_{jms},\epsilon)},
\frac{o_{jms,y}}{\max(r_{jms},\epsilon)},\log(1+r_{jms})\right]\in\mathbb R^3,
\tag{B6}
$$

$$
z_{jms}=\operatorname{LN}\big(\phi_z([f_{jms};\phi_p(p_{jms})])\big)+e_{node}.
\tag{B7}
$$

$\epsilon=10^{-6}$，$\phi$ 为带 GELU 的两层 MLP，分号表示拼接。$\phi_p:3\rightarrow128$，$\phi_z:256\rightarrow128$；$e_{node}$ 为共享的观测类型向量。无效项在加类型向量后再次屏蔽。这里是**中心距离**，不是到框边界的距离。

Here, $\phi$ denotes a two-layer MLP with GELU, and the semicolon denotes concatenation. The shared vector $e_{node}$ identifies observation evidence. Invalid entries are masked again after adding the type embedding. The distance is measured from the candidate center, not the box boundary.

### 3.4 相邻变化与径向顺序 / Adjacent Changes and Radial Order

**中文：操作与目的。** 为显式表示“近处道路、远处建筑”等环境变化，对相邻阶段保留两个视觉端点、视觉差和两端几何，再用共享 GRU 累积变化。保留端点避免仅使用差值丢失内容。

**English: operation and purpose.** To describe changes such as a nearby road followed by a farther building, adjacent stages retain both visual endpoints, their difference, and endpoint geometry. A shared GRU accumulates these changes. Keeping both endpoints avoids losing content when using differences alone.

$$
\psi_{jms}=\phi_{pair}([p_{jms};p_{jm,s+1}]),\quad
v^{tr}_{jms}=\phi_{tr}([f_{jms};f_{jm,s+1};f_{jm,s+1}-f_{jms};\psi_{jms}]).
\tag{B8}
$$

$$
\eta_{jms}=m_{jms}m_{jm,s+1},\quad h_{jm0}=0,\quad
h_{jms}=\eta_{jms}\operatorname{GRUCell}(v^{tr}_{jms},h_{jm,s-1}),\quad s=1,2,3,
\tag{B9}
$$

$$
\widehat h_{jms}=\eta_{jms}(h_{jms}+\psi_{jms}+e_{tr}),\quad
\mathcal E_{jm}=[z_{jm1},\ldots,z_{jm4},\widehat h_{jm1},\ldots,\widehat h_{jm3}].
\tag{B10}
$$

$\phi_{pair}:6\rightarrow128$，$\phi_{tr}:512\rightarrow128$，GRU 状态为 128 维。参数跨候选和射线共享，状态独立；无效转移清零状态，避免跨缺失观测续接。每条射线保留 **4 个观测与全部 3 个转移状态**，每个候选共 56 个证据。

The geometry-pair MLP maps 6 to 128 dimensions; the transition MLP maps 512 to 128. GRU parameters are shared but states are independent across candidates and rays. Invalid transitions reset the state. Four observations and all three transition states are retained per ray, yielding 56 evidence tokens per candidate.

### 3.5 完整文本读取场景证据 / Reading Scene Evidence with the Full Expression

**中文：操作与目的。** 不人工拆分文本。有效文本 token 作为 Query，56 个证据作为 Key/Value，经四头注意力读取。加入可学习 Key、零 Value 的 null，允许不读取上下文，而不被迫使用无关证据。

**English: operation and purpose.** Without manually parsing the expression, valid text tokens query the 56 evidence tokens through four-head attention. A null option with a learned key and zero value permits abstention from context.

$$
a^h_{j\ell e}=\operatorname{softmax}_{e\in\mathcal E_j\cup\{\varnothing\}}
\frac{Q_h(T_\ell)K_h(E_{je})^\top}{\sqrt{32}},\qquad V_h(E_{j\varnothing})=0.
\tag{B11}
$$

无效证据和 padding 文本不参与有效汇总。先平均有效文本位置，再将证据权重按方向相加、按头平均：

Invalid evidence and padded text positions are excluded from valid aggregation. Attention is averaged over valid tokens, summed within each ray, and averaged across heads:

$$
\bar a^h_{je}=\frac1{|\mathcal L|}\sum_{\ell\in\mathcal L}a^h_{j\ell e},\quad
A_{jm}=\frac1{H_a}\sum_h\sum_{e\in\mathcal E_{jm}}\bar a^h_{je},\quad
A_{j\varnothing}=\frac1{H_a}\sum_h\bar a^h_{j\varnothing}.
\tag{B12}
$$

此平均汇总的是逐词读取结果，不是先把文本压成一个句子向量再做注意力。

The average aggregates token-wise reads; attention is not computed from a single pooled sentence query.

### 3.6 稀疏方向选择与条件内容汇聚 / Sparse Direction Selection and Conditional Aggregation

**中文：操作与目的。** 描述可能需要不同数量的方向。对八个方向及 null 的相关性做 sparsemax，以产生精确零权重，而非固定选择若干条射线。

**English: operation and purpose.** Expressions can require different numbers of directions. Sparsemax permits exact zero weights for the eight rays and null, rather than selecting a fixed number of paths.

$$
\alpha_j=\operatorname{sparsemax}(2[A_{j1},\ldots,A_{j8},A_{j\varnothing}]),\qquad
\operatorname{sparsemax}(x)=\arg\min_{p\ge0,\,\sum p=1}\|p-x\|_2^2.
\tag{B13}
$$

无效方向被排除；系数 2 是固定实现设置，不保证特定稀疏数量。保留每条路径的原多头内容贡献：

Invalid rays are excluded. The fixed factor two does not guarantee a particular number of active rays. Each ray retains its original multi-head content contribution:

$$
C_{jm}=W_O\operatorname{Concat}_h\left(\sum_{e\in\mathcal E_{jm}}\bar a^h_{je}V_h(E_{je})\right),\qquad
e_j=\sum_{m=1}^8\alpha_{jm}\frac{C_{jm}}{\max(A_{jm},10^{-12})}.
\tag{B14}
$$

$C_{jm}$ 已包含原注意力质量，先除以 $A_{jm}$ 再乘新的稀疏权重，可避免重复加权。null 不提供视觉内容。关闭稀疏选择时，用原相关性质量恢复普通文本注意力读取。

Since $C_{jm}$ already includes its attention mass, division by $A_{jm}$ before applying the sparse weight avoids double weighting. Null contributes no visual content. Using original relevance masses recovers the ordinary attention read when sparse selection is disabled.

### 3.7 门控残差增强 / Gated Residual Enhancement

**中文：操作与目的。** 路径选择决定“用哪些上下文”，候选门控决定“用多少”。候选、汇聚上下文及有效文本均值共同生成门控，以残差保留原特征并注入补充证据。

**English: operation and purpose.** Path selection determines which context to use; the candidate gate determines how much to inject. The candidate, aggregated context, and valid-token mean jointly predict a gate, preserving the original feature through a residual.

$$
\bar T=\frac1{|\mathcal L|}\sum_{\ell\in\mathcal L}T_\ell,\quad
g_j=\sigma(\phi_g([q_j;e_j;\bar T])),\quad
q_j^{ctx}=q_j+\lambda_{ctx}g_jW_{ctx}e_j,\quad\lambda_{ctx}=0.1.
\tag{B15}
$$

门控为 $640\rightarrow128\rightarrow1$，$W_{ctx}:128\rightarrow256$ 无偏置。$g_j$ 是使用权重，不是正确概率。无有效上下文、无有效文本或全部真实方向被放弃时，严格返回 $q_j$。固定系数 0.1 不保证修正范数仅占原特征的 10%。

The gate has dimensions $640\rightarrow128\rightarrow1$, and $W_{ctx}$ is bias-free. The gate is a usage weight, not a correctness probability. The original query is returned exactly when context/text is unavailable or every real path is rejected. The factor 0.1 does not impose a ten-percent relative-norm bound.

## 4. 整体数据流 / Overall Dataflow

```text
BEiT-3 + SimFPN + detection decoder
  ├─ V [B,256,Hv,Wv] → 1×1 projection → [B,128,Hv,Wv]
  ├─ adapted Q [B,N,256], predicted boxes [B,N,4]
  └─ complete expression T [B,L,256]
                    ↓
8 rays × 4 stages × 4 anchors → coordinates [B,N,8,4,4,2]
bilinear observations [B,N,8,4,4,128]
valid-point mean + LN → stage visuals [B,N,8,4,128]
direction–distance [B,N,8,4,3] → position MLP → 128 channels
                    ↓
stage tokens [B,N,8,4,128]
adjacent changes [B,N,8,3,128] → shared GRU
4 observations + 3 states → evidence [B,N,8,7,128]
flatten → [B,N,56,128]; add null → 57 attention slots
                    ↓
text-to-evidence attention [B,N,4,L,57]
direction relevance + null [B,N,9] → sparsemax
context [B,N,128] → gate [B,N,1] → residual
                    ↓
Qctx [B,N,256] → optional BIRS v9 → one CRS → scores [B,N,1]
```

**中文。** 每候选最多 128 个采样位置，进入文本注意力的是 56 个证据加 null。GRU 在每条射线内处理三个相邻变化，不将所有方向串成一个序列。输出仍是 256 维候选特征，不输出背景框或背景分割。

**English.** Each candidate has at most 128 anchor locations and 56 evidence tokens plus null for text reading. The GRU handles three adjacent changes within each ray, not a sequence spanning all directions. The output remains a 256-dimensional candidate feature, not background boxes or segmentation.

## 5. 监督、梯度与模块分工 / Supervision, Gradients, and Module Roles

**中文。** BCEM 不新增独立损失。最终定位监督通过 CRS，以及启用时的 BIRS v9，训练其视觉投影、位置网络、GRU、文本读取和门控。采样框、坐标和有效性判断停止梯度，视觉图、候选及文本特征保持可微；不会通过采样坐标直接回归框，但共享前序参数仍可能受到定位梯度影响。

**English.** BCEM introduces no separate loss. Final grounding supervision trains its projection, geometry networks, GRU, reader, and gate through CRS and optional BIRS v9. Sampling boxes, coordinates, and validity decisions are detached; visual, candidate, and text features remain differentiable. It does not directly regress boxes through sampling coordinates, although shared upstream parameters may receive grounding gradients.

$$
\mathcal L=\mathcal L_{base}\quad\text{(BCEM only)},\qquad
\mathcal L=\mathcal L_{base}^{v9}+\mathcal L_{bind}\quad\text{(BCEM + BIRS v9)}.
\tag{B16}
$$

$\mathcal L_{base}^{v9}$ 的定位 BCE 倍率见 [BIRS 方法](BIRS_method.md)。BCEM 不需要背景、分割或词—点对应标注。teacher / 辅助 GT 属于独立的检测监督设置。BCEM 汇聚框外场景观测；BIRS 检验参考物语义与位置的绑定，不用 BCEM anchor 构造参考池。

The v9 grounding BCE multiplier is specified in the BIRS document. BCEM requires no background, segmentation, or token-to-anchor labels. Teacher/auxiliary boxes are independent detection-supervision choices. BCEM aggregates scene observations; BIRS evaluates reference semantic–geometric binding without constructing its reference pool from BCEM anchors.

## 6. 实现、配置与验证边界 / Implementation, Configuration, and Validation Boundaries

| 项目 / Item | 当前设置 / Selected setting |
|---|---|
| 模块 / Module | `propvg/models/heads/background_context.py` |
| 接入 / Integration | `REFHead._enhance_background`，读取 `visuals[0]` / reads `visuals[0]` |
| 采样 / Sampling | `sampling_mode="ray"`, `num_rays=8`, `ray_lateral_offset=0` |
| 阶段 / Stages | `radial_edges=(0,.1,.25,.5,1)`, `radial_samples=4`, `min_valid_points=2` |
| 几何 / Geometry | `geometry_mode="direction_distance"`，阶段 3 维、相邻位置 6 维 / 3-D stage, 6-D pair input |
| 主机制 / Components | `use_position/use_transitions/use_gru/use_text_attention/use_sparse_selection/learnable_gate=True` |
| 前景避让 / Foreground avoidance | `avoid_foreground=False`，与选定实验一致 / follows the selected experiment |
| 执行 / Execution | `chunk_size` 分候选批；`checkpoint_chunks` 控制激活重算 / candidate batching and activation checkpointing |
| 关闭 / Disabled | `enable_bcem=False` 不构建 BCEM / does not construct BCEM |

**可选前景避让。** `avoid_foreground=True` 时，原检测头前景置信度 Top-64 框形成排除区域；命中的点在原方向、原阶段内移到最近合法空隙，无合法位置则失效，重复点只计一次，并更新实际几何。此开关不新增参数或损失，但改变观测分布。完整规则留在旧版文档；不是本文选定 False 实验的组成部分。

**Optional foreground avoidance.** Original-detector Top-64 boxes define exclusion regions. Blocked anchors move to the nearest feasible location within the original ray and stage; infeasible/duplicate points are invalidated and geometry is updated. This changes observations despite adding no parameters or losses. It is not part of the selected False-setting experiment.

**诊断接口。** `bcem_direction_weights`、`bcem_text_sector_attention`、`bcem_valid_regions`、`bcem_valid_transitions`、`bcem_null_weight`、`bcem_background_weight`、`bcem_residual_ratio` 分别记录方向选择、词—方向读取、有效阶段/转移、null、候选门控及实际修正幅度，用于离线分析而非新增监督。

**Diagnostics.** These interfaces expose ray selection, token-to-ray attention, valid stages/transitions, null usage, candidate gating, and correction magnitude for offline analysis rather than supervision.

**写作边界。** 不宣称基线没有上下文、射线必然覆盖所有参考物、采样是纯背景或注意力等于真实词语解释。方向、距离、转移、文本选择和门控的贡献需要各自消融。类构造函数仍保留历史缺省路径，论文设置应按实验归档配置说明，而不是按类默认值推断。

**Writing boundaries.** Do not claim that the baseline has no context, every reference is covered, samples are pure background, or attention proves a linguistic explanation. Direction, distance, transitions, textual selection, and gating require separate ablations. Report the archived experimental configuration rather than inferring settings from historical constructor defaults.
