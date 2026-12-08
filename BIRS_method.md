# 反事实推理驱动的目标定位模块（BIRS v9）
# Counterfactual Reasoning-Driven Target Grounding Module

> 更新：2026-12-07。本文聚焦最终采用的 **BIRS v9**，采用组内论文“问题分析 → 动机 → 方法概述 → 分步公式与解释”的写法。中文与英文共用公式，内容以当前实现为准。BIRS 为代码中的模块标识，本文不修改类名、配置或 checkpoint。
>
> v1–v8、v10、历史损失与复测说明完整保存在 [旧版文档](docs/archive/methods_before_20261207/BIRS_method.md)。本次只修改文档，没有删除任何历史版本的代码。

## 1. Introduction 对应内容 / Motivation for the Introduction

### 中文

航拍场景中通常存在大量类别相同、外观相似的目标，多个候选可能同时满足文本中的类别、颜色等局部属性描述。为确定待定位目标，还需要考察候选与周围参考物的空间配置。然而，观察到相关参考物或获得较高的关系匹配分数，并不直接说明网络充分利用了“哪个参考物位于哪个位置”的对应信息。例如，周围同时存在黑色车辆和红色车辆时，模型既需要识别这些物体，也需要判断它们是否分别出现在描述所要求的方向与距离。因此，有必要进一步检验参考物语义与相对几何的正确绑定能够提供多少额外定位支持。

为此，本文设计反事实推理驱动的目标定位模块。具体而言，首先依据候选表示构建相似候选分组，并为每个候选检索邻近且不重叠的前景参考物；随后联合候选特征、参考物特征及相对方向和距离，在完整文本引导下汇聚证据，获得真实对应的关系支持。进一步地，保持候选、文本、参考物语义及几何值集合不变，仅打乱参考物与几何位置之间的对应，利用共享评分器获得反事实支持。通过比较两种对应的支持差异，并在相似候选组内进行中心化，模块自适应调节候选自身表示及 CRS 内部的句级—词级匹配融合，从而将关系绑定依据融入最终定位过程。

### English

Aerial scenes often contain numerous objects of the same category with similar appearances. Multiple candidates may therefore satisfy local attributes such as category and color in an expression. Identifying the referent additionally requires examining the spatial configuration of surrounding references. However, observing relevant reference objects or obtaining a high relational matching score does not directly establish that the model uses which reference occupies which relative position. For example, when both a black vehicle and a red vehicle are present, grounding requires recognizing these objects and determining whether their respective directions and distances match the expression. It is therefore useful to assess the additional grounding support provided by the correct binding between reference semantics and relative geometry.

To this end, we design a Counterfactual Reasoning-Driven Target Grounding Module. Candidate representations first establish groups of similar hypotheses, while nearby non-overlapping foreground objects are retrieved as candidate-specific references. Candidate features, reference features, and relative direction–distance geometry are jointly encoded and read against the complete expression to obtain factual relational support. Reference semantics and geometry values are then kept unchanged as sets, while their correspondence is permuted to obtain counterfactual support through the same scorer. The support difference is centered within similar-candidate groups and used to adapt the candidate representation and the sentence–word matching fusion inside CRS, incorporating relational binding evidence into final grounding.

## 2. 总体结构与符号 / Overall Architecture and Notation

**中文。** v9 在 CRS **之前**计算绑定支持，整条前向只运行一次 CRS。它既不是旧版 CRS 后的 Top-N 重排序，也没有额外的外部分数残差 $z_{CRS}+\beta d$。与 BCEM 联合时，待定位候选使用 BCEM 增强后的特征，参考物使用原检测解码器经同一个 `refer_adapter` 的特征，不把 BCEM 的采样点当作参考物。

**English.** Version 9 computes binding support **before** CRS and invokes CRS only once. It is neither the historical post-CRS Top-N reranker nor an external score residual of the form $z_{CRS}+\beta d$. With BCEM enabled, target candidates use enhanced features, whereas references use original decoder features passed through the same `refer_adapter`; BCEM anchors are not reference objects.

| 符号 / Symbol | 维度 / Shape | 含义 / Meaning |
|---|---|---|
| $Q^0,b^0,a^0$ | $B\times Q\times256$, $B\times Q\times4$, $B\times Q\times2$ | 原检测候选、框、前景/背景 logits / Original decoder features, boxes, class logits |
| $q_j$ | $256$ | 实际定位候选，启用时已由 BCEM 增强 / Grounding candidate, optionally enhanced by BCEM |
| $N$ | 标量 / Scalar | 实际定位候选数 / Actual grounding candidate count |
| $T$ | $B\times L\times256$ | 完整文本的上下文表示 / Contextual features of the full expression |
| $G,I$ | $8,6$ | 分组数、球面 K-means 迭代数 / Groups and clustering iterations |
| $R,K$ | $\le64,\le4$ | 全局参考池槽位、每候选近邻槽位 / Global reference and local-neighbor slots |
| $D,H_a,P$ | $128,4,2$ | 评分维度、注意力头、反事实对照数 / Scoring dimension, attention heads, controls |
| $\mathcal L$ | 有效 token 集合 / Valid token set | 不含 padding 的文本位置 / Non-padding text positions |

无额外定位候选筛选时，AerialVG 常用 $Q=N=256$。开启已有检测 Top-K 等机制时，$N$ 沿用它们的输出，但参考池仍从原 $Q$ 个检测候选构造。以下省略 batch 下标；分号表示特征拼接。

Without additional grounding filtering, AerialVG commonly uses $Q=N=256$. Existing detector Top-K or other mechanisms may reduce $N$, while references still originate from the original $Q$ detections. The batch index is omitted, and semicolons denote concatenation.

## 3. 方法细节 / Method

### 3.1 相似候选分组 / Grouping Similar Candidates

**中文：操作与目的。** 对当前定位特征执行停止梯度的球面 K-means，使相似候选共享比较基准，并为困难负样本选择提供组内范围。这里的特征已经包含多模态上下文，启用时也含 BCEM 信息，因此不能严格称为纯外观聚类。分组不筛选最高分簇，所有实际候选仍参与后续评分。

**English: operation and purpose.** Detached spherical K-means groups current grounding features to provide comparison baselines and within-group hard negatives. These representations already contain multimodal context and, when enabled, BCEM evidence; the grouping is not strictly appearance-only clustering. No highest-scoring cluster is selected, and all actual candidates remain eligible for scoring.

$$
u_j=\operatorname{Normalize}(\operatorname{sg}(q_j)),\quad
g_j=\arg\max_{g\in\{1,\ldots,G\}}u_j^\top\mu_g,\quad
\mu_g\leftarrow\operatorname{Normalize}\left(\sum_{j:g_j=g}u_j\right).
\tag{R1}
$$

$\operatorname{sg}$ 表示停止梯度。实际组数不超过 $N$，只统计有效候选。初始化先选择距全局均值最远的候选，再依次选择距已选中心集合最远的候选，迭代六次；空组保留旧中心。初始化与分配不使用 GT 或随机数。

Here, $\operatorname{sg}$ denotes stop-gradient. The group count is capped by $N$, and invalid candidates are excluded. Deterministic farthest-first initialization starts from the candidate farthest from the mean, followed by six updates; empty groups retain their previous centers. Neither GT nor random draws are used.

### 3.2 检索候选专属的前景参考 / Retrieving Candidate-Specific Foreground References

**中文：操作与目的。** 先从原检测输出检索可靠前景，再按每个候选的位置检索近邻，避免把大量背景框或同一目标的重复框作为参考。检测前景概率为：

**English: operation and purpose.** Reliable foreground hypotheses are retrieved from original detections before candidate-specific nearest-neighbor selection. This reduces background and duplicate-box references. Foreground confidence is:

$$
p_i^{fg}=\operatorname{softmax}(a_i^0)_0.
\tag{R2}
$$

处理顺序固定为：前景概率 Top-64 → 按置信度贪心去除 IoU $\ge0.8$ 的重复框 → 严格保留 $p_i^{fg}>0.2$ → 每候选排除自身及任何 IoU $>0$ 的参考 → 选择中心距离最近的最多四个。去重后不从第 65 名以后补齐。

The fixed order is foreground Top-64, greedy duplicate suppression at IoU $\ge0.8$, strict confidence filtering $p_i^{fg}>0.2$, exclusion of self and any reference overlapping the target candidate, and selection of at most four nearest references. Suppressed slots are not refilled from detections below rank 64.

$$
\mathcal R_j=\operatorname{Nearest}_{\le4}
\left\{i\in\mathcal R:
i\ne\operatorname{source}(j),\ \operatorname{IoU}(b_j,b_i)=0\right\}.
\tag{R3}
$$

框先转为 xyxy 并按有效图像裁剪；距离由裁剪后中心计算，在有效图像像素坐标中按短边归一化，非方图不会扭曲方向。原 query ID 用于排除自身。参考数量可以为 0–4；参考与候选必须零重叠，但参考之间只执行上述 0.8 去重，**不要求彼此零重叠**。检测概率表示前景性，不是与文本的相关性。

Boxes are converted to xyxy and clipped to the valid image. Distances use clipped centers in short-side-normalized pixel coordinates, preserving geometry for rectangular images. Original query IDs exclude self. A candidate can have zero to four references. Target–reference overlap must be zero, whereas reference–reference pairs follow the 0.8 duplicate rule rather than strict zero overlap. Foreground confidence is not textual relevance.

### 3.3 只编码相对方向和距离 / Encoding Relative Direction and Distance Only

**中文：操作与目的。** 对每个候选—参考组合，表示参考物在候选的哪个方向、距离多远；不额外编码框面积、尺度比、绝对坐标或类别标签。几何由预测框生成，不需要关系标注。

**English: operation and purpose.** Each candidate–reference pair encodes where the reference lies and how far it is from the candidate, without box area, size ratio, absolute position, or category labels. Geometry comes from predictions and requires no relationship annotations.

$$
o_{ji}=\frac{c_i-c_j}{\min(H,W)},\quad r_{ji}=\|o_{ji}\|_2,\qquad
\rho_{ji}=\left[\frac{o_{ji,x}}{\max(r_{ji},\epsilon)},
\frac{o_{ji,y}}{\max(r_{ji},\epsilon)},\log(1+r_{ji})\right]\in\mathbb R^3.
\tag{R4}
$$

$\epsilon=10^{-6}$。单位方向的两维表示朝向，第三维是对数压缩后的中心距离；距离不是到框边界的间隙。几何及离散检索停止梯度，不利用 GT 决定参考物。

The two unit-vector components describe direction; the third value is a log-compressed center distance, not a gap between box boundaries. Geometry and discrete retrieval are detached, and GT does not determine references.

### 3.4 文本引导的关系证据编码 / Text-Guided Relational Evidence Encoding

**中文：操作与目的。** 联合候选、参考与几何，判断某个参考是否能够支持“当前候选是目标”的假设。候选和参考分别投影到 128 维，完整文本也投影到 128 维，几何经两层 MLP 编码：

**English: operation and purpose.** Candidate, reference, and geometry jointly represent evidence for the hypothesis that the current candidate is the referent. Candidate and reference features use separate 128-dimensional projections, full text is projected to 128 dimensions, and geometry is encoded by a two-layer MLP:

$$
x_j=P_q q_j,\quad v_i=P_r\operatorname{Adapter}(q_i^0),\quad
t_\ell=P_tT_\ell,\quad \bar t=\frac1{|\mathcal L|}\sum_{\ell\in\mathcal L}t_\ell,\quad
e_{ji}=\operatorname{LN}\left(\operatorname{GELU}(W_e[x_j;v_i;\phi_\rho(\rho_{ji})]+b_e)\right).
\tag{R5}
$$

关系编码器是 $384\rightarrow128$ 的线性层、GELU、LayerNorm；不包含候选与参考的逐元素乘积。每个关系 token 读取完整文本：

The pair encoder is a $384\rightarrow128$ linear layer followed by GELU and LayerNorm; it includes no elementwise candidate–reference product. Each pair token reads the full expression:

$$
z_{ji}=\operatorname{LN}\left(e_{ji}+\operatorname{MHA}(e_{ji},t,t)\right)\in\mathbb R^{128}.
\tag{R6}
$$

MHA 有四个头，每头 32 维，文本 padding 被屏蔽。不同候选的文本读取彼此独立，不把不同反事实场景混入同一注意力集合。此处没有参考之间的自注意力，也不人工解析“黑车”“左边”等词；语义匹配从完整文本和任务监督中学习。

The four attention heads each use 32 dimensions, and text padding is masked. Reads for separate candidates and intervention scenes remain independent. There is no reference-to-reference self-attention or manual parsing of object/relation words; matching is learned from full-text features and task supervision.

### 3.5 稀疏汇聚参考，得到真实支持 / Sparse Reference Aggregation and Factual Support

**中文：操作与目的。** 一条表达未必需要所有近邻，故对参考证据学习稀疏权重，汇聚为一个关系表示，而非逐对打分后固定取最大值。候选与整句均值同时进入支持头，使支持以当前目标假设和完整表达为条件。

**English: operation and purpose.** An expression may not require every nearby object. Learned sparse weights aggregate the references instead of always taking the maximum pair score. The support head additionally receives the candidate and sentence mean, conditioning support on the target hypothesis and complete expression.

$$
\omega_{ji}=w_a^\top z_{ji}+b_a,\quad
\alpha_j=\operatorname{sparsemax}(\{\omega_{ji}:i\in\mathcal R_j\}),\quad
h_j=\sum_{i\in\mathcal R_j}\alpha_{ji}z_{ji},\quad
A_j=\phi_s([x_j;\bar t;h_j]).
\tag{R7}
$$

Sparsemax 是到概率单纯形的欧氏投影，满足权重非负、和为 1，并允许精确零，定义见 [BCEM 式 B13](BCEM_method.md)。$\phi_s:384\rightarrow128\rightarrow1$，含 GELU；$A_j$ 是无 sigmoid 的实数支持 logit，不是正确概率。有真实参考时不允许 null 与它们竞争，但 sparsemax 可以将部分参考置零；没有参考时使用零内容 fallback，且后续绑定分差强制无效。参考为一个时可以计算支持，但不能构造有效重绑定。

Sparsemax is the Euclidean projection onto the probability simplex, giving nonnegative, unit-sum weights with possible exact zeros; see BCEM Eq. B13. The support MLP is $384\rightarrow128\rightarrow1$ with GELU. Support is an unconstrained logit, not a correctness probability. With real references present, no null competes with them, although sparsemax can zero individual weights. Empty sets use a zero-content fallback and cannot produce binding effects. One reference allows factual scoring but not a valid rebinding control.

### 3.6 保持组成证据的反事实重绑定 / Counterfactual Rebinding with Fixed Evidence Sets

**中文：操作与目的。** 保持候选、文本、参考物特征和几何值集合不变，只改变参考语义与几何的对应，以检验评分是否依赖“谁处于哪里”，而不只是“附近有哪些物体”。真实和反事实场景共用全部评分参数；每个场景重新执行文本读取及稀疏汇聚，不固定使用真实场景的注意力。

**English: operation and purpose.** Candidate, text, reference features, and the set of geometry values remain fixed; only semantic–geometric correspondence changes. The comparison tests which reference is where rather than merely which objects are nearby. Factual and counterfactual scenes share all scoring parameters, while text reads and sparse reference weights are recomputed for each scene.

$$
C_{jp}=S_\theta\left(x_j,\{(v_i,\rho_{j\pi_{jp}(i)}):i\in\mathcal R_j\},t\right),\qquad
A_j=S_\theta\left(x_j,\{(v_i,\rho_{ji}):i\in\mathcal R_j\},t\right).
\tag{R8}
$$

例如，“黑车特征＋左侧几何、红车特征＋右侧几何”变为“黑车特征＋右侧几何、红车特征＋左侧几何”。网络不依靠额外类别标签知道黑车或红车，例子仅解释特征绑定含义。

For example, black-car features paired with left geometry and red-car features paired with right geometry become the opposite assignment. These names illustrate the binding operation; the network is not given extra category annotations.

**实际置换规则。** 对 $m_j\ge2$ 个合法参考按现有近邻顺序做非恒等循环移位，$p=0,1$：

**Actual permutation rule.** For $m_j\ge2$ legal references, nonidentity cyclic shifts follow the existing neighbor order, with $p=0,1$:

$$
s_{jp}=1+\big[(\operatorname{source}(j)(2p+3)+p+1)\bmod(m_j-1)\big],\qquad
\pi_{jp}(i)=(i+s_{jp})\bmod m_j.
\tag{R9}
$$

式 R9 中 $i$ 是合法参考的零起始局部序号，而非原 query ID。这是训练、推理一致的**确定性有限对照**，不是均匀随机采样所有排列；小参考集合的两次对照可以重复。只有至少两个合法参考且实际几何发生超过 $10^{-6}$ 的变化，该对照才有效。记有效标记为 $\nu_{jp}$，绑定支持为：

In R9, $i$ indexes the ordered legal references from zero, not the original query IDs. These are deterministic finite controls shared by training and inference, not uniform random sampling over all permutations. Small reference sets may produce repeated controls. A control is valid only with at least two legal references and an actual geometry change greater than $10^{-6}$. Let $\nu_{jp}$ denote its validity:

$$
E_j=\mathbf1\left[\sum_p\nu_{jp}>0\right],\qquad
d_j=E_j\left(A_j-\frac{\sum_p\nu_{jp}C_{jp}}{\max(\sum_p\nu_{jp},1)}\right).
\tag{R10}
$$

文本、候选或参考无效时同步排除。$d_j>0$ 表示在当前学习到的评分器下，原绑定比所用对照提供更高支持，不等于该候选必然正确，也不是已被识别的物理因果效应。

Invalid text, candidates, or references are excluded. Positive $d_j$ means the learned scorer favors the original binding over the selected controls; it guarantees neither correctness nor an identified physical causal effect.

### 3.7 同组中心化 / Within-Group Centering

**中文：操作与目的。** 不同场景或候选组的支持尺度可能不同。因此，将每个候选的分差与同组有效竞争者比较，突出相对绑定优势，避免直接使用跨组公共偏移。这里仅减均值，不除标准差。

**English: operation and purpose.** Support levels can vary across scenes and candidate groups. Within-group centering compares a candidate with eligible competitors and removes common offsets. It subtracts a mean rather than dividing by a standard deviation.

$$
\mathcal G_g^E=\{k:g_k=g,E_k=1\},\qquad
\bar d_g=\frac{\sum_{k\in\mathcal G_g^E}d_k}{\max(|\mathcal G_g^E|,1)},\qquad
\widehat d_j=\begin{cases}
d_j-\bar d_{g_j},&E_j=1,\ |\mathcal G_{g_j}^E|>1,\\
0,&\text{otherwise}.
\end{cases}
\tag{R11}
$$

只有一个有效成员的组不产生中心化调节；这不删除该成员，它仍由 CRS 评分。分组也不保证语义类别相同，只提供当前表示下的竞争范围。

Groups with only one eligible member produce no centered adjustment, but the candidate is still scored by CRS. Group membership defines a feature-based competition set rather than a guaranteed semantic category.

### 3.8 调节候选自身，并进入 CRS 内部 / Modulating Candidates and Internal CRS Matching

**中文：操作与目的。** 第一条通路用分差调节候选自身特征强度，保留原特征方向；不将参考向量作为残差注入（后者属于 v10）。第二条通路将同一分差引入 CRS 内部的句级—词级融合，使绑定证据参与最终匹配，而非在末端额外加分。

**English: operation and purpose.** The first route rescales the candidate's own feature while preserving its direction. It does not inject a reference-content residual, which belongs to v10. The second route inserts the same binding evidence into the sentence–word fusion inside CRS, instead of adding an external final score.

$$
\widetilde q_j=(1+\tanh\widehat d_j)q_j,\qquad
H^{crs}=\mathcal D_{CRS}(\widetilde Q,T).
\tag{R12}
$$

缩放系数理论上在 $(0,2)$ 内，零分差时为 1。$\mathcal D_{CRS}$ 沿用原来的三层 Transformer 解码结构，包含候选间自注意力、对文本的交叉注意力及 FFN；文本保留原一维位置编码。所有 $N$ 个候选一起进入一次 CRS，故一个候选变化仍可经自注意力影响其他候选。

The scale theoretically lies in $(0,2)$ and equals one at zero difference. The original three-layer CRS Transformer decoder retains candidate self-attention, cross-attention to text, FFNs, and its text positional encoding. All $N$ candidates enter the same single CRS pass, allowing candidate interactions.

记 $\bar T^{max}$ 为有效文本的逐通道最大池化，$h_j^{crs}$ 为 CRS 输出，沿用温度 $\tau=0.07$：

Let $\bar T^{max}$ be channelwise max pooling over valid text and $h_j^{crs}$ the CRS output. The existing temperature is $\tau=0.07$:

$$
z_j^{sent}=\frac{\cos(h_j^{crs},\bar T^{max})}{\tau},\qquad
z_j^{word}=\max_{\ell=1,\ldots,L}\frac{\cos(h_j^{crs},T_\ell)}{\tau}.
\tag{R13}
$$

$$
w_j=\sigma\big(a(T)+\gamma\widehat d_j\big),\quad
a(T)=W_{mix}\bar T^{max},\quad
z_j=w_jz_j^{sent}+(1-w_j)z_j^{word},\quad s_j=\sigma(z_j).
\tag{R14}
$$

$W_{mix}$ 是原 CRS 的文本线性层；$\gamma$ 是 v9 新增、初始为 0 的可学习标量，可正可负。它调整句/词融合的 logit，**不是外部融合权重 $\beta$**。原代码的词级最大值沿全部 $L$ 个 token 计算，未额外屏蔽 padding；式 R13 如实保留该基线行为，交叉注意力和句级池化则使用有效文本掩码。论文不能将这三种处理混称为同一个池化。

The original text linear layer provides $a(T)$. The new signed scalar $\gamma$, initialized to zero, modifies the internal fusion logit; it is not an external coefficient $\beta$. The baseline word-level maximum spans all $L$ token slots without an additional padding mask, as shown in R13. Cross-attention and sentence pooling use the valid-text mask. These distinct operations should not be described as a single pooling step.

## 4. 训练目标及梯度 / Training Objectives and Gradients

### 4.1 全候选定位 BCE / Grounding BCE over All Retained Candidates

**中文：操作与目的。** 使用原检测匹配得到 refer 标签 $y_j$，对全部实际保留候选计算最终定位 BCE，保证完整候选空间受到定位监督。v9 不先运行一个原 CRS 再增加第二次 BCE，只有一次最终 CRS 定位损失。

**English: operation and purpose.** Refer labels $y_j$ come from the existing detection matching. Final grounding BCE supervises every retained candidate. Version 9 does not run a preliminary CRS with one BCE followed by a second BCE; it has one final CRS grounding loss.

$$
\mathcal L_{refer}=-\lambda_{refer}\kappa_{BCE}
\operatorname{Mean}_{b,j}\big[y_{bj}\log s_{bj}+(1-y_{bj})\log(1-s_{bj})\big].
\tag{R15}
$$

$\lambda_{refer}$ 来自 `loss_weight["refer"]`，$\kappa_{BCE}$ 来自 `birs.bce_loss_weight`。选定实验 `20261206_001027` 使用 $\kappa_{BCE}=1.1$；此倍率不是反事实损失。严格比较模块收益时，基线和消融应控制这一权重差异。

The factors come from `loss_weight["refer"]` and `birs.bce_loss_weight`. The selected `20261206_001027` experiment uses $\kappa_{BCE}=1.1$; this is not the counterfactual-loss weight. Fair module comparisons should control this BCE multiplier.

### 4.2 同组困难正负候选的绑定排序 / Binding Ranking among Within-Group Hard Candidates

**中文：操作与目的。** 仅有定位 BCE 时，评分器未必充分学习可区分的分差。因此新增绑定排序损失，要求真实目标候选的原始分差高于同组、不与 GT 重叠的困难负候选。监督只使用原始 refer GT，不用 teacher 框、辅助 region 或关系标签决定正负。

**English: operation and purpose.** Grounding BCE alone may not learn discriminative support differences. An auxiliary binding-ranking loss encourages a true-target candidate to have a larger raw difference than hard, non-overlapping negatives in its group. Labels use only the original refer GT, not teacher boxes, auxiliary regions, or relationship annotations.

对每张图，正样本同时满足原 refer 匹配标签为 1、与 refer GT 的 IoU $\ge0.5$、有有效对照。负样本标签为 0、IoU **严格等于 0**、有有效对照且与正候选同组；从中按停止梯度的本次最终 CRS logit 取最多 8 个困难负样本。$0<\mathrm{IoU}<0.5$ 的候选不参与此辅助正负配对，但仍参与原 BCE。

Positives require a positive refer-match label, GT IoU $\ge0.5$, and valid controls. Negatives require a zero refer label, IoU exactly zero, valid controls, and membership in the positive's group. At most eight negatives are selected by detached current final CRS logits. Intermediate-IoU candidates are excluded from auxiliary pairing but remain in grounding BCE.

$$
\mathcal L_{bind}=\lambda_{bind}
\operatorname{Mean}_{b\in\mathcal V}
\operatorname{Mean}_{j^+\in\mathcal P_b}
\operatorname{Mean}_{j^-\in\mathcal N_{bj^+}}
\operatorname{softplus}(d_{bj^-}-d_{bj^+}).
\tag{R16}
$$

$\mathcal P_b$ 只保留有合法负样本的正候选，$\mathcal V$ 只包含有配对的图像；没有配对时该项为图连接的零。多卡以全局有效图像数归一化，补偿 DDP 的梯度平均。这里使用**原始分差 $d$**，没有额外绝对支持 BCE，也没有固定 margin。选定实验 $\lambda_{bind}=0.01$，类构造缺省是 0.1，不能混淆。将其设为 0 仅关闭辅助排序，不会关闭 BIRS 前向。

Only positives with legal negatives and images with valid pairs enter the nested means. An empty pairing yields a graph-connected zero. DDP normalization uses the global valid-image count with gradient-average compensation. The loss uses raw differences $d$, with no absolute-support BCE or fixed margin. The selected experiment uses $\lambda_{bind}=0.01$, whereas the constructor default is 0.1. Setting it to zero disables only the auxiliary ranking loss, not BIRS inference.

### 4.3 总目标、初始化和梯度边界 / Total Objective, Initialization, and Gradient Boundaries

$$
\mathcal L_{total}=\mathcal L_{other,base}+\mathcal L_{refer}+\mathcal L_{bind}.
\tag{R17}
$$

**中文。** $\mathcal L_{other,base}$ 保留原配置的检测及其他已开启损失，不因本文文档改变。BCEM 不另加损失。最终 AerialVG 的分割监督是否启用由原数据与配置决定，不应将没有 mask loss 写成 BIRS 删除了原分割结构。

**English.** Other baseline losses, including detection and any enabled objectives, follow the original configuration. BCEM adds no separate loss. Segmentation supervision is determined by the existing data/configuration; absence of mask loss should not be described as BIRS removing the segmentation architecture.

| 路径 / Path | 默认 `detach_inputs=False` 的作用 / Effect under joint training |
|---|---|
| 最终 BCE → CRS / Final BCE to CRS | 训练原 CRS、$\gamma$、缩放分支及关系评分器 / Trains CRS, gamma, scaling, and relation scorer |
| 最终 BCE → 前序 / Final BCE upstream | 候选、参考、文本及共享前序可接收梯度，含启用时的 BCEM / Candidate, reference, text, upstream networks, and optional BCEM receive gradients |
| 绑定排序 / Binding ranking | 训练支持网络及输入特征的前序；不直接训练 CRS 或 $\gamma$ / Trains support and upstream feature paths, not CRS or gamma directly |
| 框、检索、聚类、置换 / Boxes, retrieval, clustering, permutations | 停止梯度或离散操作；不经几何直接回归框 / Detached or discrete; no direct box regression through geometry |
| 困难负样本排序 / Hard-negative selection | 最终 logit 停止梯度，只选索引 / Detached final logits select indices only |

支持 MLP 最后一层权重与偏置初始化为 0，$\gamma=0$，因此初始 $d=0$、query 缩放为 1、CRS 融合与未加 BIRS 时一致；这不保证后续联合训练不改变 CRS。`detach_inputs=True` 只截断本评分分支的候选、参考和文本输入，**不会冻结共享 CRS**，不是旧版“仅训练独立重排序器”。

The support MLP's last layer and $\gamma$ are initialized to zero, making the initial query scale one and preserving the original CRS fusion. This does not prevent subsequent joint training from changing CRS. `detach_inputs=True` detaches incoming candidate, reference, and text features for this scoring branch; it does not freeze shared CRS or create an independently trained post-hoc reranker.

## 5. 完整数据流与最终输出 / Complete Dataflow and Output

```text
BEiT-3 (image + full text) → SimFPN → detection decoder
  ├─ original queries [B,Q,256], boxes [B,Q,4], classes [B,Q,2]
  │      └─ shared refer_adapter → reference branch (pre-BCEM)
  │          detector Top-64 → NMS IoU≥0.8 → confidence>0.2
  │          reference slots [B,R,256], R≤64, with validity mask
  └─ optional existing query filtering → refer_adapter → optional BCEM-8rays
         target queries Qctx [B,N,256]
                  ├─ detached spherical K-means → group IDs [B,N]
                  └─ each candidate: exclude self/overlap → nearest ≤4 references
                         references [B,N,K,128], geometry [B,N,K,3]
                         target projection [B,N,128], text [B,L,128]
                                      ↓
              factual pairing + 2 geometry-rebinding controls
              pair encoding [B,N,3,K,128] (3 = factual + 2 controls)
              each scene independently reads text, then sparse-pools references
                                      ↓
              factual support A [B,N], control support C [B,N,2]
              valid-control mean subtraction → raw d [B,N]
              eligible within-group centering → dhat [B,N]
                     ┌────────────────┴──────────────────┐
              (1+tanh(dhat))*Qctx                gamma*dhat [B,N,1]
                     │                                  │
                     └─ one CRS → sentence/word logits ─┤
                                           internal fusion → scores [B,N,1]
                                                               ↓
                                   valid boxes + final logits → ranked proposals
                                   highest score → one original-image xyxy box
```

**中文。** 训练、推理采用相同的检索、聚类、重绑定及 CRS 调节。GT 仅在训练 loss 或评估器中使用，不进入预测前向。推理按后处理提供的最终 logit 排序，避免 sigmoid 饱和造成并列；框按原流程裁剪并缩放回原图。Top-1 是最终输出，Top-5 用于评估。Top-1/Top-5 Acc@0.5 以及 Top-1 box mIoU 沿用原评估定义，不是分割 IoU。

**English.** Training and inference share retrieval, grouping, rebinding, and CRS modulation. GT is used only for losses or evaluation, never as a prediction input. Postprocessed final logits provide ranking to avoid sigmoid-saturation ties; boxes follow existing clipping and original-image rescaling. Top-1 is the output and Top-5 supports evaluation. Metrics are Acc@0.5 and mean IoU of the Top-1 box, not segmentation IoU.

## 6. 配置、实现与检验接口 / Configuration, Implementation, and Audit Interfaces

| 项目 / Item | 选定方案 / Selected scheme |
|---|---|
| 主类 / Main class | `CounterfactualCRSScoring`, `binding_residual_v9.py` |
| 支持读取复用 / Shared support reader | `binding_residual_v5.py::_score_local`，不代表使用 v5 后置重排 / reuse does not invoke v5 reranking |
| 分组 / Grouping | `num_groups=8`, `kmeans_iters=6` |
| 参考 / References | `reference_topk=64`, `duplicate_iou=0.8`, `reference_confidence_threshold=0.2`, `neighbour_topk=4` |
| 几何 / Geometry | `geometry_mode="direction_distance"`，仅 3 维 / three dimensions only |
| 对照 / Controls | `permutations=2`，有效非恒等循环移位 / valid nonidentity cyclic shifts |
| 主机制 / Main routes | `rescale_queries=True`, `calibrate_crs=True`, `center_by_cluster=True` |
| 梯度 / Gradients | `detach_inputs=False`，联合训练 / joint training |
| 选定实验损失 / Selected experiment losses | `bce_loss_weight=1.1`, `binding_loss_weight=0.01`, `negative_topk=8` |
| 执行 / Execution | `chunk_size=32`, `checkpoint_chunks=False`，不属于方法损失或门控 / execution settings, not losses or gates |
| 总开关 / Master switch | `enable_birs=True`, `birs_version="v9"`；关闭保留原评分路径 / disabling preserves the original scoring path |

当前配置的 Python 条件块会生成 `model.head.birs`；修改源文件的版本开关后应检查最终展开的 head 配置，不能只覆盖未被再次执行的顶层变量。旧模型测试必须使用其归档配置与同版源码，不能用 v9 替代旧版本结构。

Python conditionals generate `model.head.birs`; inspect the expanded head configuration after changing a version switch. Merely overriding a top-level variable does not rerun those conditionals. Historical checkpoints require their archived configuration and matching implementation, not substitution with v9.

通过 `capture_diagnostics` 可检查 `groups`、`eligible`、`effective`、`selected_support`、`selected_controls`、`control_valid`、`raw_binding`、`centered_binding`、`query_scale`、`local_reference_indices`、`selected_attention` 以及 CRS 的句/词 logit 和融合权重。其意义依次为分组、可做对照、可做组内调节、真实/对照支持、对照有效性、原始/中心化分差、缩放、参考身份、参考选择以及最终匹配组成。它们是可验证中间量，不是额外训练标签。

With `capture_diagnostics`, these interfaces expose group membership, control eligibility, effective centering, factual/control support, validity, raw/centered differences, rescaling, reference identities/weights, and CRS score components. They are auditable intermediate results, not extra annotations.

真实及两组对照可以合并批量计算，但各场景的注意力和参考归一化保持独立；无 dropout 的逐点几何 MLP 可先编码再置换。分块、激活重算和这一批量化不改变公式或监督。

Factual and control scenes can be batched while retaining independent attention and reference normalization. A pointwise dropout-free geometry MLP may encode before permutation. Chunking, checkpointing, and batching do not alter the method or supervision.

## 7. 原创性表述与待验证边界 / Positioning and Remaining Validation

**中文。** 反事实关系干预与预测差值监督已有先例，相关工作应正面讨论 [CCL（NeurIPS 2020）](https://proceedings.neurips.cc/paper/2020/hash/d27b95cac4c27feb850aaa4070cc4675-Abstract.html)和 [MA²TransVG（CVPR 2024）](https://openaccess.thecvf.com/content/CVPR2024/papers/Xu_Multi-Attribute_Interactions_Matter_for_3D_Visual_Grounding_CVPR_2024_paper.pdf)。本文可具体强调保持语义/几何组成、改变绑定、组内比较，以及将支持用于候选与 CRS 内部两条路径，不能宣称首次将反事实用于视觉定位。

**English.** Counterfactual relation interventions and prediction-difference supervision have prior art, including CCL and MA²TransVG. The specific positioning here concerns fixed semantic/geometric evidence sets, correspondence interventions, within-group comparison, and the two routes into candidate representation and CRS fusion, not the first use of counterfactual reasoning for grounding.

**局限与验证目的 / Limitations and validation objectives：**

1. **干预不一定破坏有效描述。** 相似参考或对称布局可使打乱后仍合理，不能预设每次真实支持必然更高。需要检查有效参考数、几何变化及真实/反事实支持分布。
   **Controls need not invalidate the expression.** Similar references or symmetric layouts may preserve support. Inspect reference counts, geometry changes, and factual/control distributions.
2. **不是物理世界反事实。** 上下文特征中可能已编码原始位置，重绑定也可能构成不一致组合。分差反映模型对配对的敏感性，不保证消除了混杂或识别了因果效应。
   **This is not a physical-world intervention.** Features may retain original context, and recombinations can be inconsistent. Differences measure sensitivity to bindings, not identified causal effects.
3. **组内相对优势不等于正确概率。** 各组都能有相对优势，组数及近邻检索也可能影响效果。需做无聚类、真实关系分支、不同干预方式的同容量对照。
   **Relative advantage is not correctness probability.** Every group can contain relatively favored candidates. Test grouping, factual-only branches, and alternative controls with matched capacity.
4. **作用通路需要独立验证。** 分别关闭 query 缩放、CRS 内部调节及绑定排序，检查收益是否来自所声称机制；不能仅从总指标上升推断网络已学会关系推理。保持 BCE、检测损失、teacher、候选数和训练设置一致。
   **Validate each route independently.** Ablate rescaling, internal CRS modulation, and binding ranking, keeping BCE, detection loss, teacher, candidate counts, and training settings controlled. Overall gains alone do not establish relational reasoning.
