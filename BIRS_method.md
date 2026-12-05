# 航拍视觉指代的文本条件竞争集合与关系绑定细化（BIRS）

## 2026-12-05：执行提速，方法与训练目标不变

本次不修改任何实验配置、候选数量、聚类、参考筛选、几何置换、损失或梯度截断设置。

1. **v9/v10真实与反事实评分批处理。** 每个候选块把原有真实和P组反事实表示堆为
   `[B,C,P+1,H,D]`，展平为`[B,C*(P+1),H,D]`后调用共享评分器一次；其中C仍由原chunk_size控制。
   评分器内部将每个候选/干预作为独立批样本，因此参考注意力、合法mask及sparsemax仍逐场景独立。
   输出恢复为`[B,C,P+1]`，继续使用原有效干预判定及均值。v10只取第0路真实关系向量注入，
   不混入反事实向量。v1–v8网络评分实现不变。
2. **几何编码复用。** 无dropout的逐参考几何MLP只计算真实几何一次，再按原置换索引重排
   编码，等价于分别编码每组置换后的几何。保持梯度，不detach；真实几何仍用于判断干预是否改变。
3. **日志通信合并（所有版本）。** 主定位损失与辅助日志标量按设备/数据类型打包，一组只执行
   一次原均值通信和一次CPU读取，保留每个iter的记录及原log_interval。只操作detach副本；
   BIRS损失内部的全局样本归一化、trained_steps判断、损失反传及优化器更新不变。

不增加模型参数、持久buffer或策略签名字段，原state_dict可严格加载。批处理增加瞬时并行量，
可能增加峰值显存；不是减少反事实次数或减少总评分工作量。数学等价不承诺GPU浮点逐位一致或
训练轨迹完全相同，实际速度必须实测。专项测试见`tools/tests/test_execution_speedups.py`。

## 第十版 v10：反事实门控的关系内容残差增强

### 1. 动机和相对v9的变化

v9通过`(1+tanh(dhat))*q`缩放候选自身，主要改变向量幅度，容易被后续归一化部分抵消。
v10改为：**真实关系分支提供增强内容，反事实分差控制注入强度，增强后的query再交给CRS评分。**
关系表示可以改变query的通道组合和方向，而不只是整体放大、缩小。

本版只替换候选增强方式，外观聚类、参考池、几何置换、绑定排序损失、最终定位BCE与v9一致。
v9的CRS内部句/词融合调节开关也保留，默认`calibrate_crs=True`，便于只对增强方式做对照；
如果只想验证关系残差、完全不调节CRS内部融合，将其设为False。
没有增加后置重排序、额外BCE、参考标注、teacher要求或文本解析。

### 2. 配置选择与版本边界

两份配置均新增独立的v10条件块，原来选中的版本/模块开关不自动改变：

```python
enable_birs = True
birs_version = "v10"

# v10的birs=dict(...)中的主要设置：
use_cf_gate=True             # sigmoid(同簇中心化分差)；False改用固定0.5，仅消融门控。
calibrate_crs=True           # 沿用v9内部句/词融合调节，可独立关闭。
center_by_cluster=True       # 同簇有效候选间减均值，不除标准差。
detach_inputs=False         # 默认联合训练。
bce_loss_weight=1.0          # 最终定位BCE乘数，与v9一样。
binding_loss_weight=0.1      # 0只关闭绑定排序监督，不关闭模块或BCE梯度。
```

请在配置源文件中选择版本，让Python条件块生成对应字典，不能只在命令行覆盖顶层版本字符串。
v10不接收`rescale_queries`，避免误以为还在叠加v9自身缩放。检测Top-K、BCEM、Grab开关独立，
其前向位置和检测损失不改。建议为新实验另设`work_dir`，不要与v9日志混用。

### 3. 整体数据流、每步目的及维度

记批量B，原检测候选Q=128/256，实际定位候选N，完整文本长度L，关系维度D=128，
参考池R<=64，每候选最多H=4个参考，几何对照P=2。
若开启检测Top64或Grab，N沿用已有筛选结果；v10不再按CRS得分或聚类丢弃候选。

```text
原Decoder query [B,Q,256]
  ├─ 原始参考分支：refer_adapter → 检测Top64 → NMS → 置信度>0.2
  └─ 可选Grab / 检测Top-K → refer_adapter → 可选BCEM → q[B,N,256]
                                                          │
       q.detach() → 外观聚类8组                            │
                                                          ↓
             每候选最近、排除自身、与目标零重叠的最多4个参考
                                                          ↓
       [候选;参考;几何] → 完整文本交叉注意力 → 稀疏参考汇聚 h[B,N,128]
                                                          │
             ┌────────────────────────────────────────────┤
             ↓                                            ↓
  支持MLP → 真实支持A                         LayerNorm → Linear(128,256)
  同一评分器+几何置换 → 对照C                              ↓
             ↓                               真实关系内容 e[B,N,256]
     d=A-mean(valid C)                                     │
     同簇有效候选均值中心化                                │
             ↓                                            │
     非负门控 g=m*sigmoid(dhat) ────────────────────────→ g*e
                                                          ↓
                                                q_new=q+g*e
                                                          ↓
          可选gamma*dhat进入CRS内部融合 ← CRS只前向一次 → 最终分数[B,N,1]
```

**步骤一，候选分组：** 在v10输入query上执行与v9相同的截断梯度球面K-means，默认8组、6次迭代。
目的只是同类竞争者之间中心化和选绑定负样本，不选择最高分簇、不做Top-N输出限制。
如果前面开启BCEM，这些特征已包含背景信息，不能宣称是纯外观聚类。

**步骤二，局部参考选择：** 从原始pre-BCEM Decoder分支取得参考特征，检测前景Top64优先，
再NMS(IoU>=0.8)、置信度严格>0.2，不补回Top64之外的框。对每个目标排除同源query ID及
目标—参考IoU>0者，按有效图像短边归一化中心距离，取最近最多4个。
参考之间只沿用NMS，不要求相互IoU都为0；没有GT或teacher参与选择。
目的：提供候选相关的局部物体上下文，不从BCEM的背景采样点取参考。

**步骤三，真实关系内容读取：** 分别投影候选、参考和文本至128维。默认几何为
`[单位方向ux,uy;log(1+短边归一化中心距离)]`三维，经`3→128→128`的MLP编码。
拼接`[候选128;参考128;几何128]`，经`Linear(384,128)+GELU+LayerNorm`得到关系token。
4头交叉注意力读取完整有效文本token，再做残差LayerNorm，得到`r[B,N,H,128]`。
用线性证据头+masked sparsemax生成参考权重alpha，汇聚为：

\[
h_j^{rel}=\sum_{i=1}^{H}\alpha_{ji}r_{ji}\in\mathbb R^{128}.
\]

目的：让增强内容包含当前候选、某个参考的语义和它的具体位置绑定，而不是参考特征的简单均值。
这个表示也包含候选/文本成分，不是保证完全去除了自身外观的“纯关系特征”。
与v9相同，有合法参考时不设可学习null；空参考使用零fallback，后续强制不注入。

**步骤四，反事实验证：** 将`[候选128;有效文本均值128;真实关系汇聚128]`送入
共享支持MLP`384→128→1`，得到真实支持A。保持候选、文本、参考身份不变，仅在合法参考之间
做2次确定性循环几何置换，用同一个Reader/支持MLP得到C。只平均真正改变了几何的对照：

\[
d_j=A_j-\operatorname{Mean}_{p:\,valid}(C_{jp}).
\]

少于2个参考或没有合法几何变化的候选无有效对照。置换是有限特征级重绑定控制，
不是对所有排列求数学期望，也不等同于物理图像干预或已识别的因果效应。
**只有真实分支的h参与残差；打乱分支的汇聚特征绝不作为增强内容。**

**步骤五，组内比较及可作用条件：** 沿用v9，对同一组的有效候选分差减去组均值，得到dhat，
不做标准差归一化。有效组内候选<=1则dhat=0，并关闭注入。
令m表示该候选框、文本、几何对照有效，且在中心化开启时有同组竞争者；这些条件都不读GT。

**步骤六，非负门控与向量残差：**

\[
g_j=m_j\sigma(\widehat d_j),\quad
e_j=W_o\operatorname{LN}(h_j^{rel}),\quad
\boxed{q'_j=q_j+g_je_j}.
\]

这里LN为128维LayerNorm，Wo为无bias的`Linear(128,256)`，不是额外的全局融合beta。
目的：分差较低时少注入真实关系内容，较高时多注入，不因负分差而直接减去整个关系向量。
非负的是标量门控，向量内容各通道仍可正可负，不能把它解释为最终得分必然增加。
无有效参考/对照、单成员组、退化框或无效文本时m=0，已训练的投影也不能污染该候选。
只在CRS入口加一次，不在每层重复加，不再对q整体乘倍率。

`use_cf_gate=False`将有效候选的门控固定为0.5，保持d=0时相同幅度，用于门控消融；
该开关**只去掉分差门控**，不会自动关闭绑定损失或CRS内部校准，不能把它单独当作完整无反事实对照。

**步骤七，原CRS最终定位：** 一次CRS前向读取q_new和原完整文本，保持原候选交互/文本交互结构。
默认还保留v9的`w_j=sigmoid(a(T)+gamma*dhat_j)`内部句/词融合，gamma从0学习；
`calibrate_crs=False`时使用原文本级混合权重。没有额外后置残差得分，没有第二次CRS。

### 4. 初始化和损失：防止关掉绑定监督后学不起来

支持MLP最后一层仍沿用v9的零初始化，初始d=0；新Wo也零初始化，初始关系残差=0，
因此初始定位输出与相同权重/输入的原CRS一致。**但门控此时是sigmoid(0)=0.5，不是0。**
这样第一步定位BCE就能更新Wo；Wo变为非零后，BCE可进一步训练关系Reader及分差评分器。
如果同时用零门控、零投影，会切断两者的首步梯度；这里刻意避免这种乘法死锁。
无绑定监督时，首步上游Reader/支持头梯度可能为0是预期现象，不等于永远冻结。

损失与v9一致，不另加关系内容BCE：

\[
L=L_{\text{原检测/分割/Grab等}}
 +\lambda_{refer}\lambda_{bce}\operatorname{BCE}(p,y)
 +\lambda_{bind}\operatorname{Mean}\operatorname{softplus}(d_{neg}-d_{pos}).
\]

默认`bce_loss_weight=1`、`binding_loss_weight=0.1`。BCE仍覆盖全部实际N个定位候选；
绑定正样本为原Hungarian定位正标签且IoU>=0.5，负样本为同簇标签0且GT IoU=0的合法候选，
按截断的最终CRS logit挖最多8个困难负样本。无绑定配对跳过辅助项，不跳过原BCE。
多卡全局有效图像归一化及零图连接沿用v9，只有一个rank有绑定监督时也参与相同规约。

默认联合训练，最终BCE可训练CRS、Wo、LN、Reader和支持分差路径，并回传候选/参考/文本前序；
绑定损失直接训练支持评分器/Reader及其输入，不直接训练Wo、CRS或gamma。
框几何、聚类、参考检索、困难样本选择仍是原离散/截断路径。
`detach_inputs=True`仍只截断本定位路径的前序输入，并不冻结CRS或v10本身。

`binding_loss_weight=0`只关闭绑定辅助，仍有BCE训练路径；`bce_loss_weight=0`只关闭最终定位BCE，
此时Wo没有直接任务监督，不能期待仅靠绑定损失学会注入。两个权重都0也不是模块关闭开关。
完全关闭仍用`enable_birs=False`。

### 5. 日志、接口、checkpoint与运行

沿用`with model.head.birs.diagnostics():`及`extra_dict['birs_samples']`。
新增诊断：`relation_features[B,N,128]`、`relation_residual[B,N,256]`、`relation_gate[B,N]`、
`enhanced_queries[B,N,256]`，同时保留真实/对照支持、分差、簇、参考原始ID/置信度/注意力及CRS内部权重。
只有显式诊断时复制大张量至CPU。普通日志不再输出容易误解的`birs_query_scale`，改为：

- `birs_relation_gate`：有效候选的平均门控，初始约0.5。
- `birs_relation_residual_norm`：有效候选注入向量L2范数的平均值，初始0。
- `birs_relation_residual_ratio`：有效候选`||注入向量||/max(||原query||,1e-6)`均值，衡量实际改动幅度。
- 其余绑定样本/配对、胜率、gap、raw/centered绝对分差、gamma日志沿用v9。

v10类`RelationalResidualCRSScoring`，schema19，独立策略签名。
仍只注册一份`head.mrsm`，新参数在`head.birs.relation_norm/projection`中。
v9/v10不可直接混用完整checkpoint续训或测试；旧模型继续使用原保存版本配置。
BASE初始化沿用已有finetune或base-birs-resume入口；不改checkpoint工具、优化器分组或训练入口。
只改BCE/绑定损失权重不改变推理签名；门控/几何/中心化等推理策略必须与checkpoint一致。

在配置文件里选择v10后，训练/测试命令不变：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONWARNINGS=ignore python tools/train.py configs/aerialvg/PropVG-aerialvg.py
# 测试时使用本次保存的v10配置：
CUDA_VISIBLE_DEVICES=1 PYTHONWARNINGS=ignore python tools/test.py 保存的配置.py --load-from 模型.pth
```

AerialSense替换对应配置路径；多卡沿用原分布式入口。本次实现不改已有脚本、不自动启动正式训练。

### 6. 风险和应做的对照

1. 当前分差很小时sigmoid接近0.5，门控几乎不区分候选。结构上改善了内容注入，不代表修复了反事实辨别能力。
2. 真实关系特征本身含候选/文本信息，模型可能利用语义旁路获益；需对比固定0.5门控、关闭绑定损失、
   关闭内部校准及完整v10，区分“普通关系增强”和“反事实验证”的贡献。
3. 参考漏检、参考本身不符合文本、多解描述、有效组单成员，仍是限制。无参考退化保护不等于能补回漏检信息。
4. Wo的残差幅度没有固定上限，可能压过原query；关注norm/ratio和验证性能，不能只看门控是否接近1。
5. 全候选支持计算仍与v9同量级，加一个128→256投影不会消除原有Reader开销；仍需监控吞吐和显存。
6. 原CRS文本pooler/词级padding行为刻意保留，不能把v10当作全项目文本mask修复。

### 7. 本次实现验证记录

- 新增独立`binding_residual_v10.py`和`tools/tests/test_birs_v10.py`，未修改v9类及v1–v8类文件。
- v10专项19项通过，包括真实关系pool与原支持评分器一致、只注入真实而非打乱pool、
  门控非负/单调/固定门控消融、非共线向量增强、零初始化一致性和BCE独立启动。
- 已验证空/单参考、无实际几何变化、同簇单成员、全padding/非有限输入、梯度checkpoint退化；
  128/256候选与批量输入不读取GT，原query ID与padding坐标规则保持一致。
- 真实REFHead完成训练前向、反向及测试前向，覆盖BCEM、Grab、检测Top-K组合；
  CRS只调用一次，检测损失仍读取全部Decoder候选，BCE权重和绑定项可独立控制。
- 直接执行加入v10之前的Git源码，对BASE及v1–v9逐值比较初始化、RNG、损失、梯度和推理输出，均一致。
- CPU双进程Gloo DDP连续三步通过，一进程没有绑定监督且含全padding样本；
  新关系投影成功学到非零参数，跨进程更新后参数逐值一致。
- 全量415项，0 error、11处既有断言失败、1 skip；失败仍是原CRS文本mask、旧测试配置预设及
  source75图像集合相交检查，没有新增失败。skip是原v9测试因当前HEAD已含v9而跳过的pre-v9源码比较；
  本次新加的pre-v10源码比较实际执行并通过。
- 没有启动正式GPU训练，没有验证最终指标提升，也未修改现有训练脚本或替用户切换默认实验版本。

## 第九版 v9：反事实绑定引导的 CRS 内部定位（2026-12-02）

### 1. 动机与边界

航拍密集场景中，多个外观相似的候选可能都匹配类别、颜色等描述。v9保留CRS的完整
匹配能力，但在评分前检查：**参考物语义与相对位置的正确绑定，是否比同一组参考物的
错误位置绑定更支持当前目标假设？** 这个差值用于调节候选自身表示及CRS内部的评分融合，
不是在CRS之后另加一个残差分数、再重排序一次。

“反事实”在这里严格指有限的特征级语义—几何重绑定对照，不是物理场景生成，也不证明
识别了真实因果效应。无需解析文本、额外参考物标注或外部预训练模型。
BCEM仍是独立的前置背景增强；v9不修改BCEM，不从BCEM采样点构建参考池。

### 2. 开关与版本隔离

`configs/aerialvg/PropVG-aerialvg.py`及`configs/aerialsense/PropVG-aerialsense.py`均增加v9选项。
为避免改变正在使用的实验，原文件仍保持原来的`enable_birs`与`birs_version`选择；开启时修改：

```python
enable_birs = True
birs_version = "v9"
```

必须在配置源文件里修改这两个顶层变量，让后面的Python条件块生成正确的`model.head.birs`；
**不能只用命令行覆盖顶层`birs_version`**，因为配置已经执行完成，条件块不会再次执行。
建议同时换一个新的`work_dir`，避免与v8日志混淆。

v9配置独立，不复用v8的`beta_multiplier / initial_strength / max_strength / final_mix /
seed_topk / min_targets / max_targets`。v1–v8类、损失、策略签名和checkpoint结构未修改。
`enable_birs=False`时不构建v9、不消耗其随机数、不传入CRS额外条件。

### 3. 整体数据流与维度

记实际送入定位的候选数为`N`，原检测器候选数为`Q`，批量`B`，文本长度`L`，
关系隐藏维度`D=128`，参考池`R<=64`，每候选局部参考槽`H<=4`，对照次数`P=2`。
无额外筛选时`N=Q`，例如AerialVG的256或AerialSense的128；Grab/检测Top-K开启时，
`N`沿用这些已有模块的输出，v9不额外丢弃任何候选。

```text
Decoder ──→ 原始参考分支：refer_adapter → 检测Top64 → NMS → 置信度>0.2
   │                                                    │
   └→ 可选Grab / 检测Top-K → refer_adapter → 可选BCEM → q[B,N,256]
                                                        │
           q.detach() → 8组确定性外观聚类                 │
                                                        ↓
              每候选最近、零重叠、排除自身的最多4个参考
                         ↓
              候选+参考+几何，完整文本引导的共享支持评分器
                         ↓
              真实支持 A − 有效几何置换支持均值 C = d[B,N]
                         ↓
              同簇有效候选间均值中心化 dhat[B,N]
                    ┌────┴───────────────────┐
                    ↓                        ↓
         qtilde=(1+tanh(dhat))*q       gamma*dhat
                    │                        │
                    └→ CRS注意力 → 句/词分数 → CRS内部句/词融合权重
                                                  ↓
                                         全N个最终定位分数[B,N,1]
```

所有参考选择、聚类、框处理和置换均不接触GT。GT只用于原检测/定位损失和辅助绑定损失。
整条前向只调用一次CRS；没有“先跑CRS再选择目标”的循环依赖。

### 4. 每一步的操作与目的

**步骤一：保留外观分组，但不用它筛掉候选。** 对当前定位特征`q[B,N,256]`执行截断梯度的
确定性球面K-means，得到`groups[B,N]`。默认8组、6次迭代；不足8个候选则减少实际组数。
目的：只在相似候选内比较关系绑定强弱，不再让某一簇决定能否输出。
聚类输入是BCEM之后、进入v9之前的定位特征，并不是保证纯外观的表征。

**步骤二：为每个候选找参考。** 原始Decoder query经同一个`refer_adapter`得到
`[B,Q,256]`，不经过BCEM。检测softmax前景置信度取Top64，先NMS（IoU>=0.8抑制），
再过滤置信度严格`>0.2`，不补回Top64之外的框。针对每个目标，排除原始query ID相同者及
任意IoU>0的参考，在剩余参考中按中心距离取最近最多4个。参考之间只做上述NMS，并非
要求彼此IoU都为0；“零重叠”指目标—参考。
目的：保持候选相关的局部上下文，避免自身/重复框充当参考；缺少参考时允许安全退化。

**步骤三：编码语义与位置绑定。** 候选、参考、完整文本分别经Linear映射至128维。
默认几何为3维：单位方向`(ux,uy)`与`log(1+中心距离)`，距离按有效图像短边归一化，
不使用padding宽高。几何MLP为`3→128→128`。
每对拼接`[候选128;参考128;几何128]`得到`[B,N,H,384]`，经过
`Linear(384,128)+GELU+LayerNorm`，再用4头交叉注意力读取全部有效文本token，残差LayerNorm。
对H个关系token通过线性证据头和masked sparsemax得到稀疏权重，汇聚为`[B,N,128]`。
拼接`[候选128;有效文本均值128;关系汇聚128]`，经`384→128→1`的支持MLP输出`A[B,N]`。
目的：让评分依赖具体参考语义与具体相对位置的绑定，而非独立求平均。
有参考时不设可学习null；无参考时使用零值fallback，并禁止该候选产生干预作用。

**步骤四：只打乱几何绑定。** 保持候选、文本、参考集合和参考特征不变，仅在合法参考槽之间
做确定性非恒等循环置换，共享同一个评分器得到`C[B,N,P]`。
若某次置换没有改变合法槽内的几何（最大维度差<=1e-6），该对照无效，不进入均值。
少于2个参考、没有有效置换、退化框或无有效文本时，设`d=0`，辅助绑定监督也跳过。

\[
d_j=A_j-\frac{\sum_p m_{jp} C_{jp}}{\max(1,\sum_p m_{jp})},
\qquad m_{jp}\in\{0,1\}.
\]

仅在有效候选上应用此式，其他候选强制为0。目的：扣除同一候选及参考外观共同产生的支持，
保留正确语义—位置绑定相对于错误绑定的额外证据。有限置换不是全部排列的均匀期望。

**步骤五：同簇中心化，不做标准差归一化。** 对每个外观组中具有有效对照的候选计算：

\[
\widehat d_j=d_j-\frac{1}{|E_{g(j)}|}\sum_{k\in E_{g(j)}}d_k.
\]

`E_g`是该组有效绑定候选集合；`|E_g|<=1`时该组`dhat=0`，无效候选也为0。
目的：比较相似候选的相对关系证据，避免无效候选稀释组均值。
不除标准差，避免把接近0的随机差异放大成强证据。`center_by_cluster=False`可消融中心化，
此时仍保留聚类用于同簇负样本选择。

**步骤六：增强内容只有候选自身。**

\[
c_j=1+\tanh(\widehat d_j),\qquad \widetilde q_j=c_jq_j,\qquad 0<c_j<2.
\]

目的：有更强绑定证据的候选增强自身，反之抑制自身；不额外注入参考向量、背景向量或新的FFN。
只在CRS入口乘一次，不在每层重复放大。`rescale_queries=False`可单独关闭这条路径。
浮点极限下tanh可能饱和至边界，因此数值实现中倍率可接近或达到0/2，不把其当成严格数值界。

**步骤七：分差真正进入CRS内部，而不只停留在特征增强。** 原CRS的注意力、FFN、温度及
句子/词相似度计算保持不变，得到句级`z_sent[B,N,1]`和词级`z_word[B,N,1]`。
原来的文本级融合logit为`a(T)=refer_linear(text_pool(T))`，v9变成：

\[
w_j=\sigma\big(a(T)+\gamma\widehat d_j\big),\qquad
z_j=w_jz_j^{sent}+(1-w_j)z_j^{word},\qquad p_j=\sigma(z_j).
\]

目的：把原来整张图共享的句/词混合权重变成候选相关的关系条件权重。
`gamma`为可学习标量，从0开始；`calibrate_crs=False`关闭此路径。
**没有`z_CRS+beta*d`、没有概率插值、没有后置重排。** 这个调节只是在两类原CRS分数之间
选择，并不能保证分差为正的候选最终分数必然变高；必须通过消融验证这种作用是否有效。

### 5. 初始化、监督与梯度

支持MLP最后一层权重及bias初始化为0，其余评分器层正常初始化。因此初始`A=C=0`、
`d=dhat=0`、`c=1`；加上`gamma=0`，初始化v9在相同CRS权重/输入下与原CRS输出一致。
只把最后一层置零，不能把整个支持网络都置零。第一步上游关系层梯度可能为0，最后一层先学习，
后续梯度再进入关系编码器；这不是分阶段训练，也没有按`trained_steps`关闭推理。

**原定位BCE默认不改权重、不复制一份。** 对实际全部N个定位query计算概率BCE，
默认仍乘原配置`loss_weight['refer']`，并非只计算有效关系候选。
v9配置新增训练专用乘数`bce_loss_weight=1.0`，只在v9分支生效：

\[
L_{refer}=\texttt{loss\_weight.refer}\times\texttt{birs.bce\_loss\_weight}
\times\operatorname{BCE}(p,y).
\]

当前`loss_weight.refer=1`时，在**v9条件块内**将`bce_loss_weight`改为0.5/2.0，
分别使定位BCE权重为0.5/2.0；设为0只关闭该损失，不等于冻结CRS参数。
它不改变`binding_loss_weight`、检测损失或Grab过滤BCE。
缺省或1.0保持此前行为；v1–v8不读取此参数。该值不写入模型state_dict或推理策略签名，
已有v9权重仍能测试；实验续训若要保持原目标，应沿用保存配置中的权重。
检测器的全部Q个框及各Decoder层仍按原检测损失训练，不因v9筛掉候选或降低权重。
掩码/Grab过滤损失、teacher/辅助GT开关均保持原逻辑。

**唯一新增损失：同簇绑定排序。** 正候选需满足原Hungarian refer标签=1且与refer GT IoU>=0.5；
负候选需标签=0且与GT IoU严格等于0，并与正候选同簇、都有有效反事实对照。
从合法负候选中，按本次最终CRS分数（截断梯度）取最多8个困难负样本。
GT只取原refer GT，其他GT/teacher框不参与绑定标签。

\[
\mathcal L_{bind}=\lambda_{bind}\,
\operatorname{Mean}_{\text{有效图像}}
\operatorname{Mean}_{j^+}
\operatorname{Mean}_{j^-}\operatorname{softplus}(d_{j^-}-d_{j^+}),
\quad \lambda_{bind}=0.1.
\]

无合法正负对时新增损失为图连接的0，不影响原定位BCE。多卡按全局有效图像数归一化，
并补偿DDP平均梯度；某张卡无配对也参与同一次计数规约，保留参数图连接避免未使用参数问题。
总损失为原PropVG/Grab目标加`loss_birs_binding`，**没有前置支持BCE、额外融合BCE或门控损失。**

默认`detach_inputs=False`联合训练：

- 原定位BCE → CRS → 自身缩放/内部融合 → v9评分器，以及候选、参考、文本前序网络。
- 绑定排序 → v9支持网络 → 候选、参考、文本前序网络；不直接训练CRS参数或gamma，困难负样本选择无梯度。
- query缩放会经过CRS候选自注意力，因此一个候选变化可以间接影响其他候选。
- 聚类、Top-K/NMS、参考选择、预测框几何和置换本来就是截断/离散路径，不对框坐标求导。

`detach_inputs=True`仅作为消融：v9和共享CRS都仍训练，但本评分路径的候选/参考/文本输入
不向上游回传；它**不是**“固定原CRS只训练v9”，也不承诺与原训练轨迹完全相同。

### 6. 推理、checkpoint和运行

推理与训练使用同样的参考检索、聚类、几何对照和CRS内部调节，不需要GT。
输出全部N个候选，并保留`refer_logits`给已有后处理排序，避免sigmoid饱和导致排序精度损失；
Top-1/Top-5/box mIoU定义不变。旧版本不新增该输出字段，继续原后处理路径。

v9类为`CounterfactualCRSScoring`，schema18；参数仍分别保存在`head.birs.*`和`head.mrsm.*`。
CRS仅由REFHead注册一次，不在BIRS内部重复注册。保存/加载仍走原checkpoint工具。
v9与v8结构不同，不能把v8权重直接作为v9完整断点续训；旧实验请用原保存配置测试。
无BIRS的BASE可用现有`--finetune-from BASE.pth`初始化新实验（从新训练进度开始），
或用现有`--base-birs-resume-from BASE.pth`恢复有优化器状态的BASE训练进度；BCEM/Grab等前序配置必须匹配。

修改配置开启v9后，从仓库根目录运行（不修改用户现有多卡脚本）：

```bash
CUDA_VISIBLE_DEVICES=1 PYTHONWARNINGS=ignore python tools/train.py configs/aerialvg/PropVG-aerialvg.py

CUDA_VISIBLE_DEVICES=2,3 PYTHONWARNINGS=ignore python -m torch.distributed.run \
  --nproc_per_node=2 --master_port=29509 tools/train.py \
  configs/aerialvg/PropVG-aerialvg.py --launcher pytorch
```

AerialSense替换为`configs/aerialsense/PropVG-aerialsense.py`。
完整checkpoint测试沿用`python tools/test.py 原配置.py --load-from 模型.pth`；
必须使用保存的v9配置和一致的两路开关，策略不匹配会显式报错。

### 7. 可验证接口与风险

```python
with model.head.birs.diagnostics():
    # 正常模型前向后读取extra_dict['birs_samples']
    ...
```

包括：`groups`、`valid`、`eligible`（有有效置换）、`effective`（中心化后可作用）、
`raw_binding`、`centered_binding`、`query_scale`、`crs_gamma`、
`selected_support/selected_controls/control_valid`、每候选参考原query ID、参考置信度、
真实参考注意力，以及CRS句/词logit和实际`sentence_weight`。
损失阶段增加实际正负配对及refer标签，便于核查GT未进入前向。
普通训练不把这些大张量复制到CPU；仅显式诊断上下文采集，避免日常训练同步开销。
日志按原`log_interval`输出`loss_birs_binding`、绑定样本/配对/胜率/均值差、中心化幅度、
query倍率均值、gamma等；不会伪造“改对/改错”计数，因为v9没有第二次原CRS前向。
其中query倍率均值可能接近1并不代表无效，应结合`centered_abs`及诊断的倍率分布观察。

必须验证的局限：

1. 标量缩放可能被CRS LayerNorm部分抵消；内部句/词分数也可能相近，使gamma路径作用有限。
   两个路径开关可单独消融，不能仅凭设计断言增益。
2. 参考漏检、没有可用参考、同簇只有一个有效候选时会退化；关注`eligible/effective`和绑定配对数量。
3. 外观聚类可能不符合语言歧义集合；尤其BCEM已改变query表征，因此需对比不中心化版本。
4. 错误几何可能仍满足完整文本，或者描述没有关系、标注有多解；绑定排序不保证所有样本有因果辨识力。
5. v9对全部候选计算支持，计算量高于只处理Top-N的v8。按`chunk_size`分块、共享参考投影、
   保持无dropout评分器和梯度checkpoint；更小chunk省峰值显存但可能增加运行时间。
6. 零初始化保护初始前向，不保证训练后不伤害原模型；联合训练和总梯度裁剪仍会改变前序训练轨迹。
7. 原CRS文本pooler和词级padding处理刻意保留旧行为以兼容原模型；不能把本次实现视为其全局修复。
8. 这里明确加入一次0.1绑定排序监督，需要单独消融`binding_loss_weight=0`，区分结构变化和新增监督收益。

代码与回归测试：`propvg/models/heads/binding_residual_v9.py`、`REFHead.py`、
`tools/tests/test_birs_v9.py`。本节的验证结果以本次实际测试报告为准，不沿用旧章节的历史测试数量。

### 8. 本次实现验证记录

- v9专项18项通过：CRS仅前向一次、零初始化一致性、两条路径可独立开关、簇中心化公式、
  真正改变几何的有效对照、没有参考/全padding/非有限输入安全退化、128/256候选与批量输入、
  绑定损失公式、无辅助GT干扰、梯度联合/截断、原BCE不重复、策略签名与CRS参数所有者。
- 真实REFHead完成训练前向、反向、测试前向，覆盖单独v9、BCEM+检测Top-K、Grab、
  BCEM+Grab+检测Top-K组合；检测损失始终读取原全部Decoder候选。
- 直接执行加入v9之前Git源码，对BASE及v1–v8逐值比较参数初始化、RNG、训练损失、
  反向梯度及推理输出，结果一致。不是仅将新代码的两个开关路径相互比较。
- 真实CPU双进程Gloo DDP连续三步通过：只有一个进程有有效绑定监督，另一个进程包含
  全padding文本/无refer样本；梯度有限，更新后评分器参数跨进程一致。
- 全量回归运行394项，0 error、0 skip，存在11处**既有断言失败**：原CRS整数mask的7处检查；v7测试硬编码损失权重0.5，
  与当前配置0.05不符的1处；AerialSense测试期望Grab开启/分割关闭而当前配置已不同的2处；
  当前source75训练/验证图像集合相交的1处。使用修改前CRS实现及未改动的现有数据/配置，
  复现了相同11处失败。本次不静默改CRS旧行为、用户模块开关或重新划分数据以让测试通过。
- 以上为CPU单元/集成验证，不是正式GPU训练、CUDA显存/速度基准或性能提升证据。

## 第八版 v8：仅恢复候选外观输入（2026-12-01）

**修改目的：** 在v7的参考—几何关系评分中恢复当前候选自身信息，使评分器能够判断
“哪一个候选与这些参考构成了符合完整描述的关系”。这是输入结构对照，不代表已验证性能提升。

配置选择`birs_version="v8"`，沿用当前`detach_inputs=False`，联合训练，不新增截断。
v7和v8共用同一配置字典，损失、参考选择、聚类Top-N、稀疏加权、几何置换及融合完全一致。
本次不改BCEM/Grab/teacher、学习率、工作目录等已有配置。

### 数据流与两处输入变化

令候选数为`Q`，自适应前缀长度为`K`，参考槽数`H<=4`，隐藏维度`D=128`。

1. 原CRS照常评分；沿用v7聚类与Top-N，参考仍从原pre-BCEM Decoder分支筛选。
2. 当前候选`[B,K,256]`经恢复的Linear(256,128)得到`[B,K,D]`；参考与几何分别投影为`[B,K,H,D]`。
3. 对每个参考，拼接`[当前候选D;参考D;几何D]`：`[B,K,H,3D]`，
   通过Linear(384,128)、GELU、LayerNorm得到关系token。**不加入候选×参考乘积。**
   目的：让同一参考的关系证据能够依当前目标假设而变化。
4. 原完整文本交叉注意力、残差归一化、参考稀疏加权不变，得到关系汇聚`[B,K,D]`。
5. 拼接`[当前候选D;有效文本均值D;关系汇聚D]`，由支持MLP(384,128,1)输出真实支持`A[B,K]`。
   目的：在关系汇聚后保留候选自身与描述的兼容性。
6. 只按原规则置换参考几何，候选/参考特征和文本保持不变；共享评分器输出对照支持`C`。
   `d=A-mean(C)`、至少两参考的有效条件、`z_final=z_CRS+beta_multiplier*beta*d`及输出前缀规则均不变。

### 损失、梯度及兼容性

完全继承v7损失：原全有效候选CRS BCE×1、融合BCE×`final_mix`和同簇正负绑定排序损失。
当前配置仍为`final_mix=0.5`、`binding_loss_weight=0.1`，**没有重置为类默认值0.5**。
绑定项只对未缩放分差`d`做排序；β仍由融合BCE学习。

不截断时，融合/绑定损失可经候选、参考及文本路径回传到共享前序网络，
融合BCE也能回传到CRS；原CRS自身BCE及其权重不变。
框几何、聚类、排序和离散筛选沿用原来的截断/离散规则，并非新改动。
恢复候选输入后存在外观旁路再次主导评分的风险，须通过分差、改对/改错及最终指标验证。

代码独立于v7，使用`CandidateBindingResidualScoring`、schema17。v1–v7类及其checkpoint不变，
旧模型应继续用其原保存配置测试；v7与v8评分层尺寸不同，不可把v7完整权重当作v8严格续训。
`enable_birs=False`仍不构建BIRS，不改变原基线数据流。

验证：`tools/tests/test_birs_v8.py`的18项CPU检查通过，覆盖输入维度、候选敏感性、
候选/参考/文本梯度、绑定损失公式、DDP归一化、退化输入、checkpoint区分、
与紧凑v5评分的逐值一致，以及BCEM开启、检测Top-K开/关下的真实Head训练前向/反向与测试前向。
这仅验证实现与兼容性，不等于完整训练或数据集性能验证；没有启动正式训练。

## 第七版 v7：参考—几何评分与显式绑定排序监督（2026-11-30）

### 动机与修改边界

当前v5的test诊断发现，真实支持和平均打乱支持高度一致，原CRS错误样本上的正负分差
胜率接近随机。仅放大融合β不能解决分差方向不可靠的问题。因此，本版只做两项实质修改：

1. 移除BIRS评分器对当前候选外观的直接输入，包括关系编码器和最终支持MLP；
   不再构建目标投影/目标条件null的可学习参数。候选仍参与聚类、CRS排序、几何原点及参考选择。
2. 加入v1式绑定排序损失，默认权重0.5，直接监督正确候选的未缩放分差优于同簇困难负候选。

不是v1的显式协方差/随机置换期望评分，也没有引入新门控、事实BCE、固定分差margin或阶段训练。
v5现有的参考筛选、合法参考几何循环置换、文本交互、稀疏汇聚、全候选BCE、融合倍率均保留。
注意：代码中的有限对照是原v5按query编号确定的合法参考循环移位，训练/测试确定性一致，
并非每次重新随机抽样；本版不改变这一操作，也不把它宣称为所有随机置换的数学期望。

### 配置与兼容性

```python
enable_birs = True
birs_version = "v7"
# v7分支birs字典中的关键项：
# binding_loss_weight=0.5, negative_topk=8
# final_mix=0.5, detach_inputs=False, beta_multiplier=1.0
```

`binding_loss_weight=0`关闭新增损失，用于相同v7结构的监督消融；0.1/0.5/1是待验证权重，不保证0.5最优。
`enable_birs=False`不构建分支；保留现有默认版本和模块开关，不自动启用v7或改变BCEM/Grab/teacher。
v7使用独立类`ReferenceOnlyBindingResidualScoring`和schema16；v1–v6结构、策略摘要、旧配置不变。
v7自身权重可严格加载；不能将v5完整权重直接当作v7恢复训练，因为评分器输入维度已改变。
纯权重不包含倍率/损失等普通Python配置，测试和续训应使用该实验保存的对应配置。
若复测`20261129_164800`的旧v5，必须保留其原`max_strength=2.0`等设置；
当前工作配置的v5已由用户改为200，v7初次配置沿用这个当前值，没有偷偷改回2。
不能把不同融合上界的实验当作仅评分器/损失的严格对照。

### 完整数据流、维度及每一步目的

令`B`为batch，`Q`为候选数，`K`为所选前缀的batch补齐长度，`H<=4`为局部参考槽数，
`L`为文本长度，`D=128`。未开启检测Top-K时通常`Q=256`。

1. **原模型产生候选与初始分数。** BEiT-3/SimFPN/检测Decoder及可选Grab/BCEM按原流程运行，
   候选`[B,Q,256]`、框`[B,Q,4]`、完整文本`[B,L,256]`、CRS logit`[B,Q,1]`不变。
   CRS负责候选自身与完整描述的初始匹配；本版不替换CRS。
2. **聚类自适应Top-N。** 沿用v5：8簇、CRS前3名所属簇确定连续排名前缀，至少5、最多32，
   输出目标索引/掩码`[B,K]`。目的在于只细化竞争候选；选择不读取GT，候选外观只在这里用于选择。
3. **候选专属近邻参考。** 原检测Top64后IoU>=0.8去重、不回填，置信度严格>0.2，
   排除自身及与当前候选IoU>0的参考，按短边归一化中心距离取最近最多4个。
   参考来自原pre-BCEM Decoder经过refer_adapter；参考之间仍沿用NMS规则，并非彼此严格零重叠。
4. **参考/文本/几何投影。** 参考256→D；文本256→D，不按候选外观构造文本条件。
   参考相对当前候选的单位方向(x,y)和log(1+短边归一化距离)共3维，经几何MLP→D。
   局部参考与几何均为`[B,K,H,D]`；预测框几何继续沿用原截断路径，不靠该项回归框。
5. **关系编码移除候选外观。** 只拼接`[参考D;几何D]`，得到`[B,K,H,2D]`，
   Linear(2D,D)、GELU、LayerNorm得到`[B,K,H,D]`。
   不拼接当前候选，不加入候选×参考；目的在于减少候选外观直接主导BIRS评分的绕行。
6. **完整文本读取与参考汇聚。** 每个关系token读取全部有效文本token，经原MultiheadAttention、
   残差和LayerNorm，仍为`[B,K,H,D]`。Linear(D,1)得到参考logit，masked sparsemax产生参考权重。
   有合法参考时必须读真实参考；空集仅允许零值fallback。加权汇聚得到`[B,K,D]`。
7. **支持分移除候选外观。** 只拼接`[有效文本均值D;关系汇聚D]`，得到`[B,K,2D]`，
   支持MLP(2D,D,1)输出`A[B,K]`。没有目标投影、候选外观文本条件或候选特征的直接末层旁路。
8. **原v5反事实对照不变。** 固定参考集合/参考特征/候选框/完整文本，只循环重绑定参考几何，
   默认2组，同一评分器得到`C[B,K,2]`。参考注意力仍按每个分支重新计算，未额外改成固定注意力。
   至少2个合法参考时`d=A-mean(C)`；不足2个时`d=0`。分差和残差散射回`[B,Q]`。
9. **融合与输出不变。** `z_final=z_CRS + beta_multiplier * beta * d`，
   `beta=max_strength*sigmoid(strength_logit)`。倍率训练/评估统一生效，β继续可学习。
   所选连续Top-N内按最终logit稳定重排序，未选候选仍参与BCE但不输出；不修改框坐标。
   尚无有效优化步的评估仍保留原v5的零残差保护。

### 损失、正负配对与梯度

\[
L=L_{\mathrm{other}}+L_{\mathrm{CRS}}+0.5L_{\mathrm{fusion}}
  +\lambda_{\mathrm{binding}}L_{\mathrm{binding}},\quad
\lambda_{\mathrm{binding}}=0.5.
\]

原CRS BCE×1和融合BCE×`final_mix=0.5`都覆盖全部有效候选，继续使用原Hungarian refer标签。
并非只监督Top-N，也不加入v6式独立IoU定位BCE。原检测/分割等模块损失由原开关控制。

新增项按图选择以下正负对：

- 正候选：原refer标签>0、与唯一refer GT的IoU>=0.5，位于Top-N且至少2个合法参考。
- 负候选：原refer标签=0、IoU恰为0、同簇，位于Top-N且至少2个合法参考。
- 按**原CRS**得分选最多`negative_topk=8`个负候选，不按BIRS分差挑选。
- 每个正候选先对其负候选平均，再对该图正候选平均，最后对全局batch中有配对的图平均。
  正候选缺失/不在前缀、参考不足、没有同簇零重叠负候选时跳过新增项，不跳过原两项BCE。

\[
L_{\mathrm{binding}}
=\operatorname{mean}_{\mathrm{valid\ images}}
 \operatorname{mean}_{p}
 \operatorname{mean}_{n}
 \operatorname{softplus}(d_n-d_p).
\]

它约束**相对分差方向**，不要求所有正候选`d>某固定值`或所有负候选`d<0`。
监督作用于未乘β/倍率的d，β不能靠变大满足该约束。配置权重0时返回连通零损失，兼容DDP。

默认`detach_inputs=False`：新增绑定损失更新参考/文本/几何投影、关系编码、交互、权重及支持评分器，
并通过参考和文本路径影响前序共享网络。融合BCE另外更新CRS及β。
移除目标外观直接输入不等于隔离前序梯度：参考来自共享Decoder，可含全局上下文，其他候选也可能
把当前目标作为参考；原CRS BCE的梯度不变。若显式设detach_inputs=True，继续沿用原v5截断语义。

### 日志与验证接口

沿用`log_interval=50`输出，不新增每iter额外行；报告`loss_birs_binding`、
`birs_binding_samples`（有配对图像数）、`birs_binding_pairs`（正负对数）、
`birs_binding_win_rate`（正分差胜率、平局半分）、`birs_binding_gap`（平均d正−d负）。
改对/改错/批大小按当前全局batch整数输出；训练中的最终验证指标仍为融合结果。
可继续使用`branch.diagnostics()`取得参考/目标索引、真实/对照支持、分差及本次绑定监督配对。
单独`_score_local`测试固定参考/几何/文本时改变候选外观，输出必须逐值不变；
整模型改变候选外观可能改变聚类、CRS或参考上下文，不能要求整模型不变。

### 局限和消融

- 反事实几何交换不一定破坏描述相关关系，绑定监督可能含噪声；不能宣称所有干预语义有效。
- 当前同簇正负对可能稀少，应观察binding_samples/pairs；不以放宽到错误标注来凑满batch。
- 几何仍可能被评分器忽略；移除直接外观输入和加损失不是已证明的性能保证。
- 文本只描述外观或参考不可见时，关系支路可能无帮助，原CRS仍承担基本定位。
- 默认0.5损失权重可能改变前序训练，应与0、0.1、1同配置比较；不把测试集用于选权重。
- 与当前v5相比同时改变了输入和监督，推荐再做v7(binding_loss_weight=0)以区分两者贡献。

### 实现验证

v7专项15项CPU检查通过：直接评分对候选外观逐值不变；独立参考/文本输入有梯度；
绑定损失独立反传能更新参考、几何、交互和支持评分参数，但不更新β；两项全候选BCE口径不变；
无参考/单参考/无GT/无有效框安全；模拟DDP计数及全局有效图像归一化正确；
旧v5与v7权重不能误混；损失权重变化不改变推理参数；真实REFHead训练/评估及前缀输出走通。
连同v1–v6、初始化/恢复、BCEM/Grab/几何和可选分支，共274项相关CPU检查通过。
未启动正式训练或全量GPU性能实验，不能据此宣称v7性能提升。

## v5训练与评估统一的融合权重倍率（2026-11-30）

配置项`birs_beta_multiplier = 1.0`传入`model.head.birs.beta_multiplier`。
v5训练和评估前向均使用：`z_final = z_CRS + (β × beta_multiplier) × d`。
目的是控制反事实残差参与融合的强度；不改变参考选择、聚类或候选前缀的规则。
训练时不同倍率可通过梯度改变后续学到的表示；测试时只改变固定分数的融合强度。
倍率1保持旧结果，倍率0关闭残差（保留原候选前缀），倍率2/5/10分别放大相应倍数。
训练的融合BCE使用放大后的logit，梯度通过乘法传到β和关系评分器，原CRS BCE的权重不变。
倍率不是loss权重，不会直接乘原CRS或检测损失；倍率0也会关闭残差路径的训练梯度。
该值不写入state_dict、不计入策略签名，无新增参数，旧配置缺省为1，旧权重可严格加载。
它保存在实验配置中；恢复训练应保持同一倍率，改变倍率属于改变训练设置，而不是无损续训。
这不是`max_strength`：复测旧模型必须保留其原有`max_strength`，不能通过修改上界来代替倍率。
v6概率门控融合不使用此v5参数，其他版本保持原流程。

命令行覆盖应使用`--cfg-options model.head.birs.beta_multiplier=10`，
而不是仅覆盖顶层`birs_beta_multiplier`（配置文件执行后字典不会自动重新求值）。
仅测试旧权重也可覆盖倍率，不需要重新训练；正式倍率应在val选定后锁定再测test。

## 当前v5可选配置：置信度过滤、最近最多4个参考、三项关系编码（schema15）

更新：2026-11-29。仅扩展v5参考检索/关系输入，**仍是v5的差值logit残差与联合训练**，
没有引入v6独立事实BCE、辅助排序损失或候选门控。当前总开关若仍为v6，本节配置不会自动启用。

### 动机

原最近8邻居可能包含低检测分的背景框及重复、无关证据。先按前景置信度过滤，再取少量近邻，
减少不可靠参考；移除显式逐元素乘积简化关系输入，但保留文本稀疏加权，让模型选择有用参考。
这是待验证修改，不保证过滤后能保留描述中的真正参考物，也不保证性能提升。

### 配置与完整数据流

```python
birs_version = "v5"
# 以下位于v5的birs字典：
neighbour_topk = 4
reference_confidence_threshold = 0.2
use_pair_product = False
```

1. BEiT-3/SimFPN/检测decoder正常产生Q个候选（未开检测Top-K时通常Q=256），经可选Grab/BCEM
   得到候选特征`[B,Q,256]`，CRS输出`[B,Q,1]`。原检测器监督不变；这些步骤仍由各自开关控制。
2. 候选特征聚成8簇，取CRS前3个候选所属簇；在前32个排名里找到最远的同簇候选，将它之前的
   所有排名纳入连续前缀，至少5个、最多32个。不是只保留某一簇，也不是固定Top4。
   用`target_valid[B,K]`处理batch补齐，K为所选前缀的batch最大长度。
3. 参考来自pre-BCEM decoder特征经过refer_adapter，检测Top64后IoU≥0.8去重，不回填。
   用检测前景概率严格>0.2过滤，再对每个目标排除自身及任何IoU>0的框，按中心距离取最近最多4个。
   每个目标参考不同，合法数量0–4，无距离半径、不补齐；参考之间不是严格零重叠。
4. 每个候选/参考分别256→128；方向与距离3维经几何MLP→128。
   拼接`[候选128;参考128;几何128]`形成`[B,K,H,384]`，**不含候选×参考**。
   关系MLP(384→128)、GELU、LayerNorm得到`[B,K,H,128]`。
5. 关系token作为Query读取完整文本token（文本256→128），经交叉注意力、残差和LayerNorm，
   仍为`[B,K,H,128]`。Linear(128,1)产生参考权重logit，masked sparsemax分配权重，
   加权求和得到`[B,K,128]`关系证据。保留稀疏加权，**不是取最大值**。
   `allow_null=False`：有合法参考时不能主动选null，但可以将部分参考权重置零；无参考走安全空证据。
6. 拼接`候选128+非padding文本均值128+关系证据128`，支持MLP(384→128→1)产生事实支持A。
   固定目标、参考特征及参考集合，只循环交换“参考—相对几何”的对应关系，默认2组对照，
   用同一套关系编码/文本读取/稀疏汇聚/支持MLP产生C，计算`d=A-mean(C)`。
7. 最终logit为`z_final=z_CRS+β*d`；β是全局可学习标量，不是v6候选级概率门控。
   当前v5配置保留原`initial_strength=0.5,max_strength=2.0`，本次未改；归档20261125实验初值为0.1，
   若要以该实验为对照，应明确设置同样的0.1，避免同时改变其他因素。
   v5要求至少2个合法参考才能产生可交换分差；只有0/1个时d和残差为0，保留原CRS分数。
8. 仅连续自适应Top-N输出重排序结果，未进入前缀的候选不输出；但两项定位BCE仍监督全部有效候选。

### 损失与梯度

保持原v5口径：原检测损失不变，CRS BCE×1、融合后BCE×0.5；使用原Hungarian refer标签，
不是v6的IoU分段标签。不增加独立事实BCE、CF排序或gate损失。
`detach_inputs=False`仍为默认配置：融合BCE既更新关系评分器、β，也能更新CRS及前序特征；
聚类、参考检索及预测框转几何的离散/截断路径不因此变为可微。没有v6的20轮延迟或强制梯度隔离。

### 日志

v5训练日志跟随原`log_interval`（当前50），每50个iteration和epoch最后一个iteration打印一条原训练日志，
在同一行增加`birs_corrected_count: X, birs_harmed_count: Y, birs_batch_samples: N`，
不再每个iteration单独输出BIRS日志。
以同次前向的原CRS和v5最终排名比较Top1 IoU≥0.5是否正确；不同正确框之间换位不算改对/改错。
X/Y/N是当前全局batch的整数计数，DDP先求和，不是累计均值、不是整轮总数，也不是与独立BASE比较。
loss与计数使用同一原日志频率，训练不增加模型前向，仅增加3个小计数归约。
验证/最终测试仍报告原有最终输出的Top1/Top5/mIoU，不增加v5逐样本审计或额外推理。
本次计数/DDP求和与日志测试检查未改变原loss数值，并验证log_interval=2、共3次iteration时，
仅在第2和最后第3次输出各自当前batch的整数计数，不输出第1次，不将计数平均。未启动正式训练。

### 兼容与实验启动

旧v5配置缺省阈值None、`use_pair_product=True`，仍为最近最多8个、四项512维输入及原schema6/7；
旧权重按归档配置可测试。本节新版为schema15，三项384维输入和检索策略严格校验，不能直接resume
旧v5训练权重。不修改v6的参考、编码、损失或策略签名；v3等其他版本不受影响。
只更新了v5配置分支，没有自动更换当前`birs_version`、work_dir或用户的加载路径。
启用v5训练时务必将当前v6专用`birs_restart_resume_from=None`，该入口明确只支持v6；
从头复现实验还需将其他resume/finetune/load入口设None，并对齐BCEM、teacher、初始β和batch设置。

验证：73项相关CPU回归通过，随后新增的v6归档逐值对照也通过，共74项不同检查。
新v5专项8项覆盖先过滤再取近邻、最多4个/重叠排除、三项输入、分块前向/联合梯度、0/1参考回退、
旧配置数值兼容与混用拒绝、非法参数，以及共享实现调整后v6策略摘要/分数/注意力/损失与
20261129_001324归档实现逐值一致。未启动正式训练。

## 当前v6：事实关系定位、反事实可靠性门控与融合（schema=14）

更新：2026-11-28。仍为`ProbabilityBindingResidualScoring`，旧配置及关闭BIRS的路径保留。
以下当前方案优先；后文schema8–10保留为历史实验说明，不代表当前工作配置。

### 动机与改动目的

对第35轮旧v6的512条均匀Val诊断发现，关系分差有弱区分度，但并非稳定的目标身份量。
真实支持与打乱支持没有各自的直接定位监督；差值接近0经sigmoid成为0.5，又被等权融合，
会把大量CRS低分干扰物抬高。因此，先训练真实场景的关系定位能力，反事实仅做辅助，不先假设
它已经是可与CRS互换的概率。当前按要求保留最终融合，但不再固定各占50%，也不使用分差概率融合。

### 做法及数据流

1. 原BEiT-3/SimFPN/检测decoder/可选Grab和BCEM/CRS完全沿用既有配置。
   CRS输出`[B,Q,1]`，原CRS BCE保持原计算、原标签、原候选范围和原权重。
2. 沿用聚类自适应Top-N：8簇，CRS前3个种子，N在5–32内；batch对齐为K个槽位。
   保留`target_valid[B,K]`和原query ID，不向预测集合插入GT。
3. 保留pre-BCEM参考池：检测置信度Top64后按IoU≥0.8去重，不回填；过滤检测置信度≤0.2的框，
   排除自身及与目标正面积重叠的框，每目标按中心距离取最近最多4个参考。
   筛选顺序是**置信度过滤后再取最近**，不是先取4个再删低分框。检测置信度是分类头
   softmax前景类概率，不是CRS分数；不用GT或其他标注。参考之间仍只做IoU≥0.8去重，
   不保证彼此零重叠。距离按图像短边等比例坐标计算，不设置最大距离半径。
   合法参考池数量在0–4之间、不足不补齐；文本引导的sparsemax还可进一步将部分参考权重置零，
   因而实际有贡献的参考数可少于4。但没有额外“预测数量”的头，足够合法参考时仍会取满4个。
   无合法参考时回退CRS，只有1个时可做事实定位/门控，至少2个才参与反事实辅助。
   目标、参考、文本、CRS分数以及框进入BIRS前全部detach；前序继续正常训练，不是冻结BASE。
4. 目标/参考256维投影到128维，方向距离几何3维投影到128维。
   当前`use_pair_product=False`：每个候选—参考组合只拼接`[目标128;参考128;几何128]`，
   形成`[B,K,H,384]`，不再加入目标与参考的逐元素乘积。经过Linear(384,128)、GELU、
   LayerNorm得到`[B,K,H,128]`，H≤4（batch内可用mask补齐）。
   每个关系token作为Query读取完整文本token（Key/Value），经残差与LayerNorm仍为128维。
   Linear(128,1)给每个参考产生权重logit，用masked sparsemax得到参考权重，
   加权求和形成`[B,K,128]`关系证据。**保留稀疏加权，不取最大值**；
   多个参考可共同参与，部分权重可为0。拼接目标128、非padding文本token均值128、关系证据128，
   经支持MLP(384→128→1)得到真实支持`A[B,K]`。只有关系编码器的输入从512减到384，
   最终支持MLP本来就是384输入，不受此次修改影响。至少1个合法参考即可训练事实定位。
5. 保留原几何循环交换，不换特征、不换目标；同一评分器产生`C[B,K,P]`，P默认2。
   至少2个合法参考才参与反事实辅助。分差`d=A-mean(C)`不再独立做BCE，也不作为推理概率，
   而是作为候选级可靠性门控的一项输入。只有一个参考时d=0，不虚构反事实证据。
6. 事实独立得分为`sigmoid(A)`，与截断梯度的CRS概率做可学习融合：

   $$g_j=\sigma\!\left(\operatorname{MLP}_{3\to16\to1}
   ([\operatorname{sg}(A_j),\operatorname{sg}(d_j),\operatorname{sg}(z_j^{CRS})])\right),$$
   $$p_j^{final}=(1-g_j)\,\operatorname{sg}(p_j^{CRS})+g_j\,\sigma(A_j).$$

   MLP采用Linear(3,16)、GELU、Linear(16,1)，输出层权重置零、bias初始化为logit(0.05)，
   初始每个候选保留95%的CRS概率。这个初值不是不下降的保证。门控输入全部截断梯度，
   后续通过两路定位误差的相对优劣学习，而非仅由融合BCE间接学习。
   至少一个合法参考才融合；无参考候选保留原CRS概率。实现用float32的logsigmoid/logaddexp计算
   稳定融合logit，避免极端概率被clamp截断梯度。无外部模型、无GT参与推理，不增加第二套评分器。

### 训练损失与梯度

`L_total = L_BASE + 1.0 L_factual + 0.1 L_cf_aux + 1.0 L_fusion + 0.1 L_gate`，默认系数均可在配置修改。

- `loss_birs_factual`：对选中且有参考的预测候选，用唯一refer GT算IoU；严格>0.5为正、严格=0
  为负，0<IoU<=0.5忽略。按该图合法正负候选自然数量平均BCE，再按全局有效图像平均。
  不再将正负两组各占一半，避免人为构造50%目标先验；但该概率仍条件于Top-N检索池，不能宣称
  已在全候选中完成概率校准。没有合法正例或负例时跳过，不把未召回目标的图强制当作全负样本。
- `loss_birs_cf`：只在能交换的预测候选中取上述正例，以及CRS最高的最多8个合法零IoU负例。
  计算`mean softplus(d_negative - d_positive)`，按每图全部正负对平均，再按全局有效图像平均。
  它只辅助区分目标和困难干扰物，不强制每个打乱都让分数下降，不额外加入绝对正间隔。
  该项仍有“目标对绑定破坏更敏感”的弱假设，所以保留较小系数并须做关闭消融。
- `loss_birs_fusion`：在与事实BCE相同的候选/IoU标签/有效样本上，对融合概率计算BCE，权重1。
  计算该训练损失时将门控g也detach，**只更新事实评分器，不更新门控**。
  没有新增Hungarian/IoU标签冲突；缺少合法正负对时同样跳过。CRS概率已经detach，不能改变CRS。
- `loss_birs_gate`：在同样的有效图像/候选/IoU标签上，计算两路截断梯度的逐候选BCE误差：

  $$e_j^{CRS}=\operatorname{BCELogit}(\operatorname{sg}(z_j^{CRS}),y_j),\quad
  e_j^{rel}=\operatorname{BCELogit}(\operatorname{sg}(A_j),y_j),$$
  $$t_j=\mathbb{1}[e_j^{rel}<e_j^{CRS}],\quad w_j=|e_j^{CRS}-e_j^{rel}|,$$
  $$L_{gate}=\frac{\sum_j w_j\operatorname{BCELogit}(\ell_j^{gate},t_j)}{\sum_j w_j}.$$

  关系分数更符合GT时鼓励打开，否则鼓励关闭；两路误差完全相同时权重为0，不给任意标签。
  分子分母按DDP全局有效候选归一化，不按每图正负各半；全无权重时安全返回0。
  该损失只训练门控，标签、权重、输入都detach，不能通过改变评分器来取巧。
  这是候选级定位可靠性监督，不等价于整图Top1改对/改错监督，无法保证每次重排净收益为正。
- 不再计算旧分差独立BCE、旧等权融合BCE或旧融合排序损失。当前融合监督只针对事实概率的可学习融合。
- 新增损失全部只更新BIRS。模块强制`isolate_upstream=True`、`detach_inputs=True`并分组裁剪；
  不可通过遗留False配置意外恢复联合梯度。原CRS BCE仍正常更新CRS及前序网络。
- 同一份事实/对照前向服务四项新损失，不重跑主干或decoder；门控仅增加极小MLP。
  事实/融合/CF按各自全局有效图像数归一化，门控按全局误差优势权重和归一化。
  没GT/没参考/全padding/全退化框/无合法正负对安全跳过，保留零梯度参数连接。

### 输出、评估与配置

当前配置为：

```python
scoring_objective="factual"
supervision_mode="iou"
ranking_mode="fusion"
factual_loss_weight=1.0
cf_aux_loss_weight=0.1
enable_factual_fusion=True
fusion_loss_weight=1.0
fusion_initial_probability=0.05
fusion_gate_mode="candidate"
gate_loss_weight=0.1
neighbour_topk=4
reference_confidence_threshold=0.2
use_pair_product=False
isolate_upstream=True
```

- `ranking_mode="fusion"`（当前默认）：自适应Top-N中按可学习融合概率排序，输出最终目标框；
  无参考候选保留CRS分数，并与其他融合候选共同排序。整图无参考回退原CRS前缀。
  原CRS BCE不变，融合损失只学习关系评分器，门控通过独立相对可靠性监督训练，不影响前序参数。
- `ranking_mode="crs"`：旁路验证。最终框、分数、候选输出范围仍完全走原CRS；
  BIRS正常训练，但不重排、不裁掉原输出候选。同次验证报告`CRS`、`BIRS-factual`、`output-crs`
  各自Top1/Top5/mIoU，并额外打印事实排序相对CRS改对、改错、净变化。
  最终输出的corrected/harmed为0是设计结果，不代表没有训练BIRS；看额外的factual统计。
- `ranking_mode="factual"`：选中Top-N中按真实支持A排序，不用差值、不融合。具备参考的候选先按A
  排序，缺参考的候选随后按原CRS顺序保留；整图无参考时回退CRS前缀。未训练模型保持原CRS回退。
  不把两路未校准logit混在一起比大小。该模式改变候选输出/排名，不保证性能提升。
- 三种输出模式使用同一训练目标/权重，可在测试配置中切换`model.head.birs.ranking_mode`，无需重训。
  保持`enable_factual_fusion=True`及`fusion_gate_mode="candidate"`，不要为对照CRS而删掉门控参数。
  输出模式不计入策略摘要；训练目标、损失系数、参考检索/几何、梯度隔离等仍严格校验。
- 原最佳checkpoint选择/文件夹命名规则不改，均取实际输出模式的指标；当前默认按融合Top1选best。
  若改为旁路则以CRS选best，
  不是自动选事实评分最好的epoch；分析BIRS须查看每轮事实指标或相应epoch权重。
- 新接口额外提供`birs_logits=A`、`birs_probability_mask`、`cf_eligible`、事实/对照支持和原分差，
  以及`fusion_logits`、`fusion_training_logits`、`fusion_gate_logits[B,Q]`、`fusion_gate[B,Q]`便于审计。
  后者在无参考/未选候选上为0。独立BIRS评估使用A，不误用raw_binding。
  日志`birs_fusion_alpha`为合法候选门控的均值，不再是全局标量；`birs_gate_accuracy/positive`
  为按误差优势加权的门控准确率/打开标签比例，`birs_gate_weight_sum`为监督权重总和。
  四项新loss均输出；评估打印CRS、事实BIRS及融合结果和改对改错及有效候选平均门控。
- `birs_start_after_epoch=20`仍表示第21轮启用。BASE第20轮续训入口继续支持，只扩展BIRS参数；
  BCEM/Grab/teacher、图像尺寸、数据划分及原优化设置仍由用户保持一致。
- 旧权重使用其归档配置（缺省`scoring_objective="difference"`），schema8–10前向与训练逻辑保留。
  原事实无融合版缺省`enable_factual_fusion=False`仍保持schema11和旧参数布局。
  缺省`fusion_gate_mode="scalar"`保留schema12全局alpha旧逻辑，含乘积的candidate模式为schema13，
  当前三项拼接版为schema14。
  新版拒绝直接resume旧标量/差值/无融合实验；从BASE初始化/续训新实验，
  不覆盖既有权重。旧模型始终使用其匹配的归档配置测试。
  新参考阈值也计入策略摘要，旧实验缺省`reference_confidence_threshold=None`时完全保持其旧参考池；
  当前v5/v6配置均可使用>0.2、最多4个；旧v5及v1–v4默认不变。不要用新参考规则冒充旧模型的原实验设置。
  旧v6缺省`use_pair_product=True`保留四项拼接及原权重形状；新版False使用schema14、三项拼接，
  结构/策略严格校验。旧权重仍按原配置测试，不能直接resume到三项拼接版；可用前述未训练BIRS
  重建入口，从旧第20轮前序权重初始化当前新BIRS。v3及旧v5仍保留乘积项，新v5支持去除；稀疏汇聚不变。

### 从尚未启用BIRS的旧实验续训当前v6（独立入口）

新增配置`birs_restart_resume_from=None`，默认关闭，不改变任何旧加载入口。
命令行等价为`--birs-restart-resume-from /路径/epoch_20.pth`。

例如使用`PropVG-birs6/20261127_152555.../epoch_20.pth`：已核对源epoch=19（人类第20轮）、
`head.birs.trained_steps=0`且无BCEM。可以设置：

```python
enable_bcem = False  # 源模型没有BCEM；不要只改顶层变量却保留model.head.enable_bcem=True。
birs_restart_resume_from = "/media/vision/lzy/PropVG/work_dir/aerialvg/PropVG-birs6/20261127_152555+val_top1=61.54+val_top5=80.11+val_miou=53.85+test_top1=61.74+test_top5=80.22+test_miou=53.93/epoch_20.pth"
base_birs_resume_from = None
birs_start_after_epoch = 20
```

目的：跳过已经完成的前20轮，但不把旧差值评分器/旧融合策略的权重带入新v6。
加载时只在内存中移除旧`head.birs.*`及对应优化器槽位，源文件不变；按名称迁移前序Adam状态，
严格恢复前序参数/缓冲区、参数组LR和scheduler，插入当前新初始化的BIRS（含新门控），
新BIRS优化器状态为空。epoch进度保留，第21轮执行新版BIRS，不会再次等待20轮。
沿用runner对旧scheduler保存时机的修正；总轮数仍为max_epoch，不额外重设预热或学习率。
本次best指标清零、独立选best，不复制旧实验best。

安全检查：源必须有完整训练状态和`trained_steps=0`；已训练、缺失计数、NaN等情况明确拒绝。
除BIRS外模型结构和优化器参数组/名称顺序必须匹配，不能用这个入口偷偷增加BCEM或改变CRS。
BCEM/Grab没有参数变化的行为设置、teacher、训练划分、图像尺寸等仍需人工保持一致，权重无法
验证全部实验条件。只支持`use_fp16=False`。不恢复完整RNG/数据加载器状态，不保证跨进程逐位复现。

与`base_birs_resume_from/resume_from/finetune_from/load_from`互斥。以后恢复这次新实验时，
先把`birs_restart_resume_from=None`，再使用正常`resume_from`匹配新配置。
旧BIRS曾参与训练的晚期checkpoint被此入口拒绝，避免把受旧分支训练影响的模型当作未启用基线。

验证（2026-11-29）：7项新增CPU专项覆盖前序下一次Adam更新一致、新分支参数与动量重建、
旧参数槽位删除、DDP名前缀、源checkpoint不被修改、缺字段/已训练/结构不匹配/AMP等拒绝。
另外已实际在CPU构建当前完整模型（BCEM=False）并加载上述真实epoch_20.pth，严格恢复成功，
下一轮为21、BIRS可激活、新BIRS优化器状态为空；恢复的三组LR为[4e-5,4e-4,4e-4]。
未做正式训练或GPU性能评估，源权重文件未修改。

### 尚未解决的边界

三项关系编码更新检查（2026-11-29）：65项相关CPU测试通过，新增5项专项验证三项拼接的
精确输入/维度、稀疏加权公式与无效参考mask、checkpoint分块前向反传、旧版True路径逐值一致、
以及真实head新增损失后前序梯度和一次Adam更新仍与BASE一致。未启动训练。

参考池更新检查（2026-11-29）：61项不同CPU检查通过（60项相关回归及1项补充真实前向检查）。
6项参考筛选专项覆盖严格>0.2、先过滤再取近邻、最多4个、自身/重叠排除、零参考回退及反传、
旧版无阈值行为与策略摘要、非法参数；真实前向导出的有效参考均满足阈值且不超过4个。
未启动正式训练，数量稀疏性和性能收益仍需实验验证。

真实支持直接监督能否学到有效关系仍需新训练验证；目标特征已经包含上下文，不可把两阶段简单等同于
纯外观/纯关系。无关系描述、多解标注、参考漏检、预测框不准、稀疏读取塌缩、Top-N之外不可召回等
问题仍存在。反事实交换不等于严格因果识别。本版不承诺提升，也不会自动搜索test融合权重。
门控可能学得接近0，表示关系分支当前无益，不强制它打开；也可能仅依赖A和CRS而忽略d。
事实概率仍条件于候选池，融合BCE也不构成完美校准保证。5%初始化不能保证不改错，必须比较净纠正量。
必须做同预算的门控去d、打乱d消融，并比较净纠正数/Top5损失，才能证明反事实信息有独立价值。
不能把单个候选BCE优劣直接视为整图排序改善；训练/测试候选分布变化及动态标签仍是潜在局限。

候选门控版验证：278项相关CPU回归通过，随后补充的“帮助时打开、伤害时关闭”方向测试也通过
（共279项不同测试；门控专项7项全部通过）。覆盖门控/评分器/前序梯度边界、精确融合公式、
优势权重及DDP归一化、误差相同时无门控监督、无参考回退、输出模式切换和评估平均门控统计。
真实head全部新增损失反传后，前序梯度、独立裁剪及一次Adam更新与BASE逐值一致。
这是CPU逻辑回归，不是多GPU实训或性能提升证明，未启动正式训练。

此前标量融合验证：272项相关CPU回归通过，额外6项融合专项覆盖精确概率公式、极端logit、无参考回退、
alpha在帮助/伤害情形下的梯度方向、融合BCE对BIRS和alpha有梯度但对前序无梯度、三种输出模式
共享权重与训练目标、DDP归一化/空监督，以及真实head加入全部融合损失后前序梯度和一次Adam更新
与BASE逐值一致。评估额外打印和记录alpha；未启动正式训练或GPU性能评估。

此前无融合事实版验证记录：266项相关CPU回归通过。新增8项事实版测试覆盖事实BCE/辅助公式、单参考可训练但不算CF、
空GT/无参考/全padding/无效框、分布式归一化、GT不参与推理、两种输出模式权重切换、事实评估及
改对改错审计、新训练循环采集损失并记录训练状态。真实REFHead旁路输出、原任务损失、前序全部梯度
及裁剪后一次Adam更新与BASE逐值一致。旧v6和v1–v5及其他保留模块包含在回归中。
仅做CPU逻辑检查，未启动正式训练或GPU性能评估。

## 历史v6：独立分差概率监督与等权融合（schema8–10，仅供复测）

更新日期：2026-11-28。实现：`propvg/models/heads/binding_residual_v6.py`，
`ProbabilityBindingResidualScoring`。v6独立接入，保留v1–v5、BCEM、Grab及关闭BIRS时的旧流程。
v5仅提取一个可覆写的融合函数，历史公式、参数、策略摘要、初始化与训练损失不变。

2026-11-27训练修正：当前配置显式使用`supervision_mode="iou_balanced"`、
`separate_gradient_clip=True`、`start_after_epoch=20`。两个新增监督统一为IoU标签，独立BCE正负组均衡；
BIRS参数与前序参数分别裁剪；前20轮完全不执行BIRS，第21轮起训练和融合。
早期v6不含这三个配置项时仍保留原schema=8语义，以便复测`20261127_104545`等已有权重。
修正版使用schema=9，不应直接resume前一轮失效的v6实验；其权重仍可配归档配置正常测试。

**2026-11-28强隔离修订（当前配置，schema=10）：** `isolate_upstream=True`。
所有CRS之后的新增损失（包含最终融合BCE）只能训练BIRS，不能回传CRS、BCEM、Grab、检测器或BEiT-3。
该策略在模块内部强制输入detach和分组裁剪，不能被遗留`detach_inputs=False`覆盖。
REFHead保留BASE原始`loss_refer`计算，不再用BIRS提供的CRS BCE替换它。v1–v5逻辑不变。
旧v6配置不含此字段时维持原schema8/9语义，专供历史复测；旧权重仍用各自归档配置测试。
新隔离实验应从BASE初始化/续训，而不是直接恢复已被联合训练改变的v6 checkpoint。

### 1. 动机与边界

v5通过`CRS logit + β×(真实支持−平均打乱支持)`修正候选得分。但现有实验中，β约0.1、
修正量远小于CRS候选分差；直接用关系分差排序又明显弱于CRS。这说明同时存在判别监督不足和
分数尺度不匹配，不能仅放大β，也不应把每个样本的微小分差标准化成强证据。

v6保留原关系构造，把关系分差直接作为独立定位logit，使用refer标签进行BCE监督；随后在概率空间
与CRS等权融合。目的在于让关系分支先承担清晰的候选判别任务，而不是只靠弱残差间接学习。
这并不保证概率已校准，也不保证性能提升；错误且自信的BIRS仍可能破坏CRS。

本模块只读图像、完整文本、模型预测候选，以及训练时唯一refer GT；不需要teacher、其他目标GT、
参考物标注、关系标签、文本解析或额外模型。配置中已有teacher/辅助GT开关不会被v6自动修改；
若实验要求完全不用额外检测监督，请自行保持`teacher=False`、`use_auxiliary_gt=False`。

### 2. 数据流：保留v5关系读取，不增加新的目标生成器

设batch为B，进入定位的query数为Q（默认256，开启检测Top-K时可能更小），特征宽度C=256，
文本长度L≤64，BIRS宽度D=128。

1. **基础预测**：原检测器给出框`[B,Q,4]`、特征`[B,Q,256]`与检测置信度；
   原BCEM可选增强目标特征；CRS正常计算logit/probability`[B,Q,1]`。
   目的：保留原有候选生成与基础定位能力。
2. **竞争集合**：沿用v5确定性聚类和连续Top-N策略，默认8簇、CRS前3名种子、N在5–32内。
   batch内对齐后为K个槽位，附`target_valid[B,K]`，padding不参与评分或损失。
   目的：只细化基础模型最有希望的候选，仍按旧策略仅输出该前缀。
3. **参考池**：原始decoder特征经refer_adapter得到pre-BCEM参考特征；检测置信度Top-64后
   IoU≥0.8去重、不补齐。每个目标排除自身query和与它有重叠的框，从剩余框选最近最多8个。
   局部参考为`[B,K,H,256]`，H≤8；参考彼此仅沿用全局去重，不额外保证零重叠。
   目的：形成目标专属的局部物体配置，不把潜在参考物当成GT。
4. **绑定token**：目标与参考投影到128维，几何`[B,K,H,G]→128`；
   G由原`geometry_mode`控制，新配置为方向/距离3维，旧配置缺省legacy9维。
   `[目标;参考;几何;目标×参考]`为512维，经MLP得到`[B,K,H,128]`。
   目的：在汇聚前绑定“什么物体”和“在哪个位置”，避免分别平均语义与位置。
5. **文本条件读取**：局部token对完整文本`[B,L,128]`做4头交叉注意力，残差LayerNorm；
   文本条件sparsemax选择参考，汇聚为`[B,K,128]`；拼接目标/句子/参考汇聚共384维，
   经`384→128→1`得到支持分`[B,K]`。默认禁止有邻居时主动选择null；无参考固定回退。
   目的：从完整表达式学习哪些邻居组合有用，不显式解析参考词。
6. **配对反事实**：固定目标、文本、局部参考成员与外观，只对合法邻居的几何做确定性循环交换；
   同一评分器计算原支持A`[B,K]`与两份打乱支持C`[B,K,2]`。
   目的：测量分数对参考语义—几何对应的依赖，不把任意交换强行标成负场景。
7. **独立定位概率**：

   $$d_j=A_j-\frac1P\sum_{p=1}^{P}C_{jp},\qquad p_j^{BIRS}=\sigma(d_j).$$

   不标准化，不使用温度或可学习β；输出可散射回`[B,Q,1]`。
   至少两个合法参考才具备交换资格；不足两个、文本全padding或无效候选不参与新增损失或融合。
8. **无参数融合与输出**：

   $$p_j^{final}=\frac{p_j^{CRS}+p_j^{BIRS}}2.$$

   仅对选中且具备有效交换资格的候选融合，其余保留原CRS概率；按最终概率重排前缀、输出最高分框。
   `final_logits=logit(p_final)`供BCE和排序使用，内部通过log-sigmoid/logaddexp在float32稳定计算，
   避免概率饱和后的硬clamp截断梯度。没有任何新框回归。
   未发生优化步骤的eval保持CRS回退；正常训练后测试只运行一次BIRS评分流程，不运行辅助前向。

当BIRS对所有有效候选输出相同概率时，这些候选内部CRS顺序不变；但有些候选回退、另一些融合时，
二者之间不保证原顺序。逐样本标准化噪声被放大的问题被避免，但自信错误、参考不完整或混合回退仍可能有害。

### 3. 损失：保留旧BCE，新增独立BCE和最终排序

完整任务仍包含原检测等损失。BIRS启用后的定位部分为：

$$L_{loc}=w_{refer}L_{CRS}+0.5w_{refer}L_{final}
          +\lambda_{ind}L_{independent}+\lambda_{rank}L_{rank}.$$

上述λ是配置中的损失权重，不是融合权重；当前工作配置两者均为0.5，保留用户已有设置；
构造函数兼容缺省为0.1。默认`w_refer=1`。原CRS BCE不重复叠加，
由原`loss_refer`位置承接；原最终BCE系数0.5保持。若修改`final_mix`或两个新权重，以配置为准。

- **原CRS BCE**：当前隔离版保留BASE原始概率BCE、候选范围、标签、归约与权重，不由BIRS替换。
  历史联合v6则沿用BIRS封装的有效候选BCE和原样本有效性判断。
- **最终BCE**：所有有效候选，使用最终融合logit；Top-N之外仍保留CRS得分与原完整监督。
- **独立BIRS BCE（修正版）**：直接用唯一refer GT计算IoU，IoU严格>0.5为正、严格=0为负，
  0<IoU≤0.5忽略，与新增排序项完全一致。只在选中、有效、能交换的候选中计算；
  缺少合法正例或负例时跳过，不要求Hungarian匹配query必须在Top-N。
  每图使用`(mean(positive BCE)+mean(negative BCE))/2`，避免几十个负例主导一个正例；
  再对全局有效图像平均。该分支绕过CRS/融合，不使用teacher或参考物GT。
  旧`supervision_mode="legacy"`继续使用最初v6的Hungarian BCE，专供历史复测。
- **最终排序损失**：只通过唯一refer GT，选择IoU严格大于0.5的正候选，以及IoU严格等于0的负候选；
  中间区域忽略。在具备交换资格的Top-N内，取CRS分数最高的最多8个合法负候选，计算：

  $$L_{rank}=\operatorname{mean}_{p,n}\operatorname{softplus}
        (\tilde z_n^{final}-\tilde z_p^{final}).$$

  无新增margin超参数。每图平均全部选中正负对，再全局有效样本平均。
  正候选已领先时该项仍有梯度但逐渐减弱；排序错误时推动纠正，也覆盖原Top-1正确的保护场景。
  没有合法正负对时跳过，不向候选集合插入GT框。准确率评估仍沿用IoU≥0.5，不改原指标定义。

修正版不再让同一个正确覆盖框在两个新增损失中分别被标成负/正；但原CRS/最终BCE仍保留单Hungarian
标签，因此旧目标与IoU目标之间仍有差异，不能声称全部任务监督完全一致。均衡BCE也不等于真实先验下
的概率校准，独立分支不是唯一参考物识别器，等权融合仍可能在BIRS判别不足时改错。
多卡按全局有效样本数归一化；某rank完全无新增监督时保留参数零梯度连接，避免DDP悬挂/unused问题。

### 4. 梯度：当前版所有新增监督仅训练BIRS

| 损失 | 前序特征网络 / CRS | BIRS评分器 |
|---|---|---|
| 原CRS BCE | 原样更新 | 无 |
| 原最终BCE | 不更新 | 更新 |
| 独立BIRS BCE | 不更新 | 更新 |
| 新最终排序 | 不更新 | 更新 |

当前`isolate_upstream=True`时，对目标/参考特征、文本、检测框/分数以及CRS概率/logit统一detach，
再进行BIRS聚类、关系打分和融合。最终BCE、独立BCE、排序损失共享这一份BIRS计算图；不再需要
重复的detached辅助前向。只detach输入，分差和BIRS网络输出仍可导，因而评分器仍能学习。
保留未detach的原始CRS logit仅用于历史接口兼容；REFHead丢弃BIRS封装的CRS损失，
使用调用BIRS之前已算好的BASE BCE。新增损失不能沿原始CRS logit漏回前序。

模块内部强制`detach_inputs=True`、`separate_gradient_clip=True`。分别对非BIRS参数和BIRS参数
使用原`grad_norm_clip`，防止辅助梯度通过全局norm间接改变BASE更新。优化器参数组、学习率及
原任务损失权重不变；此策略不是冻结BASE：BASE仍正常受到原检测/定位/其他原有任务监督。

历史`isolate_upstream=False`/缺省路径完全保留：普通BIRS前向用于最终BCE，独立前向用于两个
辅助损失；`detach_inputs=False`时最终BCE仍联合回传。该路径只用于复测原schema8/9实验。
当前隔离策略不保证BIRS融合能改善推理，只保证新增损失不破坏前序梯度；独立BIRS的能力不足、
最终单Hungarian BCE与辅助IoU标签差异、等权融合和Top-N筛选的风险仍存在。

### 4.1 前20轮原模型，第21轮开始BIRS

`birs_start_after_epoch=20`明确表示**完整等待20轮，首个启用轮次为21**，不是第20轮。
0表示立即开启，不冻结原模型、不重置优化器，也不调整原学习率计划。

- 等待阶段：跳过BIRS聚类、Top-N、参考检索、关系评分前向、融合及所有BIRS损失。
  CRS仍按原路径评分并保留全部原候选；原检测、BCEM/Grab开关、原定位损失正常训练。
  BIRS参数不产生梯度，Adam不为它执行更新；构建模块仍使用原fork_rng，不消耗主模型初始化随机流。
- 激活阶段：使用本文v6修正监督和原概率均值融合，当前iteration改对/改错照常打印。
  这只是延迟执行，不保证第21轮刚启用时性能不下降；评分器此时仍从自身随机初始化开始学习。
- 模型`forward_train`已接收runner的0-based epoch，在head中写入BIRS的`training_epoch` buffer。
  该buffer与`trained_steps`一起保存：早期最佳checkpoint单独测试仍走原CRS，已训练BIRS的晚期模型正常融合。
  加载早期最佳权重会覆盖当前激活状态，不能错误沿用后续epoch状态。
- 断点恢复后runner按恢复的epoch继续设置阶段，不重新等待20轮；`--finetune-from`则是新一轮训练计数，
  若初始化权重本身已经训练20轮而希望立即训练BIRS，应设`start_after_epoch=0`。
- 三路验证：修正版且已激活的AerialVG验证/测试，从同一次前向提取CRS、独立BIRS、融合排名，额外打印
  各自Top-1/Top-5/mIoU及改对/改错/净纠正量，在线追踪同步记录；不重跑编码器或decoder。
  独立BIRS只排有合法反事实证据的候选，整图无证据时退回CRS前缀并记录fallback。
  原评估返回值、最佳模型选择、最终文件夹命名仍使用融合结果；等待阶段只输出原评估结果。
  多卡统计额外结果时只归约小型计数；与原分布式评估一样可能包含sampler补齐的重复尾样本。

### 5. 配置、兼容与分析接口

**从已训练20轮的BASE直接续训（新增入口）：**

```python
base_birs_resume_from = "/绝对路径/BASE/epoch_20.pth"
birs_start_after_epoch = 20
```

也可命令行追加`--base-birs-resume-from /绝对路径/BASE/epoch_20.pth`。
与`resume_from/finetune_from/load_from`互斥。保留BASE的epoch、已有参数Adam动量、参数组学习率和
scheduler状态，从第21轮继续；仅新增BIRS参数随机初始化且Adam状态为空。总轮次仍由`max_epoch`
决定（36表示继续21–36，共16轮），不是额外训练36轮。没有重设学习率或预热计划。
原BASE最佳指标不沿用、不复制BASE的best权重；本次实验独立选择最佳融合模型。
后续恢复这次BIRS实验时，先将`base_birs_resume_from=None`，再使用原`resume_from`并匹配配置。

安全边界：源文件必须是完整训练checkpoint，含`epoch/optimizer/optimizer_param_names/scheduler`，
不能使用纯权重；源不得已有BIRS。除新增BIRS外，模型参数/缓冲区名称与形状及优化器参数组顺序
必须完全一致，BCEM/Grab等结构设置需匹配，不允许缺失旧权重后随机补齐。当前不支持Apex FP16
参数扩展，使用`use_fp16=False`。相同结构但不保存在权重中的配置（teacher、图像尺寸、数据划分、
采样策略、损失权重等）仍须自行保持一致。未恢复BASE当时的完整RNG/数据加载器状态，因此不声称
与不间断训练逐位一致；保留的是模型、优化器和学习率进度。

该入口新增8项CPU检查，覆盖Adam状态按名称迁移、新参数无动量、下一步BASE更新逐值一致、
三参数组/空组、分布式保存名前缀、源checkpoint不被修改，以及结构/优化器/FP16错误拒绝。
包含原训练与评估关闭路径的254项相关CPU回归通过；未启动正式训练或真实GPU续训。

在`configs/aerialvg/PropVG-aerialvg.py`设置：

```python
enable_birs = True
birs_version = "v6"
birs_start_after_epoch = 20  # 第21轮才启用；0=立即开启。
```

版本块保留当前用户的`independent_loss_weight=0.5`、`ranking_loss_weight=0.5`、`ranking_negative_topk=8`；
当前新增`isolate_upstream=True`强制所有CRS后新增损失与前序隔离；原CRS BCE权重不变。
两个损失权重可设0做消融。新增`supervision_mode="iou_balanced"`、`start_after_epoch=birs_start_after_epoch`、
`separate_gradient_clip=True`。其他模块/数据/teacher/几何模式/工作目录及用户选择的版本开关不自动改变。
无需学习或指定融合系数，没有`initial_strength`/`max_strength`，也没有逐样本标准化。

原v6保留schema=8与原策略摘要；11月27日修正设置使用schema=9，包含监督/等待轮次/裁剪设置；
当前强隔离版使用schema=10，额外记录隔离策略及强制detach，禁止误把旧联合权重当成新训练状态恢复。
旧v3/v5或旧v6应使用各自原配置测试，不能把旧权重当新修正版直接resume；
基线初始化新实验请使用已有`--finetune-from`流程。旧关闭配置不创建v6参数，不改变基线RNG或权重布局。

接口保留原`raw_binding`、`paired`、`null`、`selected_support`、`selected_controls`、
候选/参考ID、前后排名、`output_mask`。新增：

- `birs_logits[B,Q,1]`、`birs_probabilities[B,Q,1]`：独立关系得分。
- `birs_probability_mask[B,Q]`：这些概率真正可用的位置；mask外的0.5占位不可当有效预测。
- `delta`在v6表示最终logit减CRS logit，**不再等于β乘原始分差**。
- 不再报告可学习`strength`；训练指标增加独立监督样本数、排序样本数、正负对数。
- 训练按原`log_interval`打印loss时，v6同时显示当前iteration的`birs_corrected_count`、
  `birs_harmed_count`及`birs_batch_samples`，均为整数数量，不是epoch平均比例。
  改对表示CRS Top-1的IoU<0.5、融合后≥0.5；改错反之，仅比较同次前向的排序。
  多卡在已有计数归约中全局求和，不增加collective；v6同时显示原先隐藏的`loss_birs_final`，
  其他版本仍保持原安静日志。在线追踪`train_current/birs_corrected_count`等记录对应当前打印iter。
- `tools/test_script/analyze_birs.py`兼容v6无β模型，并缓存上述独立概率/有效mask。
  旧`summarize_birs_audit.py`的命令行主函数仍有历史实验专属解释，不要直接当v6报告使用。

应验证：同checkpoint CRS/BIRS/融合三种排序，改对/改错、Top-5变化、独立概率校准、BIRS正负区分度；
以及“原始独立BCE/新增排序/概率融合”各自消融。历史联合训练下原CRS不是独立BASE，不能把训练总收益
全部算成推理重排收益。当前隔离版从同一个BASE checkpoint分叉后可检查前序梯度/更新的一致性，
但第三方CUDA非确定性仍可能导致不同运行的差异。任意几何交换不一定破坏文本关系，本版未把每个打乱场景强行标为错误。

### 6. 本次验证与未改动的问题

2026-11-28强隔离版：258项相关CPU回归通过。新增4项专项检查覆盖强制detach/裁剪、三个新增损失
分别及合计的上游零梯度、原CRS监督仍可导，以及真实REFHead与关闭BIRS的BASE在相同输入/随机状态下
原任务损失、前序全部梯度、裁剪后的梯度和一次Adam更新逐值一致。BIRS参数本身仍有非零梯度。
历史v6及v1–v5、BASE续训入口与其他保留模块均包含在回归中；未启动正式训练或GPU性能评估。

2026-11-27修正监督与延迟执行后，240项相关CPU回归通过。新增8项检查覆盖第20/21轮边界、
早期/晚期checkpoint阶段恢复、等待阶段真实head的损失及预测与BASE逐值一致、原始v6归档兼容、
IoU正负组均衡及两个新增损失的上游梯度隔离、分组裁剪、三路评估及hook清理。
同时覆盖BCEM前景避让、BIRS v1–v6、Grab、检测Top-K、关闭模块路径与训练/评估追踪。
未启动正式训练；这些检查不代表性能已经提升，也不等于整个项目全部测试通过。

`tools/test_birs_v6.py`共18项CPU专项检查，覆盖精确概率融合、极端logit、两个新增损失的上游梯度
隔离、原最终BCE的联合梯度、全候选BCE原权重、单一refer GT、有效参考mask、空/单参考、缺GT、
无正候选、分布式计数归一化、关闭新增损失、权重严格加载、基线初始化/RNG及真实head训练/测试。
结合v1–v5、方向距离、BCEM、Grab、检测Top-K、关闭/移除模块路径，共189项相关CPU回归通过。
随后增加iteration整数计数日志，多卡全局求和/当前而非均值打印等检查，与v3及训练追踪共63项复跑通过。
只完成CPU小型前向/反向检查，未进行正式训练、GPU吞吐测试或性能验证。

全tools测试还发现已有`CRS.text_pooler`直接使用`~lan_mask`的问题：整数0/1 mask取反成为负索引，
与布尔mask行为不同，导致原`tools/test_crs_text_pooler.py`中的5项测试失败（包括子测试共7处断言）。
已核对Git HEAD也有相同实现，非v6引入；本次为避免改变旧模型输出，未修正该处。
因此不能声称整个项目所有测试通过。v3/v4两项集成测试原来依赖配置默认打开BIRS，本次仅在测试
fixture显式设置`enable_birs=True`，不改变生产模型行为。

## 2026-11-24：仅方向与距离的3维几何编码

当前AerialVG配置顶层`geometry_mode="direction_distance"`同时设置BCEM与BIRS；BIRS v1–v6的各版本配置字典均显式包含`geometry_mode=geometry_mode`，不再在版本选择后统一追加赋值，实际解析结果不变。BIRS的几何对象是候选框中心到参考物框中心，不是BCEM的候选到背景采样段，也不是框边缘之间的距离。

令有效图像尺寸为$H\times W$，短边$S=\min(H,W)$，候选和参考物的像素中心分别为$c_i,c_j$：

$$o_{ij}=(c_j-c_i)/S,\quad d_{ij}=\|o_{ij}\|_2,\qquad
g_{ij}=\left[\frac{o_x}{\max(d_{ij},10^{-6})},
\frac{o_y}{\max(d_{ij},10^{-6})},\log(1+d_{ij})\right].$$

前两维联合表示单位方向，最后一维表示归一化中心距离；零位移编码为`[0,0,0]`。实现先将宽高归一化坐标乘`[W/S,H/S]`恢复等比例位移，再求方向和距离，避免宽高比及padding引入失真。

- 不再向评分网络送入原始位移、宽高比或按候选宽高归一化的位移。
- `geometry_projection`从`9→128→128`改为`3→128→128`；后续pair token和评分器维度不变。
- v3/v5对照只在原合法参考内部重绑定新的3维方向—距离，不再存在尺寸通道；v4仍交换中心位置并保留原物体尺寸用于合法性过滤，3维输入时由方向和距离恢复中心偏移。
- 参考Top-K、去重、近邻距离、IoU/coverage筛选、聚类前缀、null机制、残差融合、损失权重、联合/截断梯度开关全部不变。框宽高仍可用于采样或合法性判断，不再是几何MLP的输入。
- `geometry_mode`写入新BIRS策略摘要，避免使用相同版本名时静默混用3维和9维模型。schema沿用各版本编号，区别由参数形状及策略摘要共同校验。

兼容规则：参数缺省为`"legacy"`，原归档配置仍使用9维几何，原参数、策略摘要、初始化及前向保持；旧基线关闭模块时不受影响。旧BIRS模型必须配原配置复测，不能直接加载到3维模式。当前配置若要复测旧模型，顶层改为`geometry_mode="legacy"`，并匹配原版本、null设置及其他参数。新3维模式应另开训练，不是旧模型的无缝resume。下文历史版本中9维公式和流程专指legacy路径。

当前维度：v3/v4全局关系为`[B,K,R,3]`；v5选择局部近邻后为`[B,K,H,3]`（H≤8），投影后均为128维。几何坐标仍停止梯度，特征与评分参数按原开关训练。无额外标注、无新增损失；是否提升性能需重新训练对照验证。

验证：191项CPU回归通过，包含新几何前向/反向、历史v3/v5数值兼容、基线关闭路径、Grab及检测Top-K。`tools/test_geometry_encoding.py`另覆盖v1–v5新模式、非方图短边归一化、零距离、宽高/平移不影响几何、v4方向距离对照及混用权重拒绝；该文件8项测试复跑通过。未启动正式训练或GPU评估。

> 2026-11-20清理：旧独立 `relation_refinement` 模块及其专属实现、评估、分析脚本、测试和设计文档已移除，
> CRV实现、专用聚类辅助文件、配置、训练/推理接入、校验和文档也已移除。
> correctness观察预测头及其训练/评估接入、配置、专属测试和文档也已移除；普通定位指标和错误分析保留。
> BIRS v1–v5、BCEM、CRS及检测Top-K开关保留。旧归档配置里的关闭字段仍可接收，但不构建任何分支；
> 设置旧 `enable_relation_refinement=True` 会明确报已移除。历史测试记录中的该模块仅指当时的版本，不代表现可运行；
> 实验目录及其代码备份未删除。旧模块若需恢复可从Git历史取回。
> `enable_crv=False`及旧`crv`字典仅作兼容接收；设为True会明确报已移除。历史CRV测试记录仅代表当时状态。
> `enable_correctness=False`及旧`correctness`字典同样兼容接收，不构建任何参数；设为True明确报已移除。
> 移除correctness后180项CPU回归通过，包含原关闭配置的参数/RNG/逐值前向兼容、BIRS/BCEM/Grab、
> 检测Top-K和实验追踪；训练内验证与独立评估均保持Top1/Top5/mIoU，且GT不传入模型。未启动正式训练。
> 两个旧模块清理后191项CPU回归通过，包含旧关闭配置的初始化/RNG、严格权重加载及逐值前向兼容检查，
> 以及BIRS、BCEM、Grab、correctness、检测Top-K和实验追踪回归；未启动正式训练。

## 第五版 v5：候选专属近邻参考的关系竞争细化

更新日期：2026-11-20。实现：`propvg/models/heads/binding_residual_v5.py`，类名
`LocalBindingResidualScoring`。本版独立接入，不修改 v3/v4 源文件；下文保留历史版本说明。
2026-11-21修订：v5默认 `allow_null=False`，有合法近邻必须读取真实参考，防止学成主动全选null。
旧v5的可选null模式仅通过 `allow_null=True` 显式保留，用于已有模型复测。
配置通过 `enable_birs=True`、`birs_version="v5"` 启用。不自动改变用户设置的
BCEM、Grab、teacher、工作目录等选项；v3仍可通过版本开关独立选择。

### 1. 动机与修改边界

同一张航拍图中的不同候选，通常处于不同的局部物体配置中。全图前景池虽然覆盖较广，但也把远处、
与当前候选关系较弱的物体一起送入关系评分。v5 先为各目标假设建立独立的局部参考集，再利用完整文本
判断哪些邻居有用，使关系验证围绕该候选附近的场景展开。

这不是新增一个目标检测器，也不解析“黑车”“左边”等文本成分。不需要关系标注、参考物 GT 或新外部模型。
仍保留原 CRS 初始评分，以及 v3 的聚类自适应连续 Top-N、关系支持差、可学习残差和完整候选 BCE。
文本交互和sparsemax本来就存在于v3；本次核心变化是**候选专属、最多8个的零重叠近邻池**。
最新v5移除了“有邻居却可主动选null”的竞争路径，不改变v3/v4的null机制。
本版是待实验验证的结构改动，不保证性能提升，也不声称实现了严格因果识别。

### 2. 每一步的做法与目的

#### 2.1 保留 v3 的目标竞争集合

对原候选特征做8类确定性聚类，依据 CRS 前3名所属的簇，在前32名中找最远覆盖位置，得到至少5、
最多32个的连续排名前缀。所有中间排名都纳入，不仅保留某个簇。目的：保持原实验的可比较性，
仅对已有较高响应的目标假设做关系细化。

#### 2.2 先找可靠的前景参考池

使用原检测器前景置信度，从原解码器候选中**先取 Top-64，再按置信度以 IoU≥0.8 去重**，不补满。
参考特征仍来自 pre-BCEM 的原解码器，经原 `refer_adapter`；不因为 Grab 裁剪了目标集合而丢掉原参考池。
目的：不直接把256个候选中的低质量背景框都当作参考。Top-64仅是前景置信度排序上限，并非绝对置信度保证。

#### 2.3 每个候选分别选最近8个合法邻居

对于目标假设 i：

1. 排除与自己源 query ID 相同的参考。
2. 排除与自己有任意正面积交集的参考，要求 `IoU(target, reference)==0`。边界相接、交集面积为0的框允许保留。
3. 按候选中心与参考中心的欧氏距离排序，选最近至多 `neighbour_topk=8` 个。距离相同保留前景池原顺序。
4. 不足8个不补重复框，空槽严格掩码；每个候选的参考集独立计算，允许不同候选共享某个真实参考。

框先按原有效图像宽高归一化。计算距离时再乘 `[W/min(H,W), H/min(H,W)]`，恢复等比例距离：

$$d_{ij}=\sqrt{\left(\frac{x_j-x_i}{\min(H,W)}\right)^2+
                      \left(\frac{y_j-y_i}{\min(H,W)}\right)^2},$$

上式 x、y 为有效图像中的像素中心坐标；实现不依赖 padding 大小，不把非方图横向和纵向距离错误地等权缩放。
目的：邻居代表当前候选附近的独立物体，而不是同一目标的另一个框、局部框或包含目标的大框。

“零重叠”指**参考与当前候选**之间；参考彼此只沿用前景池的近重复去重，未强制所有参考之间 IoU=0。
这避免改变之前约定的 Top-64 去重策略，也不把真实不同但部分重叠的物体全部删除。

#### 2.4 文本筛选：最多8个，不是必须使用8个

沿用 v3 的共享关系评分器。目标、参考分别投影到 D=128；当前方向—距离模式的3维几何
（旧配置legacy为原9维）投影到128维。对每个邻居构造：

$$e_{ij}=\operatorname{MLP}([q_i;v_j;\phi(g_{ij});q_i\odot v_j]).$$

这些关系token读取完整文本T，再得到每个合法参考的evidence logit。新模式只在真实参考之间分配权重：

$$a_i=\operatorname{sparsemax}([\ell_{ij}]_{j\in\mathcal R_i}),
\qquad 1\le|\mathcal R_i|\le8,\quad\sum_{j\in\mathcal R_i}a_{ij}=1.$$

非法槽位永远权重0。有合法邻居时null槽位被硬掩码，不计算null评分；文本筛选后至少一个真实参考权重大于0，
最多8个，不是强制所有邻居都非零。只在整个邻居池为空时，固定零value占位槽权重为1，避免全掩码数值错误。
这是无合法参考的处理，不是可学习的“选择不使用参考”。不会填入自身、重叠框、低于前景池范围的框来凑数。
无额外softmax混合或参考权重下限。有效参考数量是模型选中的证据数量，不等于真实参考物数量。
本版采用稳定的 masked sparsemax，避免非法槽位的有限负占位数超过极低的合法 logit。
`allow_null=True`仅复现旧v5：合法参考与可学习null共同竞争，允许全部选择null；不是新实验默认行为。

汇聚关系后，沿用 v3 的目标＋句子＋关系汇聚 support MLP，得到未校准的标量支持分，**不是概率**。
目的：几何近邻只负责提供局部证据，文本决定哪些邻居对这句描述有用，不手工拆解描述。

#### 2.5 固定局部集合做反事实对照

事实分支用真实语义—几何对应。对照分支固定同一目标、同一文本、同一参考语义集合及其数量，
只在该候选合法的局部参考内部做两次确定性非原样循环置换，交换完整几何向量（当前3维，legacy为9维）：

$$S_i^+=F(q_i,\{(v_j,g_{ij})\},T),\qquad
S_{i,m}^-=F(q_i,\{(v_j,g_{i\pi_m(j)})\},T).$$

沿用 v3 的完整几何重绑定，**不是 v4 的中心交换/尺寸保持策略**。不移动图像像素、不修改检测框，
不重新搜索邻居，不让 null 参与置换，不引入 GT。每个分支共享评分器并重新计算文本注意力，
允许破坏对应后参考的相关性发生改变。最多8个关系 token 真正进入评分，而非对64个全部计算后才掩码。
目的：比较当前候选得到的支持是否来自语义与空间配置的正确结合，而不仅是附近物体的存在。

#### 2.6 无参考就不用关系残差

合法邻居不足两个时无法构造置换对照，令关系差为0。一个邻居时仍读取该邻居，事实/对照配置相同；
零邻居时只用固定占位，回退CRS。两个以上合法邻居时，新模式不再以“事实路径是否选null”关闭残差。
旧 `allow_null=True` 模式继续保留事实全选null时关闭残差的旧规则。

$$\Delta_i=\begin{cases}
S_i^+-\frac1M\sum_m S_{i,m}^-, &\text{至少两个合法邻居},\\
0,&\text{否则}.
\end{cases}$$

$$z_i^{\mathrm{final}}=z_i^{\mathrm{CRS}}+\beta\Delta_i,
\qquad\beta=2\operatorname{sigmoid}(a),\quad\beta_{\mathrm{init}}=0.1.$$

不使用熵门控、不添加新融合网络；仅在原连续 Top-N 内输出排序。新分支未进行任何优化步时，
测试仍回退原 CRS 分数。注意：回退分数不等于取消原有 Top-N 输出限制。

### 3. 整体数据流与维度

设 B 为 batch，P 通常256个原检测候选，N 为每图自适应竞争数，K 为本 batch 最大 N，
R=min(64,P) 为带掩码的全局参考池宽度，H=min(8,R) 为局部带掩码宽度，L 为文本长度。

```text
BEiT-3 + SimFPN + 原检测解码器
  ├─ 目标候选特征（可经原Grab/BCEM）[B,P,256] → 原CRS logits[B,P,1]
  │     └─ v3聚类/排序选择 → 目标[B,K,128]，目标框[B,K,4]
  └─ pre-BCEM原检测特征 + 检测前景得分
        └─ Top64再去重 → 参考池[B,R,128]，框[B,R,4]，有效mask[B,R]
               ↓ 每目标：排除自身/正面积重叠，按等比例中心距离取最近8个
        局部参考[B,K,H,128]、原query索引[B,K,H]、合法mask[B,K,H]
               ↓ 目标 + 局部参考 + 3维几何（legacy为9维）+ 逐元素交互
        关系token[B,K,H,128] ← 完整文本[B,L,128]
               ↓ 文本交叉注意力 + sparsemax(仅合法真实参考)
        事实support[B,K]、注意力[B,K,H+1]
               ↓ 固定局部集合、两次几何循环重绑定，共享评分器
        对照support[B,K,2]
               ↓ 有参考时计算差值，否则0
        Δ[B,K] → scatter至原候选[B,P] → 原CRS logit + βΔ
               ↓ 仅在Top-N内排序，返回目标框；检测框本身不变
```

单个目标的文本注意力实际 query 数最多8。为兼容已有分析接口，保存的 `selected_attention`
会将局部权重scatter回 `[B,K,R+1]`，未入近邻的全局参考权重为0。新模式最后一位仅作空池占位：
有合法参考时严格为0，零合法参考时为1；旧模式才将它作为可学习的null选项。

### 4. 损失、梯度和训练/测试一致性

$$\mathcal L=\mathcal L_{\mathrm{det}}+\mathcal L_{\mathrm{other}}
              +1.0\mathcal L_{\mathrm{CRS\ BCE}}+0.5\mathcal L_{\mathrm{final\ BCE}}.$$

两项BCE保持 v3 的原 Hungarian refer 标签、全有效候选监督、每图/全局有效样本归一化。
不只监督Top-N，未进入Top-N的候选也保留BCE。原 head 的 refer 权重仍乘两项BCE；其余检测、
Grab、BCEM 等损失不变。本版不加独立CF hinge，不采用v4的软参考路径。

`detach_inputs=False`默认联合优化：最终BCE可影响CRS、关系评分器、融合强度和候选/文本上游。
框坐标、前景排序、去重、近邻和几何置换均为离散/截断路径，不通过该模块新增框坐标梯度。
`detach_inputs=True`保留 v3 行为：新增分支截断输入，原CRS BCE仍训练原模型。
空GT/空参考/全padding时保持有限损失和连通零梯度，兼容DDP无效样本。

训练和测试使用同一前景池、近邻筛选、文本读取和确定性对照；只有loss读取GT，不因测试结果改变阈值。

### 5. 使用、旧版本兼容和验证接口

主配置 `configs/aerialvg/PropVG-aerialvg.py` 中：

```python
enable_birs = True
birs_version = "v5"  # 设置为v5启用；v3/v4保持各自原策略。
# v5配置分支中：
# neighbour_topk=8, reference_topk=64, duplicate_iou=0.8,
# allow_null=False, final_mix=0.5, detach_inputs=False, checkpoint_chunks=True
```

建议自行给v5设置独立 `work_dir`；原配置当前 BCEM 开关保持用户已有值，切版本不会自动开启BCEM。
若对照组合实验，须自行保持两组 `enable_bcem` 等其余配置一致。

新版v5 schema=7，近邻数/距离定义/零重叠规则/对照/禁止null策略进入独立策略签名。
旧可选null的v5保留schema=6与原策略签名。为了保持权重布局，父类 `null_logit` 参数保留，
但 `allow_null=False` 不调用该层、不使用其logit，只有通用DDP零梯度连接，不会参与参考竞争。
不能把schema=6旧模型直接用禁止null的新策略评估/断点恢复；会明确报策略不匹配。
复测 `20261120_161005` 等旧v5时，在原归档配置上覆盖 `model.head.birs.allow_null=True`。
新策略应作为新实验训练；当前加载器不提供跨策略BIRS权重无缝迁移，不能直接拿旧v5作新策略resume。
v3/v4权重不能当v5直接测试或断点恢复；要初始化新分支，使用原有 `--finetune-from` 工作流。
v3评估仍使用v3归档配置；`enable_birs=False` 仍不构建分支，旧baseline/Grab/BCEM模型加载规则不变。
本次没有更改 `binding_residual_v3.py`、`binding_residual_v4.py` 或通用checkpoint加载器。

通过 `with model.head.birs.diagnostics():` 和 `extra_dict['birs_samples']` 可检查：

- `target_indices[B,K]` / `target_valid`：目标假设的原候选索引和有效性。
- `local_reference_indices[B,K,H]`：原检测query索引；无效槽为−1，必须结合 `local_reference_valid`。
- `local_reference_slots[B,K,H]`：在共享Top-64池内的槽位，用于对齐权重。
- `local_reference_distances[B,K,H]`：短边归一化中心距离；无效槽存0，不可把它当真实最近距离。
- `reference_boxes` / `reference_confidence`：全局前景池的框与检测置信度。
- `selected_attention[B,K,R+1]` / `selected_control_attention[B,K,2,R+1]`：事实/对照文本权重。
- `selected_support[B,K]` / `selected_controls[B,K,2]` / `delta[B,P]` / `eligible[B,P]`：支持分、最终残差及适用mask。

`null`这个历史诊断字段依旧表示**对照support均值**，不是null注意力！最后一槽权重须读取
`selected_attention[..., -1]`；在新版中它只代表空邻居池占位，`birs_null_attention`因此不再表示主动null偏好。
`reference_count`仍统计共享池；局部数量读取
`local_reference_valid.sum(-1)`，文本后有效数量读取 `selected_sparse_reference_count`。

专项测试：`PYTHONPATH=.:tools python -W ignore -m unittest test_birs_v5`。
测试覆盖等比例近邻距离、严格零重叠、变长/空参考、固定对照池、真实参考强制归一化、空池回退、全候选BCE权重、
梯度边界、checkpoint重算、策略签名、head训练/测试和原模型初始化隔离；旧v3归档数值回归另外保留。
这些是CPU小型逻辑验证，不代表完整GPU训练或性能验证。

2026-11-20验证记录：196项CPU回归通过，包含v5专项13项，以及v1/v2/v3/v4、BCEM、Grab、
correctness、可选管线和原两阶段关系模块；其中保留直接加载指定v3实验归档源码的逐值数值对照。
未启动正式数据训练，也未运行CUDA或多进程DDP训练；不能用本记录声称性能改善。

2026-11-21禁止null修订验证：183项CPU回归通过，包含16项v5专项、v3/v4及其他保留模块。
验证了事实/对照有合法邻居时真实参考总权重为1、null严格为0、null评分器不被调用，
空邻居安全回退、全候选BCE/梯度/重算，以及显式 `allow_null=True` 与首版v5归档前向/损失逐值一致。
新旧v5策略交叉加载会被拒绝。未启动正式训练或CUDA性能评估。

### 6. 待验证的局限与建议实验

最近8个可能漏掉远处真正参考；严格零重叠会排除真实重叠物体；检测Top-64不保证参考都是前景。
局部邻居外观相近时，重绑定可能只是近似等价的排列；几何破坏也不保证违反这句文本。
旧v5曾发生null垄断，新版有邻居必须读取，但这不保证邻居与文本相关，也不保证几何破坏后支持差有区分度。
没有参考物的描述也会读取邻居，可能引入无关证据；模型仍可通过事实/对照支持差接近0或降低融合强度减少影响。
强制读取解决的是“完全绕开参考”的退化，不能据此保证Top1/Top5改善。
离散近邻选择无梯度，但关系特征仍参与联合训练，不能把“离散筛选截断”误解为整个模块冻结。

建议与相同训练设置的v3和旧v5比较：Top1/Top5/mIoU、每候选局部数量、文本筛选后数量、空参考比例、
关系残差、改对/改错数和近邻可视化。若退化，先区分“近邻漏参考”“无关参考”“反事实无区分度”，
不要直接叠加额外损失。近邻数4/8/12只能在val消融，不能用test选超参数。

---

## 公共可选开关：检测 Top-K 后再做 BCEM / CRS / BIRS

更新日期：2026-12-04。主配置只使用一个数值参数：

```python
detector_topk = 64  # 0：不筛选；64/128等正整数：检测后定位候选上限。
```

数值独立于 `enable_birs` 和 `birs_version`。`num_queries=256` 不变，不是把检测器改成64个query。
`detector_topk=0`或新配置缺省时不执行筛选；正整数K保留至多K个现有候选，数量不足不补齐。
新配置不再填写`enable_detector_topk`。历史配置的bool字段仅为兼容保留：显式False仍关闭，
显式True仍使用原K（历史缺省64），因此旧模型可继续使用原配置训练和测试。
开启时的数据流：

```text
检测解码器256个query → 检测头256个框/前景logit
  ├─ 全部256个 → 原多层检测损失 / Hungarian匹配（不变）
  └─ （若有Grab，先保留其原处理）
       → 按检测前景概率取至多64个，特征/框/类别/原query ID同步gather
       → BCEM（若开启）→ CRS → 所选版本BIRS（若开启）→ 最终目标框
```

前景置信度是检测二分类 `softmax(class_logits)[...,0]`，不是原始单通道logit，不是CRS分数。
排序稳定、无GT、无文本依赖；不做额外NMS，也不强行把refer GT补进集合。训练和测试均用同一筛选。
如果开启Grab，是在它保留的候选中按检测置信度取Top-K，不恢复已被Grab删掉的query；不开Grab时即原256个中的检测Top-K。

BIRS的参考仍从原pre-BCEM检测池取，保留原query ID；其前景参考池上限自动取
`min(birs.reference_topk, detector_topk)`，再执行原去重/v5近邻筛选。因此K=64时，
BCEM/CRS目标数最多64、BIRS目标来自这64个，BIRS参考也最多为原检测Top-64，不能理解为只保留CRS Top-64。
参考投影依旧能读取原解码器，但关系评分不会把第65名之后的框当参考。

训练标签先在256个检测query上完成原Hungarian匹配，然后按最终保留的原query ID同步gather，
不重新匹配或改变GT。BIRS v3/v4/v5沿用原有效样本规则：匹配refer正query不在保留集合时，
该图没有有效正候选，两项定位BCE不计入该图；256个query的检测损失继续训练。仅CRS/旧其他分支
保留各自原损失逻辑，可能会对该图保留的全负候选计算BCE。本开关没有额外修改各模块的监督定义或权重。
Grab的keep惩罚只判断Grab自身是否删除GT，不因之后的检测Top-K删除而错误惩罚Grab过滤器。

没有新增参数或buffer，默认关闭不消费随机数、不更改state_dict。旧模型仍使用原配置测试；
旧权重用新开启配置推理会改变CRS的候选自注意力上下文和候选覆盖，不能声称与原评估等价。
若BIRS参考上限因K改变，原有策略签名校验也可能拒绝直接加载不匹配的任务checkpoint。

分析接口：`extra_dict['grounding_source_indices'][B,Q_kept]` 保存当前位置对应的原解码器query ID。
开启本开关后，BIRS的 `target_indices` 是缩减后目标集合中的槽位；用
`grounding_source_indices.gather(1, target_indices)` 可恢复原解码器ID。
训练阶段另保存 `grounding_refer_exists` 和 `grounding_refer_retained` 供检查筛选召回。
只做分析，不作为筛选条件或额外输入，不增加默认日志输出。

建议先关注检测Top-64的refer召回：该步骤可能丢失真实目标，且早期检测分数未收敛时更明显。
减少后续BCEM/CRS的候选计算量不等于缩减检测器或BEiT-3计算量，整体加速幅度需实测。
专项CPU测试：`PYTHONPATH=.:tools python -W ignore -m unittest test_grounding_detector_topk`。
本次203项CPU回归全部通过（其中本开关专项7项），包含原各版本BIRS、BCEM、Grab、correctness、
可选管线和两阶段关系模块；验证了关闭开关的参数/RNG兼容、完整检测监督、标签索引对齐和Grab惩罚边界。
未启动正式训练或GPU性能评估。

---

## 历史方案：第四版 v4——竞争式反事实关系细化

更新日期：2026-11-18。代码：`propvg/models/heads/binding_residual_v4.py`。
主配置选择 `birs_version="v4"`，`enable_birs=False` 时完全不调用该模块。
v1/v2继续保留；`birs_version="v3"` 对齐用户指定的`PropVG-birs3+bcem8/20261118_084936`实验归档，而非更早Git提交。该实验已将CRS BCE改为1，融合BCE为0.5，无CF损失、无软注意力混合。
v3与v4的两项BCE均为1/0.5；v4另加0.1倍CF损失。公平消融仍需区分新增CF监督与结构改动的收益。

### 1. 动机：不只是让真实关系比打乱关系高

旧正候选hinge只能要求正确候选自己的真实支持分高于对照分。若错误候选也获得同样增量，两者排名仍然不变；该损失甚至可为零。另一个实际风险是null选项垄断注意力：事实和对照都只读零关系，绑定差失去作用。v4因此同时处理“相对竞争监督不足”“空关系塌缩”“目标自身信息泄漏”和“无效反事实对照”。这些是待验证的工程与学习目标改进，不等价于已证明的因果识别或性能提升。

### 2. 数据流与各操作目的

设B为batch，M通常256个目标候选，P为原检测候选数，C=256，L通常64，D=128，R=min(64,P)。

```text
原编码器/检测解码器 → 原CRS → 原logit z[B,M,1]
                    ↓ 原目标特征Q[B,M,C]（可经过BCEM/Grab）
Q聚类8类 + CRS前3名所处簇 → 连续Top-N竞争范围（最少5、最多32）
                    ↓ q[B,K,D]，K为本batch最大N
原检测器Top64置信度 → IoU去重 → 参考v[B,R,D]（BCEM之前）
                    ↓ 每目标独立排除自身/重叠泄漏参考
参考语义 + 9维几何 + 目标 → 关系token[B,K,R,D]
                    ↓ 读取完整文本[B,L,D]
事实评分/注意力 → 对关注的至多4个合法参考交换中心位置，保留各自尺寸
                    ↓ 用同一评分器重新评分，过滤无效对照
Δ = 事实support - 有效对照support均值[B,K]
                    ↓ β=2 sigmoid(a)，初值0.1
z_final = z_CRS + βΔ → 只在连续Top-N中输出排序
```

1. **竞争范围不变。** 沿用v3确定性聚类、自适应连续前缀；离散选择不反传，不引入GT候选，不重新跑编码器/解码器。未进入前缀的候选仍计算完整定位BCE，但不输出、不参与该次反事实排序。
2. **参考池不变，防泄漏更严。** 仍按检测置信度先Top64再IoU≥0.8去重，不补满；参考特征来自原pre-BCEM解码器，经原refer_adapter。除同query和原IoU排除外，计算交集分别除以目标面积、参考面积，两者最大值≥`reference_coverage=0.5`时排除。目的：排除大框包住目标或小框只截取目标一部分的伪参考；并非要求所有参考IoU严格为0。
3. **稳定稀疏选择。** 合法参考+null一起做masked sparsemax。非法槽位用−∞参与排序，累计和时用0跳过无效尾部，避免旧−1e4占位值超过合法极低logit。始终保留合法null，避免全掩码softmax。
4. **参考专用软路径。** `a=(1-ε)*sparsemax(refs+null)+ε*softmax(legal refs)`，默认ε=0.1。有合法参考时，真实参考总权重至少ε；无合法参考时软路径退回null。目的：即使稀疏路径只选null，关系value仍有读取/学习路径。它保证的是总权重，不保证参考正确，也不保证每个注意力logit永不饱和。训练和测试使用同一规则。
5. **聚焦少量文本相关参考。** 按事实路径文本条件注意力，从合法参考中取至多`control_reference_topk=4`个，只在这些参考内部做确定性非原样循环置换，其他参考不动。选择截断梯度、不读GT。目的：避免大量低相关参考的改变稀释干预。早期注意力可能不准，仍须消融验证。
6. **位置干预与尺寸解耦。** 置换参考中心位置，但保持各参考原宽高。重新一致计算offset、方向、距离和目标尺度归一化offset；原9维中的宽高比保持。若任何合法参考交换后超出图像边界，整次对照忽略。目的：减少“交换整套几何后外观—尺寸不一致”的简单检测捷径，不伪造图像像素。
7. **检查对照有效性。** 除几何实际变化外，至少有一个被移动合法参考与交换来源的投影特征余弦距离大于`semantic_difference=0.05`。近乎相同的参考互换可能只是集合重排列，不能强迫网络制造差异。无有效对照时该目标Δ=0，训练CF也忽略；不因CF损失开关改变推理有效性规则。保留的对照仍不保证违反文本含义。
8. **融合不换评分范式。** support是未校准标量而非概率；Δ为事实支持相对有效位置对照的差，β可学习，最终仍保留原CRS logit。没有熵门控，没有把错误候选的Δ全部压成0；错误候选也可能具有真实关系，监督的是与正确候选的相对竞争。

### 3. 损失、标签与梯度

全候选BCE仍用原Hungarian refer标签：匹配query为1，其余为0，不把所有IoU高的框改为正例。

$$L = L_{\mathrm{det}}+L_{\mathrm{other}}+
1\cdot L_{\mathrm{CRS\ BCE}}+0.5\cdot L_{\mathrm{final\ BCE}}+0.1\cdot L_{\mathrm{CF}}.$$

原head的`loss_weight['refer']`仍乘前两项；CF只乘自身`cf_loss_weight`。检测、Grab/filter、BCEM、mask、correctness等原有权重不变。BCE每图按全部有效候选平均，再按全局有效图像平均，**不是只监督前N个**。

CF正例p：原Hungarian正query、进入Top-N、有有效对照、预测框与refer GT的IoU严格>`cf_positive_iou=0.5`。
CF负例n：同一图Top-N内原负query、有有效对照、与refer GT的IoU**恰好为0**，按原CRS logit选最多`cf_negative_topk=8`个。0<IoU≤0.5不参与CF负监督；没有合格正负对则跳过该图CF，不跳过BCE。

$$L_{\mathrm{CF}}^{(b)}=\frac{1}{|\mathcal P_b|}
\sum_{(p,n)\in\mathcal P_b}
\max\left(0,m+\operatorname{sg}(z_n^{CRS}-z_p^{CRS})
-\beta(\Delta_p-\Delta_n)\right),\quad m=0.2.$$

目的：让新增反事实证据足以克服原错误排序的分差，而非仅提高正确候选的绝对支持差。若原排序已满足margin且反事实不破坏它，CF可为0；不强迫所有样本额外增大β。这里不再额外叠加旧正例hinge。

- `detach_inputs=False`默认联合训练：最终BCE影响原CRS、候选/文本上游、关系评分器和β；CF影响关系评分器、β及共享候选/文本上游。
- CF式中仅原logit差截断，不能通过改变该项的原CRS分差来投机降低CF。CF不直接优化CRS评分网络参数，但共享上游会间接影响CRS。
- 框、聚类、参考筛选、有效性、正负选择均不反传；没有新增框回归。
- `detach_inputs=True`时新增分支截断候选、参考、文本与其基准logit，但原CRS BCE继续训练原模型。
- 多卡按全局CF有效图像归一化，某rank无正负对时仍参与相同collective并返回连通零梯度。

### 4. 配置、兼容与验证接口

当前完整配置：`configs/aerialvg/PropVG-aerialvg.py`，选择`birs_version="v4"`。切回`"v3"`选择指定实验的算法（CF=0、soft mix=0，CRS BCE=1、final BCE=0.5）。旧模型优先用归档配置测试。更早Git版本的0.5/0.5不是本次指定的v3训练权重；该权重修正不改变旧模型推理结果。

v4有独立schema=5及推理策略签名；参考coverage、特征差阈值、干预参考数、注意力/干预算法都进入签名。v3 schema=4不变。不能拿v3权重用v4配置直接评估/恢复；也不能更改v4这些推理参数后静默声称测试同一个模型。训练用margin/正负选择阈值/CF权重只影响训练，不进入推理签名。

接口延续`with model.head.birs.diagnostics():`与`extra_dict['birs_samples']`，保留全query索引、选中索引、合法参考、事实/对照support及注意力。新增/沿用`cf_valid_controls[B,K,P_cf]`表示真正计入Δ的对照；不可把所有`selected_controls`直接均值当作v4有效对照均值。

CF指标在v4中的含义：`cf_samples`为全局有合格正负对的图像数；`cf_gap`为这些图像的平均β(Δp−Δn)；`cf_margin_met`为满足原logit差+margin要求的对比例；`cf_positive_count`为参与成对监督的正query数；`cf_control_count`为这些正query的有效对照总数。常规BIRS字段与`loss_birs_final`继续按此前要求隐藏终端/txt展示，但不删损失和完整追踪记录。

测试脚本：`tools/test_birs_v4.py`。回归包含极低logit掩码、null塌缩读取、包含框过滤、尺寸保持、相同语义跳过、CF梯度边界、空GT/空参考/全padding、checkpoint重算、head训练/测试接线，以及直接读取指定实验归档源码对照v3默认前向和损失。

本次验证：170项CPU回归通过（包含v4专项15项及原CRV/BIRS/Grab/BCEM/correctness/两阶段关系/可选管线测试）；实际双进程Gloo的3个小型优化步中，一侧无GT、一侧无有效CF、全局无GT的参数梯度均与单进程合并batch一致。主配置可正常解析、构造v4并格式化保存。未运行真实数据集完整训练、CUDA训练或性能评估，不能据此声称性能提升。

### 5. 尚未解决的限制与实验要求

语义特征相近阈值只是代理，不能判定真实关系是否被破坏；文本注意力不等于参考物真值。参考特征本身编码位置，保留尺寸与边界检查只能减少部分捷径，无法消除特征内隐位置。严格不重叠负例也可能符合多解描述；CF系数仍需小量消融，不能承诺监督无噪声。

coverage可能误删真实重叠参考；Top-N之外的正确框无法被救回；无有效对照时回退CRS，不是强行制造反事实。所有超参数是可验证的初始设置，不是理论最优。禁止用test选择阈值或报告仅有利子集。

建议消融：相同1+0.5 BCE的无反事实控制；v4关闭CF；v4关闭参考软路径；关闭coverage/语义过滤；全部参考干预对比聚焦干预；同一checkpoint前后Top1改对/改错、Top5覆盖、null权重、CF有效样本数与β。文本打乱只作为敏感性诊断，不直接给打乱描述伪造定位标签。

---

## 历史方案：v3 自适应竞争范围与稀疏反事实关系细化

配置选择 `birs_version="v3"`；v1/v2的结构、参数布局和checkpoint策略仍保留，历史说明位于后文。v3是新结构，不能用v1/v2完整权重冒充恢复训练。关闭`enable_birs`仍沿用原PropVG/Grab/BCEM等流程。

v3默认对齐指定实验20261118_084936（CF=0、soft mix=0、BCE为1/0.5）。以下可选正候选CF与含null软混合是2026-11-18中间方案说明，不是v4算法或当前主配置；为可选配置保留接口。当前v4详见本文首节。

### A. 动机与边界

CRS已能将许多正确目标排进前几名，但外观相似的航拍实例仍可能竞争第一名。本模块在CRS之后确定一个自适应竞争范围，显式读取“周围有什么、在当前目标的什么位置”，再比较真实语义—位置绑定与打乱绑定的支持差异。它不重新预测框、不重新运行图像编码器/检测解码器、不解析文本、不引入外部模型或参考物GT。

“先看外观、再看关系”只是直观解释，CRS/检测特征本来已有上下文，BCEM开启时还有显式环境。两阶段和关系注意力本身不是原创；重绑定也只是特征对应对照，并非真实物理场景编辑或已识别的因果效应。该版是待验证方案，不保证性能提升。

### B. 数据流与每一步的目的

设B为batch、M为目标池大小（常用256，Grab开启可能减少）、P为原检测候选数、L为文本长度（常用64）、C=256、D=128。R=min(64,P)为参考槽位数，去重后用mask标记有效槽位；N_b是每图实际选择数，K=max_b(N_b)，全空时张量保留一个无效占位。

```text
BEiT-3 → 512通道共享SimFPN（不改）→ 原检测解码器
                                      ↓
                    检测queries [B,P,256] / 框 / 前景logits
                         ├─ refer_adapter → 原检测参考池（BCEM前）
                         │         ↓ 检测Top64 FIRST → IoU≥0.8去重
                         │      参考特征[B,R,256] / 框[B,R,4]
                         ↓
                  可选Grab → refer_adapter → 可选BCEM
                         ↓
               目标特征Q[B,M,256] → 原CRS(Q,T)
                         ↓ 原logits/probability [B,M,1]
           Q聚类 → 多个高分种子簇 → 有限搜索 → 连续Top-N_b
                         ↓
             选中目标[B,K,256] / 框[B,K,4] / valid[B,K]
                         ↓
        目标投影 / 参考投影[B,R,128] / 9维相对几何[B,K,R,9]
                         ↓
          关系对编码[B,K,R,128] → 读取完整文本[B,L,128]
                         ↓
         sparsemax选择R条关系 + 1个零值空选项
             可选混合少量masked softmax权重
                         ↓
                真实支持r_f[B,K]
                         ↑ 同一评分器、重新计算注意力
         合法参考物内部置换几何对应 → 对照支持r_cf[B,K,P_cf]
                         ↓
              Δ=r_f-mean(r_cf) → βΔ（不做组内中心化）
                         ↓
       回填全M个logit（集合外δ=0，专供完整定位监督）
                         ↓
      仅选中Top-N_b按最终logit排序并输出；不附加集合外候选

训练额外：原Hungarian匹配的正query在Top-N内且有有效置换
          → 真实支持 - 有效对照平均支持
          → 正间隔hinge loss（不乘β，不增加GT候选）
```

1. **自适应竞争范围，目的：不预先假设每图只有固定数量竞争者。** 对有效Q做确定性球面K-means（默认8簇、6轮），聚类只产生离散标签，不计算共享原型。按原CRS概率降序，取前`seed_topk=3`涉及的簇；仅在前`max_targets=32`搜索这些簇的成员。最远排名确定N，至少保留`min_targets=5`，不足时保留所有有效候选。保留连续前缀，因此排名1/3/5/6/7同簇时第2/4名也保留。新增中间成员不递归扩展其簇。种子包含多个簇，避免Top1孤立误判排除另一竞争簇。选择不读GT、不反传梯度。BCEM开启时Q是增强后的候选表示，不能声称是纯外观聚类。
2. **独立参考池，目的：参考物不必像目标。** 原检测分类softmax的前景通道0取Top64，再贪心抑制IoU≥0.8，不从64名外补齐。v3无论Grab是否开启，都使用原解码器的refer_adapter特征，位于BCEM之前；目标侧保留原Grab/BCEM流程。同源query及目标IoU≥0.8参考物排除。框、置信度筛选及来源索引截断梯度。
3. **相对几何，目的：明确物体的空间归属。** 使用既有9维编码：短边归一化dx/dy、单位方向2维、log(1+距离)、log宽高比2维、目标尺寸归一化位移的tanh共2维。框是有效图像归一化cxcywh，转裁剪xyxy后使用`img_shape`，不是padding画布；这是二维图像几何，不是米制三维位置。
4. **候选自身条件，目的：每次明确正在评估谁。** 目标q_i、参考v_j分别线性投影为D维，几何经MLP投影为D维。拼接`[q_i,v_j,g_ij,q_i*v_j]`，经Linear/GELU/LayerNorm编码为关系token。不使用Top-N均值原型、簇均值或不同目标之间的自注意力。
5. **完整文本交互，目的：关系证据按描述读取。** 关系token为Query，投影文本为Key/Value，一层多头交叉注意力（4头，dropout=0）加残差LayerNorm；padding不参与。输出[B,K,R,D]。没有显式“黑车”类别标签或词—框监督，不能保证注意力就是正确参考物识别。
6. **稀疏汇总，目的：避免64个参考平均稀释一两个关键证据。** 每条交互后关系token预测选择logit，额外空选项logit由目标+有效文本平均表示预测。先对合法关系与空选项一起做masked sparsemax；空选项value固定为0。可选 `attention_soft_mix=ε` 将权重改为 `(1-ε)*sparsemax + ε*masked_softmax`，两者使用完全相同的合法掩码。v3当前配置和旧配置缺省ε=0，沿用原计算，不额外乘加；ε=0.1属于中间版可选实验，与v4参考专用soft不同。加权关系表示与目标、句子拼接，经MLP输出一个support标量。

   **软分量的目的：** 纯sparsemax若只选择空项，真实和打乱路径都读取零关系，可能形成精确零梯度死区；即使增加CF损失，也可能无法恢复。小比例softmax保留合法参考的可微读取路径，不删除空项、不把非法参考补回来，不强迫选固定数量。softmax仍可能数值饱和，因此这不是梯度永不消失的保证。该混合在训练和推理时相同，不能只在训练中加软分量而测试时偷偷换回纯稀疏。
7. **重绑定对照，目的：控制“有什么”和“有哪些位置”，只破坏对应。** 对每个目标独立在其合法参考集合内部循环置换几何；语义、目标、文本及几何集合不变，不把无效/自身槽位引入。相同评分器重新执行关系编码、文本交互、稀疏选择和support评分，不搬用真实注意力。默认2次对照，偏移由原目标query ID与对照编号确定，训练/测试一致、不使用GT/RNG，合法数≥2时非原样，少量参考时对照可能重复。它不是均匀随机置换的精确期望，也不保证是最强破坏，属于可消融的确定性采样策略。
8. **差值与融合，目的：提取真实绑定相对对照的额外支持，保留第一阶段匹配。**

$$\Delta_i=r_i^{f}-\frac{1}{P_{cf}}\sum_p r_i^{cf,p},\qquad
\ell_i^{final}=\ell_i^{CRS}+\beta\Delta_i,\qquad
\beta=\beta_{max}\sigma(a).$$

β初始0.1，上限2；不再做组内中心化，不增加门控。少于2个合法参考、全padding文本或无效目标时δ=0。刚启用尚无有效训练步的eval也令δ=0，但仍执行自适应前缀选择；因此v3未训练评估不是完整256框的原基线。推理不强制真实分高于置换分；可选CF损失仅训练时约束合格正候选的平均支持差。

### C. 损失与梯度：完整定位监督与可选CF间隔

#### C.1 原CRS与最终定位BCE

设v为全部M个有效候选掩码、y为原Hungarian refer标签。单个refer GT对应的匹配query标1，其余query标0，**不是所有IoU>0.5的框都标1**。两阶段都计算全部有效候选上的BCE，每图除以有效候选数，再按全局有效样本数平均。BCE有效样本只要求原refer GT存在且匹配正候选有效，不要求正候选进入Top-N或有参考物。

v3按指定实验保留：`loss_refer=BCE_CRS*w_refer`，`loss_birs_final=final_mix*BCE_final*w_refer`，默认1/0.5。原始refer BCE在REFHead中被这一项替换，不再额外重复加一次原始项。v4保持相同BCE系数，见首节。

集合外logit保持原CRS值，也继续接受完整定位BCE监督，不缩小为Top-N-only BCE。`loss_det`及原Grab/filter、mask、correctness权重不改。

#### C.2 只监督匹配正候选的反事实间隔

**目的：** 最终BCE允许CRS自己完成任务、关系残差保持零；新增损失直接要求正目标的真实关系比置换关系更有支持力，不依赖小β传回弱梯度。

对选中的正候选i，仅保留合法参考数≥2、图文有效，且确实改变几何数值的置换集合V_i。代码检查合法槽位上几何变化的最大绝对值是否大于1e-6，检查不求导。只有索引变化但几何不变的对照不参加CF平均。选中集合由原预测确定，**不向其中塞入GT框或强行补进正query**。

$$
g_i=r_i^f-\frac{1}{|V_i|}\sum_{p\in V_i}r_i^{cf,p},\qquad
L_{CF,b}=\frac{1}{|P_b|}\sum_{i\in P_b}\max(0,m-g_i),\quad m=0.2.
$$

P_b为Top-N内满足上述条件的原匹配正query，通常至多一个。这里使用**未乘β的原始支持差**。达到间隔后hinge为零，不继续把支持差推向无穷。正query不在Top-N、没有GT、参考不足、全padding、没有有效置换时，该图跳过CF项，但完整BCE仍按自己的有效性规则计算。不为负候选增加反向间隔，不把所有真实关系标1、所有打乱关系标0。

推理残差仍使用原来的全部配置置换均值；CF项仅对有效对照求均值。因此在部分置换无效的退化情况中，CF辅助差值与推理差值可能不同，最终BCE仍负责融合校准。

#### C.3 总损失、梯度与多卡归一化

$$
L=L_{det}+w_{refer}(L_{CRS}+0.5L_{final})+\lambda_{CF}L_{CF}+L_{其他原有},\qquad\lambda_{CF}=0.1.
$$

`loss_birs_cf`已乘 `cf_loss_weight`，不再乘β或refer权重；它与原 `loss_birs_binding` 不是同一个损失。`cf_loss_weight=0`完全关闭该项，缺省就是0，旧配置不会增加新训练目标。最终BCE还会继续优化β；CF本身没有通向β或原CRS logit的非零直接梯度，而是更新共享的关系评分器。`detach_inputs=False`时CF还可影响目标/参考候选、文本的上游，包括目标侧BCEM；它不直接经过CRS评分网络，但共享输入的变化仍会间接改变CRS。

选择/框/置换不求导。`detach_inputs=False`保持联合优化；True时CF及最终分支截断其输入，第一阶段BCE仍正常训练原模型。沿用现有梯度裁剪逻辑。

多卡按BCE、CF各自的**全局有效图像数**归一化，不让没有CF正候选的rank稀释损失。CF开启时计数及其gap/达标率统计合并为一次all_reduce；关闭时保留原标量collective。无监督rank保留参数连接零梯度。CF有效样本是BCE有效样本子集，原 `trained_steps` 更新规则不变。

**监督边界：** 几何发生变化不代表表达式一定变假。无关系描述、同义参考或多解场景下，正间隔仍可能引入噪声；本版未解析文本，也没有额外关系GT来证明置换是有效负例。低权重和hinge只限制推动幅度，不能消除这一假设，需要对照验证。

### D. 只输出Top-N，不处理集合外的排序

训练内部保留[B,M,1]以计算全候选BCE；前向返回`output_mask/candidate_output_mask`。`MIXRefUniModel_OMG.get_predictions_parts`在原退化框过滤后，用同一掩码过滤框、检测分、referring分和排序值，然后才执行可选NMS/rescale。输出是每图实际N个有效框，不把原后缀接回去，训练/验证/测试后处理一致。Top-5在N≥5时正常评估，不足5个有效框时按现有评估取可用候选。既有非v3不提供此掩码，沿用原后处理。

### E. 配置与兼容

```python
enable_birs = True
birs_version = "v3"
birs = dict(version="v3", num_groups=8, kmeans_iters=6,
            seed_topk=3, min_targets=5, max_targets=32,
            reference_topk=64, duplicate_iou=0.8,
            model_dim=128, num_heads=4, chunk_size=8,
            permutations=2, initial_strength=0.1, max_strength=2.0,
            final_mix=0.5, detach_inputs=False, checkpoint_chunks=True,
            cf_loss_weight=0.1, cf_margin=0.2, attention_soft_mix=0.1)
```

`final_mix`控制新增融合BCE权重；`cf_loss_weight`控制CF是否开启及其系数；`cf_margin`是正候选支持间隔；`attention_soft_mix`控制软注意力比例，不依赖CF损失开关。若要完全恢复修改前v3行为，两项均设0：`cf_loss_weight=0, attention_soft_mix=0`。`permutations`是置换次数；`checkpoint_chunks`只以重算换训练显存。分块只计算至本batch最大实际N，不固定计算至32；仍有batch padding开销。主配置没有改动用户的teacher、Grab、BCEM、工作目录及其他开关。建议新实验使用独立work_dir。v1/v2分支不接收v3参数，主配置已按版本构造不同字典，不能仅将旧归档字典的version改成v3。

v3参数名称、形状和schema=4保持不变，不增加可训练参数或持久化buffer。`attention_soft_mix`缺省/等于0时，原策略摘要逐字节不变；非零值会加入摘要，因为它改变推理。`cf_loss_weight/cf_margin`只影响训练损失，不加入推理策略摘要。旧模型按原归档配置或soft mix=0测试，仍可通过原校验；用soft mix=0.1的新配置测试纯稀疏旧模型会明确报错，而非静默改变预测。反过来，新混合注意力模型也必须保持训练时mix测试。

新实验可从相同BEiT-3初始化训练；完整baseline初始化用`--finetune-from`。旧BIRS模型若要改成非零soft mix继续训练，属于新注意力策略，当前加载器不会绕过摘要保护；需另行明确设计权重迁移，不是无缝resume。v1 schema=1、v2 schema=3及关闭BIRS的旧模型路径保持。v3目前接入当前AerialVG使用的MIXRefUniModel_OMG，不宣称其他未接入head具有同样输出行为。

使用当前代码测试旧v3时优先用它自己的归档配置，或在配置源码将`birs_version="v3"`后重新解析配置。当前主配置是v4，不能仅用`--cfg-options`把soft mix/CF改成0就当作v3，也不能只改`model.head.birs.version`而留下v4专用字段。完整结构参数、版本和推理策略均须与旧实验一致。

启动方式不变：`python tools/train.py configs/aerialvg/PropVG-aerialvg.py`，或现有多卡脚本。未自动启动完整训练。

### F. 可验证接口、日志与实验要求

使用原`with model.head.birs.diagnostics():`，在`extra_dict['birs_samples']`读取CPU诊断：全query索引下的groups、candidate_mask、delta、raw_binding（此处为support差值）、paired/null（真实/平均对照support）、原/最终logits、参考池及合法掩码；`target_indices/target_valid`映射变长目标；`selected_attention[B,K,R+1]`、`selected_control_attention[B,K,P_cf,R+1]`、`selected_support[B,K]`与`selected_controls[B,K,P_cf]`用于比较两条路径。支持分是未校准标量，不是概率。未开启diagnostics不保存所有对照注意力到CPU。

主要日志：`birs_target_count`平均N、`birs_target_cap_rate`达到配置/候选数上限比例、`birs_refer_in_topn`原匹配正候选覆盖、`birs_reachable`IoU≥0.5覆盖、`birs_reference_count`去重参考数量、`birs_null_attention`平均空选项权重、`birs_sparse_reference_count`非零参考数量、`birs_delta_abs`按选中目标平均绝对修正、`birs_strength`、`birs_eligible`选中目标可用绑定比例、`birs_corrected/harmed/rank_changed`训练batch的Top1变化、`birs_supervised_samples`全局有效样本数。日志不能代替完整val诊断。

2026-11-18按需精简展示：上述常规BIRS统计和 `loss_birs_final` 不再输出到终端/txt的逐batch训练日志，完整值仍保留在云端训练指标及模型诊断接口中。新增CF损失和CF相关字段仍显示。这里只过滤日志字符串，不删除损失计算、梯度、全局归一化或trained_steps更新。

开启软混合时，`birs_sparse_reference_count`仍统计原sparsemax分量选中的数量，避免所有softmax非零项把“稀疏选择数”虚增；另增 `birs_mixed_reference_count`统计混合后实际非零参考数。CF开启时新增：

| 日志 | 含义 |
|---|---|
| `loss_birs_cf` | 加权后的CF hinge，已经乘0.1 |
| `birs_cf_samples` | 当前全局batch中有合格正候选与有效置换的图像数 |
| `birs_cf_gap` | 这些图像正候选的平均真实减有效对照支持差，未乘β |
| `birs_cf_margin_met` | 支持差达到margin的正候选比例（先图内平均，再全局图像平均） |
| `birs_cf_positive_count` | 每个CF有效图像的合格正query数，通常1 |
| `birs_cf_control_count` | 每个CF有效图像的正query有效对照总数，通常2 |

gap、达标率与计数按全局有效样本归一化，无CF样本时显示0。CF有效数小于全局batch不一定报错，应先看正query是否进入Top-N、合法参考数及几何变化。

必须比较：固定N/自适应N；真实关系直接评分/真实减置换；普通注意力/稀疏选择；BCEM开关。比较最终分与同checkpoint原CRS时，应同时报告完整CRS与同一自适应前缀口径，不能将筛选召回损失误认为重排收益。跨独立模型仍需同训练配置、同损失总权重及多种子验证。重点统计CRS错但集合可达的样本中残差朝GT推动比例，而非仅观察总体loss。

潜在局限：种子覆盖多簇可能使N长期取满上限；聚类尾部成员可能是噪声；参考漏检/误检；稀疏选择早期全部偏向空项；网络忽略绑定或关注伪线索；确定性少量置换不充分；无关系/多解描述难以产生有用差值；联合梯度可能干扰原模型；β小导致差值网络学习慢。不能为保证下降而把所有置换强行标成负例。

中间版CF与软分量不保证能纠正错误参考、消除描述歧义或超过基线。指定v3默认BCE为1/0.5；跨版本消融应匹配损失总权重，避免将重加权收益混入机制结论。

### G. 实现验证记录

2026-11-18新增CF验证：

- 共154项CPU单元/回归测试通过：`PYTHONPATH=.:tools python -m unittest test_crv test_birs test_birs_v3 test_optional_pipeline test_grab_paper test_bcem_ray test_correctness test_two_stage_relation`；覆盖旧BIRS v1/v2、CRV、BCEM、Grab、correctness及原模型分支。
- 新CF的hinge方向、达标后停止梯度、只监督匹配正query、不乘β、无正候选/无GT/无参考/全padding/无变化对照跳过，以及联合/截断梯度均有单元覆盖；纯sparsemax全空项时梯度为零、加入软分量后几何评分路径获得非零梯度也已验证。
- 已实际加载11/16单独BIRS3实验的归档类，向当前默认设置严格加载其状态并校验摘要；在相同输入与权重下，8项推理张量（含分数、残差、排序、支持与注意力）与归档实现逐值完全一致。此处没有跑完整数据集测试。
- 新CF的两进程Gloo三步验证通过：一侧无GT、另一阶段一侧有GT但无CF参考、最后全局无监督；每步梯度均与单进程合并全局batch参考一致。
- CUDA B=2、256候选、64文本token、C=256/D=128，开启分块checkpoint与CF，前向和全部新增参数/输入反向梯度有限；有效CF图像数为2。只做模块验证，没有启动正式训练或改动旧模型权重。

以下为初版v3历史验证记录，当前损失系数及可选CF以C/E节为准：

- 119项CPU单元/回归测试通过：`PYTHONPATH=.:tools python -m unittest test_birs_v3 test_birs test_optional_pipeline test_grab_paper test_bcem_ray test_correctness test_two_stage_relation`。含多种子/连续前缀/禁止递归扩簇、变长batch、置换合法集合、稀疏空项、全候选BCE/集合外正例、联合与截断梯度、无GT/全padding/无参考/全退化框、checkpoint与分块、真实REFHead训练和推理、输出裁剪/NMS/rescale/correctness对齐及既有模块回归。
- CUDA小规模模块测试：B=2、256候选、64文本token、C=256/D=128，checkpoint开启，前向、两阶段BCE、反向梯度均为有限数；随机输入选中N=30/29。只证明实现可运行，不代表实际数据N分布或完整模型耗时。
- 两进程CPU Gloo DDP两步通过：一个rank没有GT，固定collective正常，全局监督样本数为1，所有新参数梯度存在且有限，优化后两rank权重逐值一致。
- 上述不是完整数据集训练或性能验证，没有自动启动正式训练，也没有给旧实验模型替换权重。

## 历史版本说明：v1 / v2

## 1. 当前方案与动机

当前通过 `birs_version` 区分 **v1：第一版外观聚类** 与 **v2：第二版Top-N关系细化 + 全候选融合BCE**。默认v2，保持修改前的流程与权重策略。BIRS 为 Binding Interaction Residual Scoring（关系绑定交互残差评分），放在 CRS 之后，不替换 CRS，不修改预测框，不重跑图像编码器或检测解码器。

### 两个版本的精确定义

| 项目 | v1：第一版 | v2：第二版（当前默认） |
|---|---|---|
| 绑定计算对象 | 全部有效候选，通常256个 | 原CRS Top-N，默认5个 |
| 分组 | 确定性球面K-means，默认8簇、6次更新 | Top-N为一个竞争集合，不执行聚类 |
| 原型 | 各簇有效候选特征均值 | Top-N特征均值 |
| 中心化 | 各簇内有效绑定候选分别中心化 | Top-N内有效绑定候选中心化 |
| 最终排序 | 全部有效候选按融合logit全局排序 | 仅重排Top-N内部，外部原顺序不变 |
| 融合BCE候选范围与分母 | 全部有效候选 | 全部有效候选，**不是Top-N-only BCE版** |
| 融合BCE样本条件 | 有有效匹配正候选，且至少一个候选可产生绑定 | 有有效匹配正候选，不要求存在绑定 |
| 绑定排序监督 | 原匹配正候选与同簇IoU=0的hard negatives | Top-N内原匹配正候选与IoU=0的hard negatives |
| 对同checkpoint的Top-5影响 | 允许改变Top-5成员 | N=5时成员不变 |

v1从 `20261112_235348` 归档实现恢复，包括原确定性聚类、全局排序及无绑定时跳过新增BCE的规则，不是把所有候选平均成一组，也不是只保留平均分最高的一簇。两版共享参数结构、参考物选择及绑定公式。BCEM、Grab、teacher等开关独立，切换BIRS版本不会改变它们；不开Grab时，两版参考特征均沿用当前接入方式（BCEM开启则参考特征也经过BCEM），本次没有额外改变参考支路。

下面第3–5节的数据流与Top-N细节主要描述v2；v1对应差异以上表为准。

航拍小目标的细粒度外观信息有限，密集场景中经常存在颜色、类别、尺度相似的实例。第一阶段匹配可以找到“像描述的一组目标”，但不一定确定具体实例。广域俯视/斜俯视图像又允许观察较多物体及其配置，因此参考物的语义与相对位置可能提供补充证据。

核心问题不是分别判断“有黑车”和“左侧有物体”，而是判断“黑车是否绑定在左侧”。实际绑定相对于重绑定对照的增益，用于补充原图文匹配。

**v2为何不用外观聚类？** 外观特征相似不等于竞争当前描述。上一轮 epoch34 诊断中，test 有832条“CRS错误但Top-5含正确候选”的样本，正确候选与错误Top-1同簇仅271条。v2直接用 CRS Top-N 定义文本条件下的竞争集合，避免聚类边界限制绑定排序监督；这不是已经证明v2优于v1的结论，两版保留供实验对照。

Top-N 筛选和中心化本身不是创新；关系绑定与条件竞争集合的组合需要消融和查新验证，不能保证原创或性能提升。这是针对航拍困难的设计，不是只适用于无人机的数学机制；重绑定只是统计关联对照，不是已识别的真实因果效应。

## 2. 与现有模块的关系

- 原 CRS 始终保留，原定位损失照常监督。
- 可选 Grab / BCEM 的原流程保持；BCEM 在 CRS 前增强表示，BIRS 不读取其空间路径或图像特征图。
- Grab 若筛掉部分目标候选，参考支路仍读原检测池的 refer_adapter 特征，不从 Grab 筛选结果裁剪参考。
- 不需要 teacher、关系标签、额外参考物 GT、文本人工拆解或外部模型。
- 旧 CRV / two-stage relation refinement 已移除，不再叠加这些重排器。
- 关闭 enable_birs 时不构建新模块，不增加损失、参数或collective。

## 3. v2完整数据流与维度

B为批大小，M为进入CRS的候选数，P为原检测候选数，L为文本长度；常用M=P=256、L=64、C=256。K=min(target_topn,M)，默认K=5；参考上限R=64，内部D=128。不足K个有效框时只使用实际有效候选，不复制或注入GT。

```text
BEiT-3 → SimFPN → Deformable DETR
                       ↓
              queries [B,P,256] + 框 + 检测分类
                       ↓
              可选Grab → refer_adapter → 可选BCEM
                       ↓
              原CRS(Q [B,M,256], T [B,L,256])
                       ↓
               原logits / 概率 [B,M,1]
                       ↓
             按原CRS概率取Top-N [B,K]
                       ↓
         目标特征 [B,K,256]、框 [B,K,4]
                       ↓
             平均原型 [B,1,256] → [B,1,128]

原检测池 → 检测置信度Top-64 → 去重 → R个槽位/有效掩码
                       ↓
        参考特征投影 → 读取完整文本 → [B,R,128]
                       ↓
       原型条件的参考语义 H [B,1,R,128]

Top-N目标框 × 参考框 → 相对几何 [B,K,R,9]
                → 文本/原型条件非线性编码 Ψ [B,K,R,128]
                       ↓
             实际绑定 − 重绑定期望 [B,K]
                       ↓
         有效集合内中心化 × 可学习β → 残差 [B,K]
                       ↓
            修正Top-N内部logit并排序
                       ↓
       重排后的Top-N + 原CRS其余候选的原顺序
```

实现只为K个目标计算绑定，不为全部M个目标计算；全部M个输出槽位仍保留用于旧后处理。raw_binding、delta等诊断量回填到原query索引，集合外为零，candidate_mask标明计算范围。参考池始终独立，不随K缩小。目标侧关系计算量约O(BKRD)，参考文本读取约O(BRLD)；没有R×R显式置换矩阵。分块只控制单次临时工作集，训练反向仍保留各块所需激活。

## 4. v2每一步的目的与精确规则

### 4.1 文本条件竞争集合与共享原型

按原评估的有效框过滤、CPU概率降序排序规则取Top-N。选择索引停止梯度；选中特征的梯度按detach_inputs开关决定。没有重新训练一个筛选器，不在训练时加入GT候选。

Top-N特征平均得到一个共享原型z，代替外观聚类原型。目的：让同一条描述的实际竞争者使用一致的参考语义条件。默认不再执行K-means，也不依赖num_groups或kmeans_iters。

### 4.2 独立参考池

检测前景置信度为softmax(class_logits)[...,0]。有效检测框先取Top-64，再按置信度贪心抑制IoU≥0.8的近重复框，不从Top-64外补齐。

对每个目标排除同源query及IoU≥0.8的自身近重复；真实部分重叠允许。框从相对有效图像的cxcywh转换为xyxy并裁剪，几何不用pad_shape。选择、框坐标和检测分数停止梯度。

目的：参考物自身不必像目标，不能也用CRS Top-N作为参考池。

### 4.3 完整文本与语义—几何编码

参考特征与完整文本投影到128维，参考token读取有效文本token，得到v_j。padding不参与；全padding样本不产生有效残差。

参考语义：
$$H_j=\tanh\{\operatorname{LN}[\operatorname{GELU}(W_h[v_j;z;v_j\odot z])]\}.$$

对目标i和参考j，构造9维几何：
$$r_{ij}=[\Delta_x,\Delta_y,\Delta_x/d,\Delta_y/d,\log(1+d),
\log(w_j/w_i),\log(h_j/h_i),\tanh((x_j-x_i)/w_i),\tanh((y_j-y_i)/h_i)].$$

前两维为像素中心差除以有效图像短边，d为该归一化距离；方向坐标向右、向下为正。宽高比对数截断[-8,8]，分母有数值下限。非线性MLP编码后，与“原型+有效文本投影平均值”交互，输出Ψ_ij。

目的：保留“什么物体在什么相对位置”的绑定。不能只线性编码dx、dy：在参考维度中心化时目标中心会被消掉，导致不同目标难以区分。

### 4.4 实际配对减重绑定期望

对目标i的同一个合法参考集合J_i，m_i=|J_i|：
$$p_i=\frac{1}{m_i\sqrt D}\sum_{j\in J_i}H_j^\top\Psi_{ij},\qquad
n_i=\frac{\bar H_i^\top\bar\Psi_i}{\sqrt D},\qquad d_i=p_i-n_i.$$

等价计算：
$$d_i=\frac{1}{m_i\sqrt D}\sum_{j\in J_i}(H_j-\bar H_i)^\top(\Psi_{ij}-\bar\Psi_i).$$

n_i是均匀随机重绑定的精确期望，无需抽样。两侧均值使用相同合法参考集合。若分数只有独立的语义项+位置项，则残差为零；参考语义完全相同时也应为零。少于两个合法参考时不产生绑定。没有把所有置换标成负样本，也没有删除真实物体。

### 4.5 残差与硬边界排序

至少两个目标候选能产生合法绑定时，在这些有效候选内中心化：
$$\delta_i=\beta(d_i-\bar d),\quad\beta=\beta_{max}\sigma(a),\quad
\ell_i^{final}=\ell_i^{CRS}+\delta_i.$$

β初始0.1，上界2，仍通过损失学习；没有新增门控。无有效绑定的候选δ=0。中心化减去共同常数时不改变这些候选内部的排序，主要限制平均logit漂移、影响BCE校准，不应把它当作额外消歧能力。

最终用：
**Top-N内按修正logit重排 + 集合外按原CRS顺序接在后面。**

通过现有ranking_priority接口编码完整顺序。不能简单对所有修正后的概率再次排序，否则集合外候选仍可能插进来。概率仍是sigmoid(logit)，ranking_priority是序数，不是置信度；评估/可视化必须优先使用ranking_logits/ranking_priority。

N=5保证同一checkpoint重排前后Top-5成员相同，因而其Top-5 Acc相同；N>5允许改变Top-5，但Top-N成员不变。联合训练仍可能改变CRS，不能保证相对于独立BASE的Top-5不变。

## 5. 损失、监督与梯度

原loss_det、loss_refer、可选Grab/filter/mask/correctness保持原算法与权重，原CRS损失仍对全部原候选计算。

| 新增损失 | 默认权重 | 范围与目的 |
|---|---:|---|
| loss_birs_final | 1.0 | 全部有效候选上的融合BCE，沿用原Hungarian refer标签，直接监督最终定位 |
| loss_birs_binding | 0.1 | Top-N内合法正负对，softplus(d_neg-d_pos)，独立训练绑定分支 |

日志值已乘权重。设全部候选有效掩码为v_i，原Hungarian refer标签为y_i，融合BCE为：

$$\mathcal L_{final}^{(b)}=\frac{\sum_{i=1}^{M}v_i\operatorname{BCEWithLogits}(\ell_i^{final},y_i)}{\max(1,\sum_{i=1}^{M}v_i)}.$$

再按全局有效样本数平均。**分母是全部有效候选数（通常256），不是Top-N数；有效样本也不要求正候选在Top-N。**只要求存在原refer GT且其原匹配正候选在全部有效框中。不因没有绑定参考而跳过融合BCE。

集合外候选的最终logit就是原CRS logit，因此GT匹配正候选在前五之外时仍得到直接定位梯度，前五中的错误候选也仍受负标签监督。此时绑定分支没有集合外正候选的残差计算，不能把“全候选BCE”解释为“全候选绑定正例监督”。无合法绑定正负对时仅跳过绑定排序损失，不跳过融合BCE。

绑定正候选仍须原Hungarian正标签、IoU≥0.5且可产生合法绑定；负候选须与原refer GT的IoU恰为0且有效，按原CRS得分最多取negative_topk个。其他候选不进入此排序项；没有合法对则跳过。共享集合替代同簇限制，其他正负规则不变。

仅loss()读取原refer GT；teacher或辅助GT不作为BIRS关系标签。DDP按全局有效样本数归一化，缺监督rank也保留新参数的连接零梯度图。

- detach_inputs=False：联合训练；新增损失可回传原CRS及候选/文本特征路径，框和离散选择无直接梯度。
- detach_inputs=True：候选、参考、文本及原CRS概率/logit截断，仅训练BIRS；梯度裁剪独立，原损失继续训练原模型。

本次修正撤销了此前“融合BCE只在Top-5内平均”的变化，恢复全候选监督范围、候选维度分母和全局有效样本覆盖，不额外调损失权重。残差很小时仍相当于额外增加一次定位监督；相对于不含BIRS的BASE，训练目标并不相同，收益不能直接归因为绑定机制。

## 6. 配置、训练与旧模型兼容

当前配置：

```python
enable_birs = True          # False完全沿用原模型
birs_version = "v2"        # "v1" 第一版聚类；"v2" 第二版Top-N
birs_target_topn = 5
birs_num_groups = 8
birs = dict(
    version=birs_version,
    target_topn=birs_target_topn,
    num_groups=birs_num_groups, kmeans_iters=6,
    reference_topk=64, duplicate_iou=0.8,
    model_dim=128, num_heads=4, chunk_size=32,
    initial_strength=0.1, max_strength=2.0,
    final_loss_weight=1.0, binding_loss_weight=0.1,
    negative_topk=8, detach_inputs=False,
)
```

`target_topn`只影响v2；`num_groups/kmeans_iters`只影响v1。要复跑第一版，设置`birs_version="v1"`，其余配置保持对照一致。默认版本为v2，旧的v2配置不写version也仍使用v2；第一版旧归档配置测试时必须显式补上`model.head.birs.version="v1"`。旧CRV和relation_refinement已移除。启动方式不变，建议设置独立work_dir：

```bash
conda activate propvg
CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/aerialvg/PropVG-aerialvg.py
```

兼容范围：

- enable_birs=False（旧配置没有此参数时也默认False）：仍沿用原PropVG/Grab/BCEM等已有路径，既有非BIRS模型可以继续训练/测试，不要求新增BIRS参数。correctness观察头现已移除。
- v1恢复第一版聚类计算，使用原schema=1及原策略摘要，可加载匹配的第一版权重；v2保留schema=3及其全候选损失/target_topn摘要，现有修复版v2权重可继续加载。两版显式校验策略，不能交叉加载或悄悄切换排序语义；中间的Top-N-only-BCE/schema=2仍不支持。
- 配置中的用户版本v1/v2与checkpoint内部schema=1/3不是同一套编号。不再提供candidate_mode别名。
- 归档实验源码、归档配置和权重没有删除；如需要复查旧实验，可在对应归档环境运行，而非要求当前代码复现旧BIRS。
- 从相同BEiT-3初始化重新训练本组对照。需要基线权重初始化时，可使用不含BIRS的baseline配合--finetune-from；完整新BIRS训练后仍保存原模型+BIRS的整体参数。
- 未完成有效监督优化的BIRS在eval时回退原CRS。这里trained_steps记录有新增监督的优化步，不保证每一步都有绑定正负对。

## 7. 诊断接口、日志与验证

核心文件：propvg/models/heads/binding_residual.py；接入点仍是REFHead._binding_residual()。保持原诊断接口：

```python
with model.head.birs.diagnostics():
    # 正常前向后查看extra_dict["birs_samples"]
    ...
```

新增candidate_mask、target_indices、target_valid，明确哪些原query参与Top-N。其他字段保留全候选原索引，包括原分数、最终logit、raw_binding、paired/null、delta、组标记（选中为0，未选中为-1）、参考池与合法参考掩码。

日志含义：birs_supervised_samples现在是全局每batch可计算全候选融合BCE的样本数，正常32条有refer GT且匹配正框有效时应接近32，不再等于32×refer_in_topn。birs_binding_samples仍统计有合法绑定对的样本数。birs_target_count与birs_refer_in_topn分别表示计算绑定的目标数、原匹配正候选进集合的比例（不是IoU Top-N召回率）。原birs_eligible与delta_abs仍按全部候选槽位平均，Top-N版数值自然更小，不应误判为分支关闭。

验证重点：

1. N=5时每图前后Top-5集合相同、集合外顺序不变，极端残差也不能让外部候选插入。
2. 只对Top-N执行几何/绑定，不运行聚类；参考物仍能来自Top-N以外。
3. 匹配正候选在Top-N之外时，全候选融合BCE仍非零且对集合外正logit有梯度，只有绑定排序损失跳过；分母仍为全部有效候选。
4. v1/v2各自的checkpoint策略校验；验证False路径的旧参数/RNG/前向/梯度不受影响，既有非BIRS权重可严格加载。
5. 统计与独立BASE的整体性能，以及同checkpoint前后改对/改错；联合训练时二者含义不同。
6. 记录全候选融合监督样本数、匹配正候选Top-N覆盖率、合法绑定对比例、β、残差和CRS分差，不能只看loss。\n7. 无可用参考物或全padding文本时残差为零，但只要存在有效refer正框，融合BCE仍计算；GT不存在或无有效匹配正框时跳过新增监督。
8. 保留paired与crs_control对照；crs_control残差/绑定loss为零，只保留新增全候选BCE，可控制额外定位监督的影响。BASE、本控制和完整模块需同配置独立训练，不能只靠测试时消融区分训练收益。

单元测试：PYTHONPATH=.:tools python -m unittest test_birs。

## 8. 局限与下一步实验

- Top-N里没有正确候选时，重排无法修复；Top-5 Acc≈90%仅表示约90%的样本前五至少有一个正确框。
- 原Hungarian正候选不在集合中时，融合BCE仍监督其CRS logit；绑定排序项缺少集合内正例，仍跳过，不偷偷改标签或向Top-N注入GT。
- 正候选和完全不重叠负候选共存的样本可能有限，要观察有效监督数量。
- 绑定得分方向未必正确，不能仅靠增大β解决；参考物可能是背景，正确配置也未必满足文本。
- 无关系描述、多解标注、参考物漏检、原CRS过度自信仍是限制。
- 硬边界排序与跨集合概率数值未必一致，所有下游排序必须遵循priority接口。
- v2只修正全候选融合BCE口径，没有增加门控、损失类型、外部监督或文本解析。v2推理仍有硬边界，BCE直接监督logit而非排序操作本身。v1/v2切换用于明确比较聚类与Top-N方案，不能保证任一版本性能更高。

## 9. 本次验证范围

106项测试通过，覆盖两个版本的分支选择、checkpoint隔离、v1聚类/空输入/梯度、v2全候选BCE及其梯度、正候选在Top-N外、没有绑定参考时的监督保留、Top-N硬边界、独立参考池及原PropVG/Grab/BCEM/correctness等回归路径。

另直接读取第一版实验归档源码，与恢复的v1比较：residual、paired、crs_control三种绑定模式，分别在联合/截断梯度两种设置下，初始化state_dict（含策略摘要）、前向张量、损失及原有日志指标均逐值一致。此处为小输入CPU验证，不是重新训练或完整数据集性能验证。

GPU两样本测试验证联合/截断梯度下全256候选BCE；集合外正logit的梯度与全候选平均公式一致。两进程CPU DDP连续两步通过：两个rank都参与融合BCE，只有一个rank存在绑定配对，参数梯度仍同步。加入BIRS前BASE归档配置及真实检测头权重严格加载，初始化RNG和检测头推理输出与归档实现逐位一致。

本次未启动完整训练，未停止用户运行中的实验，也未修改既有实验归档。
