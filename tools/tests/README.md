# 模块单元测试与回归检查

本目录集中存放原来散落在`tools/`根目录的34个`test_*.py`验证脚本，
包括BIRS、BCEM、Grab、几何、可选模块、数据处理、日志及checkpoint等检查。
这些脚本用于验证实现，不是实际数据集的训练/测试入口。

以下文件和目录保持原处，代码未因本次整理改变：

- `tools/train.py`、`tools/test.py`：训练、模型测试入口。
- `tools/eval_aerialvg.py`、推理和可视化入口。
- `tools/dist_train.sh`、`tools/dist_test.sh`。
- `tools/test_script/`：现有实验分析、可视化脚本，不与本目录混合。
- `propvg/`与配置文件：网络、损失和训练/评估逻辑不变。

## 运行方式

先激活`propvg`环境，以下命令均从项目根目录执行。

运行整个目录：

```bash
PYTHONPATH=.:tools python -m unittest discover -s tools/tests -p 'test_*.py' -q
```

只运行BIRS v7：

```bash
PYTHONPATH=.:tools:tools/tests python -m unittest test_birs_v7 -v
```

也可直接运行某个脚本：

```bash
PYTHONPATH=.:tools python tools/tests/test_birs.py
```

`unittest discover`会把本目录加入导入路径；单独按模块名运行时则显式加入`tools/tests`。
保留`tools`路径是为了验证脚本仍能导入原位置的数据处理/分析工具。
部分第三方依赖也有同名`tools`包，因此不推荐使用`python -m unittest tools.tests...`。

## BIRS v9验证

```bash
PYTHONPATH=.:tools:tools/tests python -m unittest test_birs_v9 -v

# 可选：本机两个CPU进程，无GPU；验证不均衡监督、checkpoint和DDP连续三步。
GLOO_SOCKET_IFNAME=lo PYTHONPATH=.:tools:tools/tests python tools/tests/test_birs_v9.py --ddp-smoke
```

v9检查包含直接执行加入v9之前Git源码的BASE/v1–v8对照，逐值比较初始化、损失、梯度及推理。
如果当前HEAD已包含v9，该历史源码检查会明确跳过；应切换比较来源到加入v9之前的commit后复验，
不能将跳过解读为历史版本对照通过。其他v9数学、组合路径和训练/测试检查仍照常执行。

## BIRS v10验证

```bash
PYTHONPATH=.:tools:tools/tests python -m unittest test_birs_v10 -v
GLOO_SOCKET_IFNAME=lo PYTHONPATH=.:tools:tools/tests python tools/tests/test_birs_v10.py --ddp-smoke
```

验证关系内容残差、非负门控、零初始化与BCE独立启动、参考/几何对照退化、梯度、损失权重和组合路径。
另直接执行加入v10之前的Git源码，对BASE及v1–v9比较初始化、损失、梯度及推理；
如果HEAD已经包含v10，该历史对照会明确跳过，需要用加入v10之前的commit另行比较。

## 迁移前的已知检查结果

2026-11-30，迁移前全量运行351项测试，原有`test_crs_text_pooler.py`报告7处失败
（包括参数化子测试），其他检查通过。此次只整理位置和修正测试自身的资源路径，
不为使测试通过而修改CRS或其他训练/测试代码，也不删除或跳过这些失败检查。

迁移后重新执行同样351项测试，仍仅有上述相同7处失败，没有新增导入、资源路径或测试失败；
单独运行迁移后的`test_birs_v7.py`，15项检查通过。
