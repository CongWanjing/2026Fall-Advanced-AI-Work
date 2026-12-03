# C-Eval 本地基线

在笔记本上用 PyTorch 和 Transformers 跑 Qwen2.5-Instruct。默认 **1.5B / CPU / FP32**，也预留 **0.5B** 作为试跑备选。

## 先跑 10 题，再跑完整基线

在本文件所在目录打开 PowerShell。使用 Python 3.11（推荐）或其他兼容版本，安装 PyTorch 的 CPU 版和此项目依赖。如已有可用 PyTorch ≥ 2.6 的环境，直接安装项目依赖即可。

~~~powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt

# 检查固定的 200 题题集是否存在。! 表示取反，只有缺少该文件时才执行 prepare 准备题集。
if (!(Test-Path .\data\subset.json)) { python baseline.py prepare }

# --smoke 10 表示只试跑 10 道题，--out 指定结果目录，--operator 记录操作者姓名。
# 压缩包已附上一次试跑的结果，这里用新的目录保存本次结果。请把“组员姓名”换成自己的名字。
python baseline.py run --smoke 10 --out runs/smoke-1.5b-repeat --operator "组员姓名"
~~~

### 在已配置好的这台笔记本上复现

在 `ceval-baseline` 目录打开 PowerShell，直接运行下面这一行。它使用已验证的 Python 环境，
通过 `--model-dir` 指向已下载的模型，通过 `--offline` 离线运行。每次复现请选一个新结果目录。

~~~powershell
..\work\ceval-py310\Scripts\python.exe baseline.py run --smoke 10 --model-dir ..\work\ceval-qwen-1.5b --offline --out runs/smoke-local-01 --operator "组员姓名"
~~~

第一次需要获得依赖、C-Eval 数据和模型权重。脚本固定官方 Hub 版本，数据、权重进入缓存后可加 `--offline`。如果使用本地文件，`prepare --csv-zip <官方CSV压缩包>` 或 `prepare --parquet-dir <官方数据快照目录>`，以及 `run --model-dir <相应模型目录>` 均可。

试跑通过后，依据所测耗时决定正式模型，建议先安排同一台机器上的实验时间。正式实验不带 `--smoke`：

~~~powershell
python baseline.py run --out runs/baseline-1.5b --operator 组员姓名
~~~

如果 1.5B 的试跑明显超出预算，在跑正式基线前决定是否换成 0.5B，运行时添加 `--model 0.5b`。已冻结题集直接复用。首次正式运行前，用组内 Git 仓库提交本目录的源码和相应题集清单，便于记录实际 commit。

## 评测约定

- 固定种子选 10 科，从 C-Eval 官方 `val` 各选 20 道带答案的题，保存到 `data/subset.json`。项目附带的题集来自 C-Eval 提交 `617524a00b307ff6f9933702f724131fe12ca7ce`，逐文件校验值已记录。所有后续对照使用同一份冻结题集和评分规则。
- 模型逐题读取题干和 A–D 选项，使用固定模板、贪心解码和最多 32 个新 token。标答仅参与评分。
- 解析器接受整段独立选项，或与其余标记行一致的完整末行「答案：X」。无法解析、格式矛盾均计入总题数并判错。
- 计时纳入每道题的构造输入、分词、推理和解码，从模型加载与一次热身结束后开始。逐题记录截断和解析失败，运行出错时保留已生成的记录。
- `predictions.jsonl` 保存每题的学科、编号、完整提示、原始回答、提取结果、参考选项、得分和耗时。`summary.json` 保存总体、各科指标，以及题集、模型、依赖版本、设备和生成参数。
- 试跑结果在汇总中标为 `smoke`。正式基线与后续改进的结果均应覆盖 200 题。

来源：[C-Eval 官方项目](https://github.com/hkust-nlp/ceval) · [C-Eval 数据（CC BY-NC-SA 4.0）](https://huggingface.co/datasets/ceval/ceval-exam) · [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) · [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)

## 正式基线结果

200 题答对 139 题（69.5%）。[中文实验报告](runs/baseline-1.5b/report.md) · [汇总指标](runs/baseline-1.5b/summary.json) · [逐题记录](runs/baseline-1.5b/predictions.jsonl)

## E1：格式契约提示词实验

在同一份 200 题上比较原指令与编号格式要求。准确率由 69.5% 变为 71.5%，McNemar 精确检验 p=0.2891，差异不显著。

[实验说明与运行方法](E1/README.md) · [实验报告](E1/report/REPORT.md) · [结果对比表](E1/report/tables.md) · [案例表](E1/report/error_cases.md)
