# C-Eval 格式契约提示实验（Qwen2.5-1.5B）

本工程位于课程仓库的 `E1/` 子目录。以下运行命令均在本文件所在目录执行。

在参考基线 `C-Eval-Baseline` 的同一份冻结题集（10 学科 × 20 题）上，验证**一项提示词改动**：
把「请选择正确答案」换成一条带编号的**格式契约**指令。

- 模型：**Qwen2.5-1.5B-Instruct**，CPU / FP32
- 题集：直接复用参考项目冻结的 `data/subset.json`，未重新抽样
- 代码：`eval.py` = 参考项目 `baseline.py` + 改动 1（**+14 / −2 行**）

来源、完整改动、校验值、提示模板与 commit 见 **[`RUNNING.md`](RUNNING.md)**。

---

## 1. 模型获取

`Qwen/Qwen2.5-1.5B-Instruct`（Apache-2.0）。所需文件：

```
Qwen2.5-1.5B-Instruct/
├─ model.safetensors        2.9 GB
├─ config.json
├─ generation_config.json
├─ tokenizer.json
├─ tokenizer_config.json
├─ vocab.json
└─ merges.txt
```

```powershell
# ModelScope（国内推荐，实测约 6.8 MB/s）
curl.exe -L --ssl-no-revoke -o model.safetensors ^
  "https://modelscope.cn/models/Qwen/Qwen2.5-1.5B-Instruct/resolve/master/model.safetensors"

# 或 HuggingFace（一次性下全部文件）
hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir models/Qwen2.5-1.5B-Instruct
```

下载后请核对 `model.safetensors` 的 SHA-256 是否为
`DD924A11B4C220F385B51FFA522DAEA7C9F3D850E31B162BB5661DF483C6D3EE`。
其余文件的校验值见 `RUNNING.md` 第 5 节。

---

## 2. 数据准备

题集**直接复用参考项目**的 `data/subset.json`，本仓库已附带，**不要修改**。

```powershell
if (!(Test-Path .\data\subset.json)) { throw "缺少 data/subset.json" }
```

- SHA-256：`de1564c88ee25d7411d21b71ea7f868157f87ffcce3604c63415cc452bec2439`
- 10 学科 × 20 题 = 200 题，全部来自 C-Eval `val`（带标答）
- 抽样种子 `20261202`，由参考项目 `baseline.py prepare` 生成

学科清单：`accountant`、`civil_servant`、`college_economics`、`computer_architecture`、
`education_science`、`legal_professional`、`logic`、`metrology_engineer`、
`middle_school_politics`、`modern_chinese_history`。

原始数据：C-Eval `ceval/ceval-exam`（CC BY-NC-SA 4.0），
revision `617524a00b307ff6f9933702f724131fe12ca7ce`。

---

## 3. 运行命令

在本目录执行。先把两个变量设好（只需改这两处）：

```powershell
# 本机路径；换机器时改成自己的模型目录与解释器
$MODEL  = "D:\ceval\models\Qwen2.5-1.5B-Instruct"
$PY     = "D:\ceval\venv\Scripts\python.exe"
```

### 3.1 基线（E0）

```powershell
& $PY eval.py run --out runs/E0 --model 1.5b --model-dir $MODEL --offline --template baseline
```

**这一步复现参考基线，准确率应为 69.50%（139/200）。**

### 3.2 改动 1：格式契约（E1）

```powershell
& $PY eval.py run --out runs/E1 --model 1.5b --model-dir $MODEL --offline --template contract
```

与 E0 的**唯一差别**是 `--template` 从 `baseline` 换成 `contract`。

> `--out` 必须是**新目录**，脚本会拒绝覆盖已有结果。
> 去掉 `--offline` 则会尝试从 HuggingFace Hub 下载模型。

---

## 4. 评分命令

```powershell
python analyze.py
```

生成两张表：

| 文件 | 内容 |
|---|---|
| `report/tables.md` | 核心结果、各学科准确率、配对转移表与 McNemar 检验 |
| `report/error_cases.md` | 错误案例 |

原始结果在 `runs/E0/`、`runs/E1/` 下的 `predictions.jsonl`（逐题）与 `summary.json`（汇总）。

---

## 5. 结果

| 编号 | 配置 | 准确率 | 格式有效率 | 200 题总耗时 | 平均输出 token |
|---|---|---|---|---|---|
| E0 | 基线（原指令） | 69.50% | 100.00% | 629.0 s | 4.00 |
| E1 | 改动1 格式契约 | **71.50%** | 100.00% | 668.8 s | **3.36** |

- 准确率 **+2.00pp**（改对 6 / 改错 2），McNemar **p=0.2891，不显著**
- 平均输出 token **4.00 → 3.36（−16%）**：指令被听懂，但没有转化为准确率

详见 [`report/REPORT.md`](report/REPORT.md)、[`report/tables.md`](report/tables.md)、
[`report/error_cases.md`](report/error_cases.md)。

---

## 6. 代码结构

```
ceval-work/
├─ eval.py          评测主程序 = 参考项目 baseline.py + 改动1（+14/−2 行）
├─ analyze.py       读 runs/E* 生成表格与配对检验
├─ data/subset.json 冻结题集（复制自参考项目，未改动）
├─ runs/E0, E1/     predictions.jsonl + summary.json
├─ report/          REPORT.md / tables.md / error_cases.md
├─ README.md        本文件
├─ RUNNING.md       运行说明（来源、完整改动、校验值、模板、commit）
├─ requirements.txt
```

`eval.py` 相对原 `baseline.py` 的改动集中在三处：新增 `INSTRUCTION_CONTRACT` 常量、
`generate()` 里的指令改为 `args.instruction`、`main()` 新增 `--template` 参数。
`parse_answer()`、`evaluate()`、`summarize()`、`prepare()` 主体一行未动。
逐行 diff 见 `RUNNING.md` 第 2 节。

---

## 7. 来源与许可

- 模型：[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)（Apache-2.0）
- 数据：[C-Eval](https://huggingface.co/datasets/ceval/ceval-exam)（CC BY-NC-SA 4.0）·
  [官方项目](https://github.com/hkust-nlp/ceval)
- 评测代码：参考项目 `C-Eval-Baseline`（本组同学提供），本项目复制其 `baseline.py` 后最小修改
- 框架：PyTorch / HuggingFace Transformers
