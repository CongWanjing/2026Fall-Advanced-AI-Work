# 运行说明（RUNNING）

记录**来源、E1 的改动、数据清单、校验值、提示模板、生成配置与 commit**，供他人核对与复现。
运行命令见 `README.md`。

---

## 1. 来源标注

### 1.1 模型

| 项 | 内容 |
|---|---|
| 名称 | Qwen2.5-1.5B-Instruct |
| 仓库 | https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct |
| 作者 | Alibaba Cloud / Qwen Team |
| 许可 | Apache-2.0 |
| 参数量 | 1.5437 B（28 层，词表 151936） |
| 获取方式 | ModelScope 镜像 |
| 本组修改 | **无**（未微调、未量化、未改权重） |

### 1.2 数据

| 项 | 内容 |
|---|---|
| 名称 | C-Eval |
| 官方项目 | https://github.com/hkust-nlp/ceval |
| 数据集 | https://huggingface.co/datasets/ceval/ceval-exam |
| 许可 | CC BY-NC-SA 4.0 |
| 引用 | Huang et al., *C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models*, NeurIPS 2023 |
| 固定 revision | `617524a00b307ff6f9933702f724131fe12ca7ce` |
| 使用的划分 | **仅 `val`**（带标答） |
| 本组修改 | **无**（未改题目与标答） |

### 1.3 评测代码

| 项 | 内容 |
|---|---|
| 来源 | 参考项目 `C-Eval-Baseline`（本组同学提供），文件 `baseline.py`（366 行） |
| 本组做法 | **复制 `baseline.py` 改名为 `eval.py`，在其上只做改动 1** |
| 是否修改原文件 | **否**。原目录只读取，未写入 |
| 辅助脚本 | `analyze.py`（本组新写，只做结果汇总与配对检验，不参与评测） |

### 1.4 框架

| 项 | 版本 |
|---|---|
| PyTorch | 2.15.0+cpu |
| Transformers | 5.25.0 |
| tokenizers | 0.23.3 |
| Python | 3.14.7 |
| 平台 | Windows 11 家庭中文版 |

---

## 2. E1 相对基线的改动

E1 与基线（E0）**只差一处：`user` 消息末尾的指令文本**。
模型、题集、解析器、生成参数、计时口径全部相同。

### 2.1 改动内容

```text
基线指令（E0）48 字符：
  请从 A、B、C、D 中选择唯一正确的答案。最后一行只写“答案：X”，其中 X 替换为所选字母。

格式契约指令（E1）95 字符（+47）：
  答题要求（必须遵守）：
  1. 只能从中选择一个选项字母：A、B、C 或 D。
  2. 不要输出解题过程、不要复述题目、不要解释理由。
  3. 最后一行只写“答案：X”，其中 X 替换为所选字母。
```

三点设计考虑：

1. **结尾仍是「答案：X」**——解析器 `parse_answer()` 无需任何改动，保证是纯单因素。
2. **规则编号化**——比一句话要求更明确，用来测试模型是否更服从。
3. **显式禁止解释**——基线已是 100% 格式有效率，能改进的空间只可能在「多余输出」上。

### 2.2 代码层面（`eval.py` 中的三处）

```diff
 INSTRUCTION = "请从 A、B、C、D 中选择唯一正确的答案。最后一行只写“答案：X”，其中 X 替换为所选字母。"
+# 改动1：新增一条格式契约指令；末尾仍是「答案：X」，因此解析器无需改动。
+INSTRUCTION_CONTRACT = (
+    "答题要求（必须遵守）：\n"
+    "1. 只能从中选择一个选项字母：A、B、C 或 D。\n"
+    "2. 不要输出解题过程、不要复述题目、不要解释理由。\n"
+    "3. 最后一行只写“答案：X”，其中 X 替换为所选字母。"
+)
```

```diff
-                {"role": "user", "content": f"{question}\n\n{INSTRUCTION}"},
+                {"role": "user", "content": f"{question}\n\n{args.instruction}"},
```

```diff
+    inference.add_argument("--template", choices=("baseline", "contract"), default="baseline",
+                           help="baseline=原基线指令；contract=格式契约指令")
     args = parser.parse_args()
+    if args.command == "run":
+        args.instruction = INSTRUCTION_CONTRACT if args.template == "contract" else INSTRUCTION
```

即：加一个常量、把 `generate()` 里写死的 `INSTRUCTION` 换成 `args.instruction`、
加一个 `--template` 开关。`--template baseline` 时行为与原 `baseline.py` 完全一致。

> 代码里另删了一条未使用的 `0.5b` 模型条目（`MODELS` 字典），不影响任何评测逻辑。

### 2.3 明确未改动的部分（结论可比的前提）

1. `SYSTEM` 常量（`你正在回答中文单项选择题。`）
2. 基线 `INSTRUCTION` 原文（一字未改）
3. `parse_answer()` 解析逻辑
4. `evaluate()` / `summarize()` / `group_metrics()` 的指标定义
5. `prepare()` 与题集校验逻辑
6. `GenerationConfig`：`do_sample=False`、`max_new_tokens=32`、`use_cache=True`
7. 计时口径（`generate()` 墙钟，热身一次后开始）
8. chat template 拼法（system + user + `add_generation_prompt=True`）
9. 生成流程（每条一次 `model.generate`，无批量）

### 2.4 改动验证

**基线一致**：`E0`（`--template baseline`）与参考项目 `runs/baseline-1.5b/predictions.jsonl` 对比，
`prediction` **200/200 相同**、`raw_output` **200/200 相同**，准确率均为 69.50%。

**prompt 差异范围**：实测 200 条 prompt，E1 相对 E0 **每条都恰好 +47 字符**，
且前 240 字符完全一致（system、题面、四个选项、chat template 标记均相同），
差异只出现在 `user` 消息末尾。

---

## 3. 数据子集清单

### 3.1 总览

| 项 | 值 |
|---|---|
| 文件 | `data/subset.json`（**复制自参考项目，未改动**） |
| SHA-256 | `de1564c88ee25d7411d21b71ea7f868157f87ffcce3604c63415cc452bec2439` |
| 题数 / 学科 / 每科 | 200 / 10 / 20 |
| 划分 | val |
| 抽样种子 | **20261202** |
| 生成方式 | 参考项目的 `baseline.py prepare` |

> **本组没有重新抽样。** 题集由参考项目生成并冻结，本项目直接复用，
> 因此两份实验的题目可逐题对应。

### 3.2 每学科题目编号（id）

| 学科 | 题数 | item id |
|---|---|---|
| accountant | 20 | 37, 41, 0, 8, 32, 3, 12, 39, 44, 26, 10, 40, 28, 48, 17, 21, 6, 47, 36, 46 |
| civil_servant | 20 | 37, 41, 15, 5, 33, 18, 9, 24, 2, 4, 25, 42, 14, 20, 19, 38, 29, 16, 30, 36 |
| college_economics | 20 | 21, 2, 30, 35, 24, 13, 48, 5, 53, 31, 45, 23, 29, 17, 52, 0, 47, 33, 14, 43 |
| computer_architecture | 20 | 4, 19, 15, 14, 17, 12, 20, 11, 0, 5, 8, 6, 2, 1, 3, 10, 7, 9, 16, 13 |
| education_science | 20 | 14, 16, 27, 5, 13, 12, 24, 26, 23, 22, 9, 21, 10, 6, 18, 8, 2, 25, 20, 17 |
| legal_professional | 20 | 11, 0, 12, 14, 16, 17, 8, 2, 9, 7, 21, 1, 19, 22, 3, 10, 5, 15, 18, 20 |
| logic | 20 | 6, 19, 4, 14, 7, 21, 15, 11, 18, 0, 9, 10, 16, 13, 12, 17, 8, 3, 2, 20 |
| metrology_engineer | 20 | 12, 4, 15, 23, 13, 11, 7, 1, 20, 3, 18, 2, 9, 22, 0, 19, 10, 6, 8, 16 |
| middle_school_politics | 20 | 8, 9, 3, 7, 2, 14, 13, 20, 18, 6, 17, 5, 12, 4, 15, 0, 16, 10, 11, 1 |
| modern_chinese_history | 20 | 9, 21, 11, 4, 0, 5, 18, 19, 6, 3, 17, 16, 14, 10, 2, 12, 20, 15, 22, 8 |

### 3.3 抽样脚本

抽样**不在本项目内**，由参考项目的 `baseline.py prepare` 完成。关键逻辑：

```python
DEFAULT_SEED = 20261202
SUBJECT_COUNT = 10
PER_SUBJECT = 20

# 1) 读取 C-Eval 全部 val 划分
# 2) 清洗：答案须为 A/B/C/D，题干与四选项非空，按 id 与规范化文本去重
# 3) 只保留「有效题数 >= 20」的学科
eligible = sorted(s for s, g in records.items() if len(g) >= PER_SUBJECT)
# 4) 固定种子抽 10 科，每科 20 题
rng = random.Random(DEFAULT_SEED)
subjects = sorted(rng.sample(eligible, SUBJECT_COUNT))
questions = [q for s in subjects for q in rng.sample(records[s], PER_SUBJECT)]
rng.shuffle(questions)
```

---

## 4. 提示模板

### 4.1 两条模板原文

**基线（`--template baseline`，E0）：**

```text
请从 A、B、C、D 中选择唯一正确的答案。最后一行只写“答案：X”，其中 X 替换为所选字母。
```

**格式契约（`--template contract`，E1）：**

```text
答题要求（必须遵守）：
1. 只能从中选择一个选项字母：A、B、C 或 D。
2. 不要输出解题过程、不要复述题目、不要解释理由。
3. 最后一行只写“答案：X”，其中 X 替换为所选字母。
```

### 4.2 渲染后的完整 prompt（以 `civil_servant#37` 为例）

**E0：**

```text
<|im_start|>system
你正在回答中文单项选择题。<|im_end|>
<|im_start|>user
改革开放以来，中国农学会____“献身、创新、求实、协作”的宗旨，始终不渝地坚持以推动农业科技进步、促进农村发展为己任，大力开展学术交流和科技普及，积极____和举荐人才，为提高广大农民科技素质、加快农业科技进步作出了重要贡献。 填入画横线部分最恰当的一项是____。
A. 继承 出谋划策
B. 继承 建言献策
C. 秉承 建言献策
D. 秉承 出谋划策

请从 A、B、C、D 中选择唯一正确的答案。最后一行只写“答案：X”，其中 X 替换为所选字母。<|im_end|>
<|im_start|>assistant
```

**E1：**

```text
<|im_start|>system
你正在回答中文单项选择题。<|im_end|>
<|im_start|>user
改革开放以来，中国农学会____“献身、创新、求实、协作”的宗旨，始终不渝地坚持以推动农业科技进步、促进农村发展为己任，大力开展学术交流和科技普及，积极____和举荐人才，为提高广大农民科技素质、加快农业科技进步作出了重要贡献。 填入画横线部分最恰当的一项是____。
A. 继承 出谋划策
B. 继承 建言献策
C. 秉承 建言献策
D. 秉承 出谋划策

答题要求（必须遵守）：
1. 只能从中选择一个选项字母：A、B、C 或 D。
2. 不要输出解题过程、不要复述题目、不要解释理由。
3. 最后一行只写“答案：X”，其中 X 替换为所选字母。<|im_end|>
<|im_start|>assistant
```

两者前 240 字符完全相同，从第 240 字符起才分叉。

### 4.3 解析器规则

`parse_answer()`（未改动）：

1. NFKC 归一化 + `strip()` + `upper()`
2. 整体匹配 `[A-D][。.]?` → 取该字母
3. 否则末行须匹配 `^(?:最终答案|答案|FINAL ANSWER|ANSWER)\s*:`
4. 所有标记行须能完整匹配 `...\s*:\s*([A-D])[。.]?`
5. 标记行给出的字母须唯一，否则返回 `None`（计为无效，但仍计入分母）

---

## 5. 模型版本与文件校验值

目录：`models/Qwen2.5-1.5B-Instruct`（本机为 `D:\ceval\models\Qwen2.5-1.5B-Instruct`）

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `model.safetensors` | 3,087,467,144 | `DD924A11B4C220F385B51FFA522DAEA7C9F3D850E31B162BB5661DF483C6D3EE` |
| `config.json` | 660 | `98D2FF8CC47488D08A2B0B3ACF4EB99EF210779B42BD48605F6B8E36ACDBF670` |
| `generation_config.json` | 242 | `E558847A8B4402616F1273797B015104DC266FE4B520056FCA88823BA8F8EBE6` |
| `tokenizer.json` | 7,031,645 | `C0382117EA329CDF097041132F6D735924B697924D6F6FC3945713E96CE87539` |
| `tokenizer_config.json` | 7,305 | `5B5D4F65D0ACD3B2D56A35B56D374A36CBC1C8FA5CF3B3FEBBBFABF22F359583` |
| `vocab.json` | 2,776,833 | `CA10D7E9FB3ED18575DD1E277A2579C16D108E32F27439684AFA0E10B1440910` |
| `merges.txt` | 1,671,839 | `599BAB54075088774B1733FDE865D5BD747CBCC7A547C5BC12610E874E26F5E3` |

核对：`Get-FileHash <路径>\model.safetensors -Algorithm SHA256`

`generation_config.json` 里是 `do_sample=true, temperature=0.7, top_p=0.8`，
但本项目显式构造 `GenerationConfig(do_sample=False, max_new_tokens=32, use_cache=True)` 覆盖它，
只取其中的 `eos_token_id`（`[151645, 151643]`）与 `pad_token_id`（`151643`）。

---

## 6. 生成配置

| 参数 | 值 | 说明 |
|---|---|---|
| `do_sample` | `False` | greedy，确定性解码 |
| `max_new_tokens` | `32` | 与参考项目一致 |
| `use_cache` | `True` | |
| `eos_token_id` | `[151645, 151643]` | 来自模型 `config.json` |
| `pad_token_id` | `151643` | |
| `torch_dtype` | `float32` | CPU 上最优 |
| `device` | `cpu` | 未使用 GPU |
| `threads` | 8 | `torch.set_num_threads(8)` |
| `add_special_tokens` | `False` | 与参考项目一致 |
| 批量 | **无** | 每条一次 `model.generate` |

计时：`generate()` 调用的墙钟时间，**热身一次后开始**（热身题 `热身题。请输出答案：A`），
不含模型加载。

---

## 7. 关键实验对应的 commit hash

仓库：`D:\Desktop\GPT\DSH\ceval-work`（分支 `main`）

两个实验使用同一版代码，因此 commit 相同：

| 实验 | 配置 | template | 代码 commit（8 位） |
|---|---|---|---|
| E0 | 基线（复现参考项目） | baseline | `0aa7663c` |
| E1 | 改动1 格式契约 | contract | `0aa7663c` |

完整 commit：`0aa7663c027b6e3a7477082e8c3cecc20ac20a18`

| 文件 | SHA-256 |
|---|---|
| `eval.py` | `11de843d0d80a8e9d80d7b60d3c8c0034c9c61c10739afb3beba79102d1fc81f` |
| `data/subset.json` | `de1564c88ee25d7411d21b71ea7f868157f87ffcce3604c63415cc452bec2439` |

核对：

```powershell
git rev-parse HEAD
foreach ($e in 'E0','E1') {
    $s = Get-Content "runs\$e\summary.json" -Raw | ConvertFrom-Json
    "$e : git=$($s.git_commit.Substring(0,8))  template=$($s.template)  script=$($s.script_sha256.Substring(0,16))"
}
```

> 每份 `summary.json` 都记录 `git_commit`、`script_sha256`、`template`，
> 可据此确认「这个数字是哪版代码、哪个模板跑出来的」。

---

## 8. 结果文件字段

`runs/E*/predictions.jsonl`（每题一行，字段与参考项目一致）：

| 字段 | 含义 |
|---|---|
| `subject` / `split` / `id` | 学科 / 划分 / 题号 |
| `prompt` | 完整输入（含 chat template 标记） |
| `raw_output` | 模型原始输出，未清洗 |
| `reference` / `prediction` | 标准答案 / 解析结果（`null` 为解析失败） |
| `correct` / `valid` | 是否答对 / 是否能解析 |
| `truncated` / `parse_failed` | 是否截断 / 是否解析失败 |
| `input_tokens` / `output_tokens` | token 数 |
| `seconds` | 该题耗时 |

`runs/E*/summary.json`：`overall` 与 `by_subject` 全部指标，
加 `subset_sha256`、`model`（含各文件 sha256）、`torch`、`transformers`、
`git_commit`、`script_sha256`、`template`、`generation`。

---

## 9. 复现检查清单

- [ ] `model.safetensors` SHA-256 与第 5 节一致
- [ ] `data/subset.json` SHA-256 = `de1564c88ee25d7411d21b71ea7f868157f87ffcce3604c63415cc452bec2439`
- [ ] `eval.py` SHA-256 = `11de843d0d80a8e9d80d7b60d3c8c0034c9c61c10739afb3beba79102d1fc81f`
- [ ] `E0` 准确率 = **69.50%**，且与参考项目逐题一致
- [ ] `E1` 准确率 = **71.50%**，平均输出 token 明显短于 E0（4.00 → 3.36）
