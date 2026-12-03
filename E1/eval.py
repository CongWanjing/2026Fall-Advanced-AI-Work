"""C-Eval baseline with local PyTorch and Transformers inference."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import random
import re
import statistics
import subprocess
import time
import unicodedata
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DATA_ID = "ceval/ceval-exam"
DATA_REV = "617524a00b307ff6f9933702f724131fe12ca7ce"
MODELS = {
    "1.5b": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
}
CHOICES = "ABCD"
SYSTEM = "你正在回答中文单项选择题。"
INSTRUCTION = "请从 A、B、C、D 中选择唯一正确的答案。最后一行只写“答案：X”，其中 X 替换为所选字母。"
# 改动1：新增一条格式契约指令；末尾仍是「答案：X」，因此解析器无需改动。
INSTRUCTION_CONTRACT = (
    "答题要求（必须遵守）：\n"
    "1. 只能从中选择一个选项字母：A、B、C 或 D。\n"
    "2. 不要输出解题过程、不要复述题目、不要解释理由。\n"
    "3. 最后一行只写“答案：X”，其中 X 替换为所选字母。"
)
DEFAULT_SEED = 20261202
SUBJECT_COUNT = 10
PER_SUBJECT = 20
MAX_NEW_TOKENS = 32


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


def question_text(row):
    options = "\n".join(f"{key}. {row[key]}" for key in CHOICES)
    return f"{row['question']}\n{options}"


def clean_rows(subject, rows):
    seen_ids = set()
    unique = set()
    clean = []
    for row in rows:
        if row.get("answer") not in tuple(CHOICES):
            continue
        if any(not str(row.get(field) or "").strip() for field in ("question", *CHOICES)):
            continue
        sample = {
            "subject": subject, "split": "val", "id": str(row["id"]),
            **{field: str(row[field]) for field in ("question", *CHOICES, "answer")},
        }
        normalized = " ".join(unicodedata.normalize("NFKC", question_text(sample)).split())
        if sample["id"] not in seen_ids and normalized not in unique:
            clean.append(sample)
            seen_ids.add(sample["id"])
            unique.add(normalized)
    return sorted(clean, key=lambda sample: sample["id"])


def load_val_rows(args):
    if args.csv_zip:
        with zipfile.ZipFile(args.csv_zip) as archive:
            records = {}
            for member in sorted(archive.namelist()):
                match = re.fullmatch(r"(.+)_val\.csv", Path(member).name)
                if match:
                    with archive.open(member) as source:
                        csv_rows = csv.DictReader(io.TextIOWrapper(source, encoding="utf-8-sig", newline=""))
                        records[match[1]] = clean_rows(match[1], csv_rows)
        return records, {"format": "csv_zip", "sha256": file_sha256(args.csv_zip)}

    try:
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError("准备 Parquet 题集需要 pyarrow，请先安装 requirements.txt。") from error
    if args.parquet_dir:
        root = args.parquet_dir
    else:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as error:
            raise RuntimeError("下载题集需要 huggingface_hub，请先安装 requirements.txt。") from error
        root = Path(snapshot_download(
            DATA_ID, repo_type="dataset", revision=DATA_REV,
            allow_patterns=["*/val-*.parquet"], local_files_only=args.offline,
        ))
    by_subject = {}
    source = {"format": "parquet"}
    if args.parquet_dir:
        source["files"] = {}
    else:
        source["revision"] = DATA_REV
    for path in sorted(root.glob("*/val-*.parquet")):
        by_subject.setdefault(path.parent.name, []).extend(pq.ParquetFile(path).read().to_pylist())
        if args.parquet_dir:
            source["files"][path.relative_to(root).as_posix()] = file_sha256(path)
    return {subject: clean_rows(subject, rows) for subject, rows in by_subject.items()}, source


def prepare(args):
    if args.subset.exists():
        raise FileExistsError(f"题集已存在：{args.subset}。复用它或选择新的输出文件名。")
    records, source = load_val_rows(args)
    eligible = sorted(subject for subject, group in records.items() if len(group) >= PER_SUBJECT)
    if len(eligible) < SUBJECT_COUNT:
        raise ValueError(f"只有 {len(eligible)} 科满足每科 {PER_SUBJECT} 题，请检查数据是否完整。")
    rng = random.Random(args.seed)
    subjects = sorted(rng.sample(eligible, SUBJECT_COUNT))
    questions = [sample for subject in subjects for sample in rng.sample(records[subject], PER_SUBJECT)]
    rng.shuffle(questions)
    args.subset.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.subset, {
        "dataset": DATA_ID, "source": source, "seed": args.seed, "subjects": subjects,
        "rule": "从有至少20道有效val题的学科中用固定种子抽10科，每科抽20题，再固定顺序。",
        "questions": questions,
    })
    print(f"已保存固定题集：{args.subset}（{len(questions)} 题）")


def parse_answer(text):
    """Accept a bare option or one consistent set of complete marked answer lines."""
    normalized = unicodedata.normalize("NFKC", text).strip().upper()
    if re.fullmatch(r"[A-D][。.]?", normalized):
        return normalized[0]
    lines = [line.strip() for line in normalized.splitlines() if line.strip()]
    marker = r"^(?:最终答案|答案|FINAL ANSWER|ANSWER)\s*:"
    if not lines or not re.match(marker, lines[-1]):
        return None
    marked = [line for line in lines if re.match(marker, line)]
    matches = [
        re.fullmatch(r"(?:最终答案|答案|FINAL ANSWER|ANSWER)\s*:\s*([A-D])[。.]?", line)
        for line in marked
    ]
    if not matches or any(match is None for match in matches):
        return None
    answers = {match[1] for match in matches}
    return answers.pop() if len(answers) == 1 else None


def load_model(args, seed):
    try:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    except ImportError as error:
        raise RuntimeError("需要 PyTorch 和 Transformers，请先安装 requirements.txt。") from error

    torch.manual_seed(seed)
    torch.set_num_threads(args.threads)
    model_id, revision = MODELS[args.model]
    source = str(args.model_dir.resolve()) if args.model_dir else model_id
    settings = {"local_files_only": args.offline or bool(args.model_dir), "trust_remote_code": False}
    if args.model_dir is None:
        settings["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(source, **settings)
    model = AutoModelForCausalLM.from_pretrained(
        source, torch_dtype=torch.float32, use_safetensors=True, **settings,
    ).to("cpu").eval()
    eos = model.generation_config.eos_token_id
    if not isinstance(eos, (int, list)):
        raise ValueError("模型缺少有效的结束标记配置。")
    eos_ids = set(eos if isinstance(eos, list) else [eos])
    generate_config = GenerationConfig(
        do_sample=False, max_new_tokens=MAX_NEW_TOKENS, use_cache=True,
        eos_token_id=eos, pad_token_id=tokenizer.pad_token_id,
    )

    @torch.inference_mode()
    def generate(question):
        prompt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"{question}\n\n{args.instruction}"},
            ],
            tokenize=False, add_generation_prompt=True,
        )
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        prompt_ids = encoded["input_ids"]
        response_ids = model.generate(**encoded, generation_config=generate_config)[0, prompt_ids.shape[-1]:]
        tokens = response_ids.tolist()
        return {
            "prompt": prompt,
            "text": tokenizer.decode(tokens, skip_special_tokens=True),
            "input_tokens": prompt_ids.shape[-1], "output_tokens": len(tokens),
            "truncated": len(tokens) >= MAX_NEW_TOKENS and tokens[-1] not in eos_ids,
        }

    model_meta = {"id": model_id}
    if args.model_dir:
        manifest = list(sorted(
            path for path in args.model_dir.iterdir()
            if path.suffix in {".safetensors", ".json", ".txt", ".jinja", ".model"}
        ))
        model_meta.update({"source": "local", "sha256": {path.name: file_sha256(path) for path in manifest}})
    else:
        model_meta.update({"source": "hub", "revision": revision})
    return generate, {
        "model": model_meta, "torch": torch.__version__, "transformers": transformers.__version__,
        "precision": "float32", "device": "cpu", "threads": torch.get_num_threads(),
        "generation": generate_config.to_dict(),
    }


def evaluate(questions, generate, evidence):
    results = []
    for row in questions:
        start = time.perf_counter()
        raw = generate(question_text(row))
        seconds = time.perf_counter() - start
        prediction = parse_answer(raw["text"])
        result = {
            "subject": row["subject"], "split": row["split"], "id": row["id"],
            "prompt": raw["prompt"], "raw_output": raw["text"],
            "reference": row["answer"], "prediction": prediction,
            "correct": prediction == row["answer"], "valid": prediction is not None,
            "truncated": raw["truncated"], "parse_failed": prediction is None,
            "input_tokens": raw["input_tokens"], "output_tokens": raw["output_tokens"],
            "seconds": seconds,
        }
        evidence.write(json.dumps(result, ensure_ascii=False) + "\n")
        evidence.flush()
        results.append(result)
        if len(results) % 10 == 0 or len(results) == len(questions):
            print(f"完成 {len(results)}/{len(questions)} 题", flush=True)
    return results


def summarize(rows):
    def group_metrics(group):
        count = len(group)
        correct = sum(row["correct"] for row in group)
        valid = sum(row["valid"] for row in group)
        seconds = sum(row["seconds"] for row in group)
        return {
            "questions": count, "correct": correct, "accuracy": correct / count,
            "format_valid": valid, "format_valid_rate": valid / count,
            "truncated": sum(row["truncated"] for row in group),
            "truncation_rate": sum(row["truncated"] for row in group) / count,
            "parse_failures": count - valid,
            "seconds_total": seconds, "seconds_per_question": seconds / count,
            "seconds_median": statistics.median(row["seconds"] for row in group),
            "generate_calls": count,
            "output_tokens_mean": statistics.mean(row["output_tokens"] for row in group),
        }

    subjects = sorted({row["subject"] for row in rows})
    return {
        "overall": group_metrics(rows),
        "by_subject": {
            subject: group_metrics([row for row in rows if row["subject"] == subject])
            for subject in subjects
        },
    }


def run(args):
    subset = read_json(args.subset)
    questions = subset["questions"]
    counts = Counter(row["subject"] for row in questions)
    ids = {(row["subject"], row["split"], row["id"]) for row in questions}
    if (
        subset["dataset"] != DATA_ID or len(counts) != SUBJECT_COUNT
        or set(counts.values()) != {PER_SUBJECT} or len(ids) != len(questions)
        or any(row["split"] != "val" or row["answer"] not in tuple(CHOICES) for row in questions)
    ):
        raise ValueError("题集须来自 C-Eval val，包含 10 科各 20 道带有效标答、题号不重复的题。")
    if args.out.exists():
        raise FileExistsError(f"实验目录已存在：{args.out}。请指定新的 --out。")
    questions = questions[:args.smoke]
    args.out.mkdir(parents=True, exist_ok=False)
    summary_file = args.out / "summary.json"
    meta = {
        "status": "running", "mode": "smoke" if args.smoke else "baseline",
        "experiment_id": args.out.name, "operator": args.operator,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATA_ID, "dataset_source": subset["source"],
        "subset_sha256": file_sha256(args.subset),
        "seed": subset["seed"], "planned_questions": len(questions),
        "model_requested": MODELS[args.model][0], "device_requested": "cpu",
        "python": platform.python_version(), "os": platform.platform(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor(),
        "logical_cpu_count": os.cpu_count(),
        "git_commit": git_commit(), "script_sha256": file_sha256(Path(__file__)),
        "template": args.template,
    }
    write_json(summary_file, meta)
    try:
        generate, details = load_model(args, subset["seed"])
        meta.update(details)
        generate("热身题。请输出答案：A")
        with (args.out / "predictions.jsonl").open("x", encoding="utf-8") as evidence:
            results = evaluate(questions, generate, evidence)
        metrics = summarize(results)
        write_json(summary_file, {**meta, "status": "complete", **metrics})
    except (Exception, KeyboardInterrupt) as error:
        write_json(summary_file, {
            **meta, "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
            "error_type": type(error).__name__, "error": str(error),
        })
        raise
    print(json.dumps(metrics["overall"], ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description="C-Eval 本地 CPU 基线评测")
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="固定 200 道 C-Eval val 题")
    prep.add_argument("--subset", type=Path, default=Path("data/subset.json"))
    prep.add_argument("--seed", type=int, default=DEFAULT_SEED)
    source = prep.add_mutually_exclusive_group()
    source.add_argument("--csv-zip", type=Path, help="本地官方 C-Eval CSV 压缩包")
    source.add_argument("--parquet-dir", type=Path, help="本地官方数据快照目录")
    prep.add_argument("--offline", action="store_true", help="仅使用本地缓存")

    inference = sub.add_parser("run", help="生成答案并评测")
    inference.add_argument("--subset", type=Path, default=Path("data/subset.json"))
    inference.add_argument("--out", type=Path, required=True, help="新的实验结果目录")
    inference.add_argument("--operator", default="未填写", help="实验执行人")
    inference.add_argument("--model", choices=MODELS, default="1.5b")
    inference.add_argument("--model-dir", type=Path, help="所选模型的本地 Hugging Face 权重目录")
    inference.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
    inference.add_argument("--smoke", type=int, choices=range(5, 11), metavar="5–10")
    inference.add_argument("--offline", action="store_true", help="仅使用本地缓存")
    # 改动1：选择提示模板
    inference.add_argument("--template", choices=("baseline", "contract"), default="baseline",
                           help="baseline=原基线指令；contract=格式契约指令")
    args = parser.parse_args()
    if args.command == "run" and args.threads < 1:
        parser.error("--threads 必须为正整数")
    if args.command == "run":
        args.instruction = INSTRUCTION_CONTRACT if args.template == "contract" else INSTRUCTION
    try:
        (prepare if args.command == "prepare" else run)(args)
    except KeyboardInterrupt:
        parser.exit(130, "已中断；请查看结果目录中的状态和已写出的逐题记录。\n")
    except Exception as error:
        parser.exit(1, f"{type(error).__name__}: {error}\n")


if __name__ == "__main__":
    main()
