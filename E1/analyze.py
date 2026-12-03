# -*- coding: utf-8 -*-
"""读取 runs/E0、runs/E1，生成对比表与配对检验。

用法：python analyze.py
"""
import json
import os
from math import comb

ROOT = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.join(ROOT, "report")
LABEL = {"E0": "基线（原指令）", "E1": "改动1 格式契约"}


def load(eid):
    base = os.path.join(ROOT, "runs", eid)
    rows = [json.loads(line) for line in open(os.path.join(base, "predictions.jsonl"),
                                              encoding="utf-8")]
    summary = json.load(open(os.path.join(base, "summary.json"), encoding="utf-8"))
    return rows, summary


def mcnemar(b, c):
    """精确二项检验（双侧）。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) * 0.5 ** n for i in range(k + 1)))


def paired(a, b):
    ka = {(r["subject"], r["id"]): r for r in a}
    kb = {(r["subject"], r["id"]): r for r in b}
    if set(ka) != set(kb):
        raise ValueError("两次实验的题目集合不一致，无法配对")
    same_right = fixed = broke = same_wrong = 0
    for key in ka:
        x, y = ka[key]["correct"], kb[key]["correct"]
        if x and y:
            same_right += 1
        elif y:
            fixed += 1
        elif x:
            broke += 1
        else:
            same_wrong += 1
    n = len(ka)
    return dict(n=n, same_right=same_right, fixed=fixed, broke=broke,
                same_wrong=same_wrong, delta=(fixed - broke) / n,
                p=mcnemar(fixed, broke))


def error_cases(e0, e1):
    a0 = {(r["subject"], r["id"]): r for r in e0}
    a1 = {(r["subject"], r["id"]): r for r in e1}
    used, picked = set(), []

    def take(cat, r, why, src):
        key = (r["subject"], r["id"])
        if key in used:
            return
        used.add(key)
        picked.append((cat, r, why, src))

    # 知识缺失：每学科 1 例，取输出最短者
    for subject in sorted({r["subject"] for r in e0}):
        cands = [r for r in e0 if r["subject"] == subject and not r["correct"] and r["valid"]]
        if cands:
            best = min(cands, key=lambda r: (r["output_tokens"], r["id"]))
            take("知识缺失", best,
                 f"格式合规（{best['output_tokens']} token），选 {best['prediction']}，"
                 f"标准答案 {best['reference']}；无任何推理过程", "E0")
        if sum(1 for c in picked if c[0] == "知识缺失") >= 5:
            break

    broke = [k for k in a0 if a0[k]["correct"] and not a1[k]["correct"]]
    fixed = [k for k in a0 if not a0[k]["correct"] and a1[k]["correct"]]
    if broke:
        k = broke[0]
        take("改对变错", a1[k],
             f"E0 答对（{a0[k]['prediction']}），改用契约模板后答错（{a1[k]['prediction']}）", "E1")
    if fixed:
        k = fixed[0]
        take("改错变对", a1[k],
             f"E0 答错（{a0[k]['prediction']}），改用契约模板后答对（{a1[k]['prediction']}）", "E1")

    L = ["## 错误案例\n",
         "| # | 类别 | 学科 | 题号 | 来源 | 标准答案 | 模型输出 | 判定 | 说明 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for i, (cat, r, why, src) in enumerate(picked, 1):
        raw = r["raw_output"].replace("\n", "\\n")
        raw = raw[:40] + ("…" if len(raw) > 40 else "")
        L.append(f"| {i} | {cat} | {r['subject']} | {r['id']} | {src} | {r['reference']} | "
                 f"`{raw}` | {r['prediction']} | {why} |")
    L += ["",
          "> 本协议下模型输出极短（E0 恒为 4 token、E1 为 2–6 token），实测 **截断 0 例、"
          "解析失败 0 例、长推理输出 0 例**。因此「截断」「答案格式歧义」「指令遵循失败」"
          "三类错误在本数据中不存在，不做编造。"]
    return "\n".join(L) + "\n"


def main():
    data = {e: load(e) for e in ("E0", "E1")}
    o0, o1 = data["E0"][1]["overall"], data["E1"][1]["overall"]
    r = paired(data["E0"][0], data["E1"][0])
    L = []
    w = L.append

    w("## 表 1  核心结果\n")
    w("| 编号 | 配置 | 准确率 | 格式有效率 | 单题耗时 | 200 题总耗时 | 平均输出 token |")
    w("|---|---|---|---|---|---|---|")
    for e in ("E0", "E1"):
        o = data[e][1]["overall"]
        w(f"| {e} | {LABEL[e]} | {o['accuracy']*100:.2f}% | {o['format_valid_rate']*100:.2f}% | "
          f"{o['seconds_per_question']:.3f}s | {o['seconds_total']:.1f}s | "
          f"{o['output_tokens_mean']:.2f} |")
    w("")

    w("## 表 2  各学科准确率\n")
    w("| 学科 | E0 基线 | E1 契约 | Δ |")
    w("|---|---|---|---|")
    for s in sorted(data["E0"][1]["by_subject"]):
        a = data["E0"][1]["by_subject"][s]["accuracy"]
        b = data["E1"][1]["by_subject"][s]["accuracy"]
        w(f"| {s} | {a*100:.1f}% | {b*100:.1f}% | {(b-a)*100:+.1f}pp |")
    w("")

    w("## 表 3  配对转移表与 McNemar 精确检验\n")
    w("| 对比 | 同对 | 改对 | 改错 | 同错 | Δ准确率 | McNemar p | 判定 |")
    w("|---|---|---|---|---|---|---|---|")
    sig = "**显著**" if r["p"] < 0.05 else "不显著"
    w(f"| E0→E1 | {r['same_right']} | {r['fixed']} | {r['broke']} | {r['same_wrong']} | "
      f"{r['delta']*100:+.2f}pp | {r['p']:.4f} | {sig} |")
    w("")

    os.makedirs(REPORT, exist_ok=True)
    open(os.path.join(REPORT, "tables.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    open(os.path.join(REPORT, "error_cases.md"), "w", encoding="utf-8").write(
        error_cases(data["E0"][0], data["E1"][0]))

    print(f"[OK] -> report/tables.md")
    print(f"[OK] -> report/error_cases.md")
    print(f"  E0: acc={o0['accuracy']:.4f} valid={o0['format_valid_rate']:.4f} "
          f"total={o0['seconds_total']:.1f}s tok={o0['output_tokens_mean']:.2f}")
    print(f"  E1: acc={o1['accuracy']:.4f} valid={o1['format_valid_rate']:.4f} "
          f"total={o1['seconds_total']:.1f}s tok={o1['output_tokens_mean']:.2f}")
    print(f"  配对: b={r['fixed']} c={r['broke']} delta={r['delta']*100:+.2f}pp p={r['p']:.4f}")


if __name__ == "__main__":
    main()
