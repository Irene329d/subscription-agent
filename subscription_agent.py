#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
订阅扣费与异常账单监测 Agent
Subscription & Abnormal Bill Monitor

这个 Agent 干四件事：
1. 读取银行/信用卡流水（CSV 文件）
2. 自动识别"订阅/自动续费"类扣费（同一商户、固定金额、反复出现）
3. 检测异常账单（重复扣费、金额突变、陌生商户大额）
4. 生成中文报告，并用本地大模型（Ollama hermes3:8b）把人话说清楚

设计说明：这是一个真正的 Agent（感知 -> 执行 -> 表达），不是纯聊天机器人。
核心检测逻辑全部是确定性的 Python 代码，大模型只负责理解用户问题和把结果讲成人话。
即使大模型没开，Agent 也能正常运行（纯规则模式）。

运行方法（零依赖，Python 标准库即可）：
    python subscription_agent.py sample_bills.csv
    python subscription_agent.py sample_bills.csv "我有没有被乱扣费？"
"""

import csv
import json
import sys
import urllib.request
from collections import defaultdict


# ==================== 工具层：真正的业务逻辑 ====================

def load_transactions(path):
    """读取流水 CSV，返回交易列表。每一行是一个 dict。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            r["金额"] = float(r["金额"])
            r["日期"] = r["日期"].strip()
            # 兼容真实账单：金额是正数但方向标了"支出"时，自动转成负数
            direction = "".join(str(r.get(k, "")) for k in ("方向", "收支", "收/支"))
            if r["金额"] > 0 and any(w in direction for w in ("支出", "支", "消费", "转出")):
                r["金额"] = -r["金额"]
            rows.append(r)
    return rows


def detect_subscriptions(rows, min_occurrences=2):
    """
    识别订阅 / 自动续费扣费。
    规则：同一商户、金额完全相同、出现至少 min_occurrences 次，
    或者备注 / 分类里带"会员、订阅、续费、月费、年费、自动"等关键词。
    """
    by_merchant = defaultdict(list)
    for r in rows:
        if r["金额"] < 0:  # 只统计支出
            by_merchant[r["商户"]].append(r)

    subs = []
    for merchant, items in by_merchant.items():
        amount_counts = defaultdict(int)
        for it in items:
            amount_counts[it["金额"]] += 1

        # 找出该商户出现次数最多的固定金额
        best_amount = max(amount_counts, key=amount_counts.get)
        best_count = amount_counts[best_amount]

        # 关键词命中
        note = " ".join([it.get("备注", ""), it.get("分类", "")])
        keyword = any(k in note for k in ["会员", "订阅", "续费", "月费", "年费", "自动"])

        if best_count >= min_occurrences or keyword:
            dates = sorted(it["日期"] for it in items)
            subs.append({
                "商户": merchant,
                "固定金额": best_amount,
                "出现次数": best_count,
                "累计扣费": best_amount * best_count,
                "最早": dates[0],
                "最晚": dates[-1],
                "关键词命中": keyword,
            })
    return subs


def detect_anomalies(rows, subs):
    """检测异常账单，返回异常列表。"""
    anomalies = []

    # 规则 1：重复扣费（同一天、同一商户、同一金额出现两次及以上）
    seen = defaultdict(int)
    for r in rows:
        if r["金额"] < 0:
            seen[(r["日期"], r["商户"], r["金额"])] += 1
    for (date, merchant, amount), cnt in seen.items():
        if cnt >= 2:
            anomalies.append({
                "类型": "重复扣费",
                "商户": merchant,
                "金额": amount,
                "日期": date,
                "说明": f"同一天被扣了 {cnt} 次，疑似重复扣款",
            })

    # 规则 2：订阅金额突变（订阅商户这次扣的金额和平时不一样）
    sub_merchants = {s["商户"]: s["固定金额"] for s in subs}
    for r in rows:
        if r["金额"] < 0 and r["商户"] in sub_merchants:
            usual = sub_merchants[r["商户"]]
            if r["金额"] != usual:
                anomalies.append({
                    "类型": "金额突变",
                    "商户": r["商户"],
                    "金额": r["金额"],
                    "日期": r["日期"],
                    "说明": f"平时扣 {usual} 元，这次扣 {r['金额']} 元，金额变了",
                })

    # 规则 3：陌生商户大额（商户只出现一次，且金额较大）
    merchant_times = defaultdict(int)
    for r in rows:
        if r["金额"] < 0:
            merchant_times[r["商户"]] += 1
    for r in rows:
        if r["金额"] < 0 and merchant_times[r["商户"]] == 1 and abs(r["金额"]) >= 100:
            anomalies.append({
                "类型": "陌生商户大额",
                "商户": r["商户"],
                "金额": r["金额"],
                "日期": r["日期"],
                "说明": "这个商户只出现过一次，且金额较大，建议核实",
            })

    return anomalies


def generate_report(rows, subs, anomalies):
    """生成中文文本报告。"""
    spend_rows = [r for r in rows if r["金额"] < 0]
    total_spend = sum(r["金额"] for r in spend_rows)
    sub_total = sum(s["累计扣费"] for s in subs)

    lines = []
    lines.append("=" * 46)
    lines.append("订阅扣费与异常账单监测报告")
    lines.append("=" * 46)
    lines.append(f"总支出：{abs(total_spend):.2f} 元，共 {len(spend_rows)} 笔")
    lines.append(f"识别到订阅/自动续费 {len(subs)} 项，累计 {abs(sub_total):.2f} 元")
    lines.append("")

    lines.append("【订阅 / 自动续费清单】")
    for s in subs:
        lines.append(f"  - {s['商户']}：每次 {s['固定金额']} 元，"
                     f"出现 {s['出现次数']} 次，累计 {s['累计扣费']} 元")

    lines.append("")
    lines.append("【异常账单】")
    if not anomalies:
        lines.append("  （未发现明显异常）")
    for a in anomalies:
        lines.append(f"  - [{a['类型']}] {a['商户']} {a['金额']} 元 "
                     f"（{a['日期']}）：{a['说明']}")
    lines.append("=" * 46)
    return "\n".join(lines)


# ==================== 大模型层：本地 Ollama ====================

class LLM:
    """调用本地 Ollama（hermes3:8b）。连不上时返回 None，Agent 照常工作。"""

    def __init__(self, model="hermes3:8b", base_url="http://localhost:11434"):
        self.model = model
        self.base_url = base_url

    def chat(self, prompt, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages, "stream": False}
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self.base_url + "/api/chat",
            data=data,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result.get("message", {}).get("content", "")
        except Exception as e:
            print(f"[提示] Ollama 未连接（{e}），已切换到纯规则模式")
            return None


# ==================== Agent 层：感知 -> 执行 -> 表达 ====================

class SubscriptionGuardAgent:
    """订阅扣费与异常账单监测 Agent。"""

    def __init__(self, llm=None):
        self.llm = llm if llm is not None else LLM()

    def run(self, csv_path, user_query=None):
        # 1) 感知：读取账单
        rows = load_transactions(csv_path)

        # 2) 执行：调用真正的检测工具
        subs = detect_subscriptions(rows)
        anomalies = detect_anomalies(rows, subs)

        # 3) 报告：先输出确定性报告
        report = generate_report(rows, subs, anomalies)
        print(report)

        # 4) 表达：如果有大模型，就把结果讲成人话
        if user_query and self.llm:
            system = ("你是一个账单管家。请用简洁的中文回答用户的问题，"
                      "只依据下面的报告内容回答，不要编造报告里没有的信息。")
            prompt = f"用户问题：{user_query}\n\n下面是刚生成的监测报告：\n{report}\n\n请用几句话回答用户。"
            answer = self.llm.chat(prompt, system=system)
            if answer:
                print("\n【Agent 回答】")
                print(answer)

        return {"订阅": subs, "异常": anomalies}


if __name__ == "__main__":
    agent = SubscriptionGuardAgent()
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "sample_bills.csv"
    query = sys.argv[2] if len(sys.argv) > 2 else None
    agent.run(csv_path, user_query=query)
