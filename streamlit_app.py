import streamlit as st
import pandas as pd

from subscription_agent import detect_subscriptions, detect_anomalies, generate_report, LLM

st.set_page_config(page_title="订阅扣费与异常账单监测 Agent", layout="wide")

st.title("🔍 订阅扣费与异常账单监测 Agent")
st.caption("上传账单 CSV，自动识别订阅/自动续费扣款，并揪出重复扣费、金额突变、陌生大额等异常账单")


def parse_csv_to_rows(file):
    """把上传的 CSV 转成 agent 需要的格式，并自动把「支出」金额转成负数。"""
    df = pd.read_csv(file)
    rows = []
    for _, row in df.iterrows():
        r = {"日期": "", "金额": 0.0, "方向": "", "商户": "", "分类": "", "备注": ""}
        for col in df.columns:
            if col in r:
                r[col] = row[col]
        # 金额转数值
        try:
            amount = float(r["金额"])
        except (ValueError, TypeError):
            amount = 0.0
        # 方向自动转负：金额为正但方向标了支出时，转成负数
        direction = "".join(str(r.get(k, "")) for k in ("方向", "收支", "收/支"))
        if amount > 0 and any(w in direction for w in ("支出", "支", "消费", "转出")):
            amount = -amount
        r["金额"] = amount
        r["日期"] = str(r["日期"]).strip()
        rows.append(r)
    return rows


# ---- 侧边栏：上传账单 或 用示例 ----
with st.sidebar:
    st.header("📂 输入账单")
    uploaded = st.file_uploader("上传你的账单 CSV", type=["csv"])
    use_sample = st.button("用示例账单演示")

rows = None
if use_sample:
    try:
        rows = parse_csv_to_rows("sample_bills.csv")
    except Exception as e:
        st.warning("没找到示例账单文件。")
elif uploaded is not None:
    try:
        rows = parse_csv_to_rows(uploaded)
    except Exception as e:
        st.error(f"读取失败，请确认是 CSV 文件：{e}")

if rows is not None and rows:
    subs = detect_subscriptions(rows)
    anomalies = detect_anomalies(rows, subs)

    # ---- 概览指标 ----
    spend_rows = [r for r in rows if r["金额"] < 0]
    total_spend = sum(r["金额"] for r in spend_rows)
    sub_total = sum(s["累计扣费"] for s in subs)
    c1, c2, c3 = st.columns(3)
    c1.metric("总支出（元）", f"{abs(total_spend):.2f}")
    c2.metric("订阅/自动续费", f"{len(subs)} 项")
    c3.metric("异常账单", f"{len(anomalies)} 条")

    st.markdown("---")

    # ---- 完整报告 ----
    report = generate_report(rows, subs, anomalies)
    st.subheader("📋 监测报告")
    st.text(report)

    # ---- 订阅清单表格 ----
    if subs:
        st.markdown("---")
        st.subheader("📌 订阅 / 自动续费清单")
        st.dataframe(pd.DataFrame(subs), use_container_width=True)

    # ---- 异常账单表格 ----
    if anomalies:
        st.markdown("---")
        st.subheader("⚠️ 异常账单")
        st.dataframe(pd.DataFrame(anomalies), use_container_width=True)

    # ---- 自然语言问答（本地 Ollama 可用时生效）----
    st.markdown("---")
    st.subheader("💬 问问这个 Agent")
    question = st.text_input("比如：我有没有被乱扣费？")
    if question:
        llm = LLM()
        system = ("你是一个账单管家。请用简洁的中文回答用户问题，"
                  "只依据下面的报告内容回答，不要编造报告里没有的信息。")
        prompt = f"用户问题：{question}\n\n下面是监测报告：\n{report}\n\n请用几句话回答用户。"
        answer = llm.chat(prompt, system=system)
        if answer:
            st.success(answer)
        else:
            st.info("本地大模型（Ollama）未连接，这是云端部署的规则模式。"
                    "检测结果已在上方完整给出。")
else:
    st.info("👈 在左侧上传你的账单 CSV，或点「用示例账单演示」开始。")
