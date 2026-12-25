
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ==========================================
# Candle Image Lab Ver.2
# Synthetic chart educational application
# ==========================================

st.set_page_config(
    page_title="Candle Image Lab Ver.2",
    page_icon="📊",
    layout="wide"
)

# ---------- 画面デザイン ----------
st.title("📊 Candle Image Lab")
st.caption("Ver.2 | 架空ローソク足の形状分析・学習アプリ")

st.info(
    "このアプリは架空データのみを使用します。"
    "実際の金融市場の予測や売買判断には使用しません。"
)

# ---------- サイドバー ----------
st.sidebar.header("設定")

count = st.sidebar.slider(
    "ローソク足の本数",
    min_value=20,
    max_value=150,
    value=60,
    step=10
)

seed = st.sidebar.number_input(
    "データ生成番号",
    min_value=1,
    max_value=999999,
    value=42
)

volatility = st.sidebar.slider(
    "架空データの変動幅",
    min_value=0.5,
    max_value=5.0,
    value=2.0,
    step=0.5
)

# ---------- 架空データ生成 ----------
@st.cache_data
def generate_data(count, seed, volatility):
    rng = np.random.default_rng(seed)

    rows = []
    previous_close = 100.0

    for i in range(count):
        change = rng.normal(0, volatility)

        open_price = previous_close
        close_price = max(1, open_price + change)

        upper_wick = rng.uniform(0.1, volatility * 1.5)
        lower_wick = rng.uniform(0.1, volatility * 1.5)

        high = max(open_price, close_price) + upper_wick
        low = max(
            0.1,
            min(open_price, close_price) - lower_wick
        )

        rows.append({
            "番号": i + 1,
            "始値": open_price,
            "高値": high,
            "安値": low,
            "終値": close_price
        })

        previous_close = close_price

    return pd.DataFrame(rows)


df = generate_data(count, seed, volatility)

# ---------- 形状分析 ----------
def analyze_candle(row):
    open_price = row["始値"]
    high = row["高値"]
    low = row["安値"]
    close = row["終値"]

    body = abs(close - open_price)
    upper = high - max(open_price, close)
    lower = min(open_price, close) - low
    total = max(high - low, 0.000001)

    if close > open_price:
        direction = "陽線"
    elif close < open_price:
        direction = "陰線"
    else:
        direction = "同値"

    body_ratio = body / total * 100

    if body_ratio < 10:
        shape = "小さな実体"
    elif body_ratio > 70:
        shape = "大きな実体"
    else:
        shape = "通常の実体"

    if upper > body * 2 and upper > lower * 1.5:
        wick = "上ヒゲが長い"
    elif lower > body * 2 and lower > upper * 1.5:
        wick = "下ヒゲが長い"
    elif upper > body * 2 and lower > body * 2:
        wick = "上下ヒゲが長い"
    else:
        wick = "標準的なヒゲ"

    return pd.Series({
        "方向": direction,
        "実体幅": round(body, 3),
        "上ヒゲ": round(upper, 3),
        "下ヒゲ": round(lower, 3),
        "実体割合(%)": round(body_ratio, 1),
        "実体分類": shape,
        "ヒゲ分類": wick
    })


analysis = df.apply(analyze_candle, axis=1)
result = pd.concat([df, analysis], axis=1)

# ---------- グラフ ----------
st.subheader("1. 架空ローソク足チャート")

fig, ax = plt.subplots(figsize=(13, 5))

for _, row in result.iterrows():
    x = row["番号"]
    o = row["始値"]
    h = row["高値"]
    l = row["安値"]
    c = row["終値"]

    color = "#26a69a" if c >= o else "#ef5350"

    ax.plot(
        [x, x],
        [l, h],
        color=color,
        linewidth=1.2
    )

    bottom = min(o, c)
    height = max(abs(c - o), 0.03)

    rect = Rectangle(
        (x - 0.3, bottom),
        0.6,
        height,
        facecolor=color,
        edgecolor=color
    )

    ax.add_patch(rect)

ax.set_title("Synthetic Candlestick Chart")
ax.set_xlabel("Candle Number")
ax.set_ylabel("Synthetic Price")
ax.grid(alpha=0.2)

st.pyplot(fig)
plt.close(fig)

# ---------- 基本統計 ----------
st.subheader("2. データ概要")

col1, col2, col3, col4 = st.columns(4)

col1.metric("ローソク足数", f"{len(result)}本")
col2.metric("陽線", f"{(result['方向'] == '陽線').sum()}本")
col3.metric("陰線", f"{(result['方向'] == '陰線').sum()}本")
col4.metric("平均実体幅", f"{result['実体幅'].mean():.3f}")

# ---------- 形状分類 ----------
st.subheader("3. 形状分析")

shape_counts = result["ヒゲ分類"].value_counts()

st.bar_chart(shape_counts)

col1, col2 = st.columns(2)

with col1:
    st.write("実体の分類")
    st.bar_chart(result["実体分類"].value_counts())

with col2:
    st.write("ヒゲの分類")
    st.bar_chart(result["ヒゲ分類"].value_counts())

# ---------- 詳細データ ----------
st.subheader("4. ローソク足ごとの分析")

st.dataframe(
    result,
    use_container_width=True,
    hide_index=True
)

# ---------- 個別分析 ----------
st.subheader("5. 個別ローソク足の確認")

selected = st.slider(
    "分析するローソク足番号",
    min_value=1,
    max_value=count,
    value=count
)

selected_row = result.iloc[selected - 1]

st.write(f"### ローソク足 #{selected}")

a, b, c = st.columns(3)

a.metric("方向", selected_row["方向"])
b.metric("実体分類", selected_row["実体分類"])
c.metric("ヒゲ分類", selected_row["ヒゲ分類"])

st.write(
    f"実体割合：{selected_row['実体割合(%)']}%"
)

# ---------- CSV保存 ----------
st.subheader("6. データ保存")

csv = result.to_csv(
    index=False,
    encoding="utf-8-sig"
)

st.download_button(
    label="分析結果をCSVでダウンロード",
    data=csv,
    file_name="candle_analysis.csv",
    mime="text/csv"
)

# ---------- 動作確認 ----------
st.divider()

st.success("アプリの画面表示・データ生成・形状分析が完了しました。")

st.caption(
    "Candle Image Lab Ver.2 | Synthetic educational data only"
)
