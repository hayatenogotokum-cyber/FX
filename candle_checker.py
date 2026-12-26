
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from datetime import datetime

st.set_page_config(
    page_title="Candle Analysis AI Ver.7",
    page_icon="📊",
    layout="wide"
)

st.title("Candle Analysis AI Ver.7")
st.caption("Synthetic Candlestick Analysis & Pattern Learning Lab")

# -----------------------------
# 1. データ生成
# -----------------------------

def generate_data(n=100, seed=42, volatility=1.0):
    rng = np.random.default_rng(seed)
    close = [100.0]

    for i in range(1, n + 1):
        change = rng.normal(0, volatility)
        close.append(max(1, close[-1] + change))

    rows = []

    for i in range(1, len(close)):
        o = close[i - 1]
        c = close[i]
        spread = abs(rng.normal(0.5, 0.3)) + 0.1
        h = max(o, c) + spread * rng.uniform(0.3, 1.5)
        l = min(o, c) - spread * rng.uniform(0.3, 1.5)

        rows.append({
            "index": i,
            "open": o,
            "high": h,
            "low": l,
            "close": c
        })

    return pd.DataFrame(rows)


# -----------------------------
# 2. ローソク足の特徴量
# -----------------------------

def calculate_features(df):
    x = df.copy()

    x["body"] = abs(x["close"] - x["open"])
    x["range"] = x["high"] - x["low"]

    x["upper_wick"] = (
        x["high"] - x[["open", "close"]].max(axis=1)
    )

    x["lower_wick"] = (
        x[["open", "close"]].min(axis=1) - x["low"]
    )

    x["body_ratio"] = (
        x["body"] / x["range"].replace(0, np.nan)
    )

    x["upper_ratio"] = (
        x["upper_wick"] / x["range"].replace(0, np.nan)
    )

    x["lower_ratio"] = (
        x["lower_wick"] / x["range"].replace(0, np.nan)
    )

    x["direction"] = np.where(
        x["close"] > x["open"], "陽線",
        np.where(x["close"] < x["open"], "陰線", "同値")
    )

    x["shape"] = "通常"

    x.loc[x["body_ratio"] <= 0.1, "shape"] = "十字線型"

    x.loc[
        (x["lower_ratio"] >= 0.6) &
        (x["upper_ratio"] <= 0.2),
        "shape"
    ] = "下ヒゲ長型"

    x.loc[
        (x["upper_ratio"] >= 0.6) &
        (x["lower_ratio"] <= 0.2),
        "shape"
    ] = "上ヒゲ長型"

    return x


# -----------------------------
# 3. 複数足パターン分析
# -----------------------------

def detect_patterns(df):
    patterns = [[] for _ in range(len(df))]

    for i in range(len(df)):
        row = df.iloc[i]

        if row["shape"] == "十字線型":
            patterns[i].append("十字線型")

        if row["shape"] == "下ヒゲ長型":
            patterns[i].append("下ヒゲ長型")

        if row["shape"] == "上ヒゲ長型":
            patterns[i].append("上ヒゲ長型")

        if i == 0:
            continue

        prev = df.iloc[i - 1]

        # 包み足型
        bullish_engulf = (
            prev["close"] < prev["open"]
            and row["close"] > row["open"]
            and row["open"] <= prev["close"]
            and row["close"] >= prev["open"]
        )

        bearish_engulf = (
            prev["close"] > prev["open"]
            and row["close"] < row["open"]
            and row["open"] >= prev["close"]
            and row["close"] <= prev["open"]
        )

        if bullish_engulf:
            patterns[i].append("陽線の包み足型")

        if bearish_engulf:
            patterns[i].append("陰線の包み足型")

        # はらみ足型
        inside = (
            row["high"] <= prev["high"]
            and row["low"] >= prev["low"]
        )

        if inside:
            patterns[i].append("はらみ足型")

    df["patterns"] = [
        "、".join(p) if p else "該当なし"
        for p in patterns
    ]

    return df


# -----------------------------
# 4. チャート描画
# -----------------------------

def draw_chart(df, palette):
    fig, ax = plt.subplots(figsize=(15, 6))

    for _, row in df.iterrows():
        o = row["open"]
        h = row["high"]
        l = row["low"]
        c = row["close"]
        x = row["index"]

        if c > o:
            color = palette["up"]
        elif c < o:
            color = palette["down"]
        else:
            color = palette["neutral"]

        ax.plot([x, x], [l, h], color=color, linewidth=1.2)

        bottom = min(o, c)
        height = abs(c - o)

        if height < 0.001:
            height = 0.001

        rect = Rectangle(
            (x - 0.3, bottom),
            0.6,
            height,
            facecolor=color,
            edgecolor=color
        )

        ax.add_patch(rect)

    ax.set_title("Synthetic Candlestick Chart")
    ax.set_xlabel("Candle Index")
    ax.set_ylabel("Synthetic Price")
    ax.grid(alpha=0.2)

    return fig


# -----------------------------
# 5. サイドバー
# -----------------------------

st.sidebar.header("設定")

count = st.sidebar.slider(
    "ローソク足の本数",
    30, 300, 100
)

seed = st.sidebar.number_input(
    "データ生成シード",
    min_value=1,
    max_value=999999,
    value=42
)

volatility = st.sidebar.slider(
    "架空データの変動幅",
    0.1, 3.0, 1.0
)

palette_name = st.sidebar.selectbox(
    "配色",
    ["赤・青", "緑・赤", "白・黒"]
)

if palette_name == "赤・青":
    palette = {
        "up": "#E53935",
        "down": "#1E88E5",
        "neutral": "#888888"
    }
elif palette_name == "緑・赤":
    palette = {
        "up": "#16A34A",
        "down": "#DC2626",
        "neutral": "#888888"
    }
else:
    palette = {
        "up": "#FFFFFF",
        "down": "#555555",
        "neutral": "#888888"
    }

# -----------------------------
# 6. データ生成・分析
# -----------------------------

df = generate_data(
    n=count,
    seed=int(seed),
    volatility=volatility
)

df = calculate_features(df)
df = detect_patterns(df)

# -----------------------------
# 7. チャート表示
# -----------------------------

st.subheader("① チャート")

fig = draw_chart(df, palette)
st.pyplot(fig)
plt.close(fig)

# -----------------------------
# 8. 基本統計
# -----------------------------

st.subheader("② 基本分析")

bull = int((df["direction"] == "陽線").sum())
bear = int((df["direction"] == "陰線").sum())
doji = int((df["shape"] == "十字線型").sum())

c1, c2, c3, c4 = st.columns(4)

c1.metric("陽線数", bull)
c2.metric("陰線数", bear)
c3.metric("十字線型", doji)
c4.metric("平均実体", round(df["body"].mean(), 3))

# -----------------------------
# 9. 形状分析
# -----------------------------

st.subheader("③ 形状分析")

shape_counts = df["shape"].value_counts()

st.bar_chart(shape_counts)

# -----------------------------
# 10. パターン分析
# -----------------------------

st.subheader("④ パターン検出")

pattern_counts = (
    df[df["patterns"] != "該当なし"]["patterns"]
    .value_counts()
)

if len(pattern_counts) > 0:
    st.dataframe(
        pattern_counts.rename("検出数"),
        use_container_width=True
    )
else:
    st.info("今回のデータでは対象パターンが見つかりませんでした。")

# -----------------------------
# 11. 連続性分析
# -----------------------------

st.subheader("⑤ 連続性分析")

df["same_direction"] = (
    df["direction"] == df["direction"].shift(1)
)

same_count = int(df["same_direction"].sum())

st.write(
    f"前の足と同じ方向だった回数：{same_count}"
)

st.write(
    f"連続性の割合：{same_count / max(1, len(df)-1) * 100:.1f}%"
)

# -----------------------------
# 12. ヒゲ分析
# -----------------------------

st.subheader("⑥ ヒゲ分析")

wick_df = df[["upper_wick", "lower_wick"]].copy()

st.line_chart(wick_df)

# -----------------------------
# 13. 分析レポート
# -----------------------------

st.subheader("⑦ 分析レポート")

st.write("今回の架空データの特徴")

if df["body"].mean() > df["range"].mean() * 0.5:
    st.write("- 平均的に実体が値幅の半分以上を占めています。")
else:
    st.write("- 平均的に実体は値幅に対して比較的小さめです。")

if df["upper_wick"].mean() > df["lower_wick"].mean():
    st.write("- 平均上ヒゲ長が平均下ヒゲ長を上回っています。")
elif df["upper_wick"].mean() < df["lower_wick"].mean():
    st.write("- 平均下ヒゲ長が平均上ヒゲ長を上回っています。")
else:
    st.write("- 平均上下ヒゲ長はほぼ同じです。")

st.write(
    f"- 検出パターン数："
    f"{int((df['patterns'] != '該当なし').sum())}"
)

st.caption(
    "このレポートは架空データの形状説明です。"
    "実際の相場予測や売買判断を示すものではありません。"
)

# -----------------------------
# 14. 詳細データ
# -----------------------------

st.subheader("⑧ 全ローソク足データ")

st.dataframe(
    df,
    use_container_width=True,
    height=400
)

# -----------------------------
# 15. CSV保存
# -----------------------------

st.subheader("⑨ データ保存")

csv = df.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="分析結果をCSVでダウンロード",
    data=csv,
    file_name="candle_analysis_ver7.csv",
    mime="text/csv"
)

# -----------------------------
# 16. 再現情報
# -----------------------------

st.subheader("⑩ 再現情報")

st.write({
    "version": "7.0",
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "seed": int(seed),
    "candle_count": count,
    "volatility": volatility,
    "palette": palette_name
})

st.success("分析処理が完了しました。")
