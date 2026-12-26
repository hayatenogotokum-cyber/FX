
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import io

st.set_page_config(
    page_title="Candle Pattern Lab",
    page_icon="🕯️",
    layout="wide"
)

st.title("🕯️ Candle Pattern Lab")
st.caption("架空ローソク足の形状・ヒゲ・山谷・値動きの切り替わりを観察")

# =====================================
# 設定
# =====================================

st.sidebar.header("チャート設定")

selected = st.sidebar.selectbox(
    "内蔵チャート",
    [f"サンプル {i:02d}" for i in range(1, 25)]
)

candle_count = st.sidebar.slider(
    "ローソク足の本数",
    30, 120, 70, 10
)

# =====================================
# 架空OHLCデータ生成
# =====================================

def generate_data(seed, n=100):

    rng = np.random.default_rng(seed)

    styles = [
        "上昇",
        "下降",
        "横ばい",
        "上下動",
        "緩やかな上昇",
        "緩やかな下降"
    ]

    style = styles[seed % len(styles)]

    if style == "上昇":
        drift = 0.22
    elif style == "下降":
        drift = -0.22
    elif style == "横ばい":
        drift = 0
    elif style == "上下動":
        drift = 0
    elif style == "緩やかな上昇":
        drift = 0.08
    else:
        drift = -0.08

    close = [100.0]

    for i in range(1, n):

        noise = rng.normal(0, 0.65)

        if style == "上下動":
            noise += np.sin(i / 5) * 0.35

        close.append(
            close[-1] + drift + noise
        )

    close = np.array(close)

    open_price = np.empty(n)
    high = np.empty(n)
    low = np.empty(n)

    open_price[0] = close[0] - rng.normal(0, 0.3)

    for i in range(1, n):
        open_price[i] = close[i-1]

    for i in range(n):

        upper = rng.uniform(0.1, 0.9)
        lower = rng.uniform(0.1, 0.9)

        high[i] = (
            max(open_price[i], close[i]) + upper
        )

        low[i] = (
            min(open_price[i], close[i]) - lower
        )

    df = pd.DataFrame({
        "Open": open_price,
        "High": high,
        "Low": low,
        "Close": close
    })

    return df, style


# =====================================
# 山谷検出
# =====================================

def find_extremes(values, window=3):

    peaks = []
    valleys = []

    for i in range(window, len(values)-window):

        section = values[
            i-window:i+window+1
        ]

        if values[i] == np.max(section):
            peaks.append(i)

        if values[i] == np.min(section):
            valleys.append(i)

    return peaks, valleys


# =====================================
# ローソク足特徴
# =====================================

def candle_features(df):

    result = []

    for i, row in df.iterrows():

        body = abs(
            row["Close"] - row["Open"]
        )

        upper = (
            row["High"] -
            max(row["Open"], row["Close"])
        )

        lower = (
            min(row["Open"], row["Close"]) -
            row["Low"]
        )

        total = row["High"] - row["Low"]

        if row["Close"] > row["Open"]:
            direction = "陽線"
        elif row["Close"] < row["Open"]:
            direction = "陰線"
        else:
            direction = "同値"

        if total > 0:
            upper_ratio = upper / total
            lower_ratio = lower / total
            body_ratio = body / total
        else:
            upper_ratio = 0
            lower_ratio = 0
            body_ratio = 0

        result.append({
            "番号": i + 1,
            "方向": direction,
            "実体": body,
            "上ヒゲ": upper,
            "下ヒゲ": lower,
            "上ヒゲ比率": upper_ratio,
            "下ヒゲ比率": lower_ratio,
            "実体比率": body_ratio
        })

    return pd.DataFrame(result)


# =====================================
# 連続本数
# =====================================

def count_streaks(df):

    directions = np.where(
        df["Close"] > df["Open"],
        "陽線",
        np.where(
            df["Close"] < df["Open"],
            "陰線",
            "同値"
        )
    )

    max_up = 0
    max_down = 0
    current = 0
    previous = None

    for direction in directions:

        if direction == previous:
            current += 1
        else:
            current = 1
            previous = direction

        if direction == "陽線":
            max_up = max(max_up, current)

        elif direction == "陰線":
            max_down = max(max_down, current)

    return max_up, max_down


# =====================================
# ローソク足描画
# =====================================

def draw_candles(df, title):

    fig, ax = plt.subplots(figsize=(13, 5))

    for i, row in df.iterrows():

        o = row["Open"]
        h = row["High"]
        l = row["Low"]
        c = row["Close"]

        if c >= o:
            color = "#e74c3c"
        else:
            color = "#16a085"

        # ヒゲ
        ax.plot(
            [i, i],
            [l, h],
            color=color,
            linewidth=1.2
        )

        # 実体
        bottom = min(o, c)
        height = max(abs(c-o), 0.025)

        rect = Rectangle(
            (i-0.3, bottom),
            0.6,
            height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.8
        )

        ax.add_patch(rect)

    # 山谷
    peaks, valleys = find_extremes(
        df["Close"].values,
        window=3
    )

    ax.scatter(
        peaks,
        df["High"].iloc[peaks],
        marker="^",
        color="#f39c12",
        s=65,
        label="山"
    )

    ax.scatter(
        valleys,
        df["Low"].iloc[valleys],
        marker="v",
        color="#3498db",
        s=65,
        label="谷"
    )

    ax.set_title(title)
    ax.grid(alpha=0.2)
    ax.legend()

    ax.set_xlim(-1, len(df))
    ax.set_xlabel("ローソク足番号")
    ax.set_ylabel("架空価格")

    st.pyplot(fig)
    plt.close(fig)

    return peaks, valleys


# =====================================
# チャート生成
# =====================================

seed = int(selected.split()[-1])

df, style = generate_data(
    seed,
    candle_count
)

features = candle_features(df)

peaks, valleys = find_extremes(
    df["Close"].values
)

# =====================================
# メイン表示
# =====================================

st.header("① ローソク足チャート")

st.write(
    f"サンプル：{selected} / 生成タイプ：{style}"
)

draw_candles(
    df,
    f"{selected} - Synthetic Candlestick Chart"
)

# =====================================
# 基本統計
# =====================================

st.header("② ローソク足の基本情報")

bullish = int(
    (df["Close"] > df["Open"]).sum()
)

bearish = int(
    (df["Close"] < df["Open"]).sum()
)

doji = candle_count - bullish - bearish

c1, c2, c3 = st.columns(3)

c1.metric("陽線", bullish)
c2.metric("陰線", bearish)
c3.metric("同値", doji)

# =====================================
# ヒゲ分析
# =====================================

st.header("③ ヒゲ・実体の分析")

long_upper = features[
    features["上ヒゲ比率"] >= 0.55
]

long_lower = features[
    features["下ヒゲ比率"] >= 0.55
]

small_body = features[
    features["実体比率"] <= 0.15
]

a, b, c = st.columns(3)

a.metric(
    "上ヒゲが長い足",
    len(long_upper)
)

b.metric(
    "下ヒゲが長い足",
    len(long_lower)
)

c.metric(
    "実体が小さい足",
    len(small_body)
)

st.write("上ヒゲが長いローソク足")
st.dataframe(
    long_upper[["番号", "方向", "上ヒゲ", "実体"]],
    use_container_width=True
)

st.write("下ヒゲが長いローソク足")
st.dataframe(
    long_lower[["番号", "方向", "下ヒゲ", "実体"]],
    use_container_width=True
)

# =====================================
# 山谷
# =====================================

st.header("④ 山と谷の位置")

c1, c2 = st.columns(2)

with c1:
    st.metric("山の数", len(peaks))
    st.write(
        [int(x+1) for x in peaks]
    )

with c2:
    st.metric("谷の数", len(valleys))
    st.write(
        [int(x+1) for x in valleys]
    )

# =====================================
# 方向の切り替わり
# =====================================

st.header("⑤ 値動きの方向の切り替わり")

close = df["Close"].values

changes = []

for i in range(3, len(close)-3):

    before = close[i] - close[i-3]
    after = close[i+3] - close[i]

    if before < 0 and after > 0:

        changes.append({
            "番号": i+1,
            "形状": "下降後に上昇へ変化"
        })

    elif before > 0 and after < 0:

        changes.append({
            "番号": i+1,
            "形状": "上昇後に下降へ変化"
        })

if changes:

    st.dataframe(
        pd.DataFrame(changes),
        use_container_width=True
    )

else:
    st.info("このチャートでは明確な切り替わり候補はありません。")

# =====================================
# 連続本数
# =====================================

st.header("⑥ 陽線・陰線の連続")

max_up, max_down = count_streaks(df)

c1, c2 = st.columns(2)

c1.metric(
    "陽線の最大連続",
    f"{max_up}本"
)

c2.metric(
    "陰線の最大連続",
    f"{max_down}本"
)

# =====================================
# 詳細データ
# =====================================

st.header("⑦ OHLCデータ")

display_df = df.copy()
display_df.index = np.arange(1, len(df)+1)
display_df.index.name = "番号"

st.dataframe(
    display_df.round(3),
    use_container_width=True
)

# =====================================
# CSV出力
# =====================================

csv = df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    "📥 OHLCデータをCSV保存",
    data=csv,
    file_name=f"{selected}_ohlc.csv",
    mime="text/csv"
)

st.divider()

st.caption(
    "Candle Pattern Lab | 架空データ専用の形状観察ツール"
)
