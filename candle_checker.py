
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from io import BytesIO
import random

st.set_page_config(
    page_title="Pattern AI Ver.10",
    page_icon="📊",
    layout="wide"
)

st.title("Pattern AI Ver.10")
st.caption("Synthetic Candlestick Pattern Classification Lab")

# ==========================================
# 1. パターンの定義
# ==========================================

PATTERNS = {
    "Three Black Crows": [
        (0.90, 0.70, 0.05, 0.05),
        (0.72, 0.48, 0.05, 0.05),
        (0.50, 0.25, 0.05, 0.05)
    ],
    "Bullish Harami": [
        (0.85, 0.35, 0.05, 0.05),
        (0.52, 0.65, 0.03, 0.03)
    ],
    "Piercing Line": [
        (0.85, 0.40, 0.04, 0.04),
        (0.32, 0.72, 0.04, 0.04)
    ],
    "Hammer": [
        (0.48, 0.52, 0.06, 0.40)
    ],
    "Morning Star": [
        (0.85, 0.35, 0.04, 0.04),
        (0.36, 0.34, 0.03, 0.03),
        (0.40, 0.78, 0.04, 0.04)
    ],
    "Gravestone Doji": [
        (0.50, 0.50, 0.40, 0.03)
    ],
    "Three Inside Up": [
        (0.88, 0.35, 0.04, 0.04),
        (0.55, 0.68, 0.03, 0.03),
        (0.65, 0.90, 0.04, 0.04)
    ],
    "Bearish Harami": [
        (0.30, 0.85, 0.05, 0.05),
        (0.65, 0.55, 0.03, 0.03)
    ],
    "Dark Cloud Cover": [
        (0.30, 0.85, 0.04, 0.04),
        (0.90, 0.45, 0.04, 0.04)
    ],
    "Bullish Kicker": [
        (0.85, 0.35, 0.04, 0.04),
        (0.25, 0.85, 0.04, 0.04)
    ]
}

# ==========================================
# 2. 架空ローソク足データを生成
# ==========================================

def make_sample(pattern, seed=None, noise=0.025):

    rng = np.random.default_rng(seed)

    template = PATTERNS[pattern]
    candles = []

    for o, c, upper, lower in template:

        o += rng.normal(0, noise)
        c += rng.normal(0, noise)

        upper = max(0.015, upper + rng.normal(0, noise / 2))
        lower = max(0.015, lower + rng.normal(0, noise / 2))

        high = max(o, c) + upper
        low = min(o, c) - lower

        candles.append({
            "open": o,
            "close": c,
            "high": high,
            "low": low
        })

    return pd.DataFrame(candles)


# ==========================================
# 3. 特徴量を作る
# ==========================================

def extract_features(df):

    values = df[
        ["open", "high", "low", "close"]
    ].to_numpy(dtype=float)

    minimum = values.min()
    maximum = values.max()

    scale = maximum - minimum

    if scale < 1e-8:
        scale = 1.0

    values = (values - minimum) / scale

    # 最大3本にそろえる
    padded = np.zeros((3, 4))

    for i in range(min(3, len(values))):
        padded[i] = values[i]

    return padded.flatten()


# ==========================================
# 4. 類似度
# ==========================================

def calculate_similarity(a, b):

    distance = np.linalg.norm(a - b)

    # 距離を0～100の比較スコアに変換
    score = 100 * np.exp(-distance * 1.5)

    return float(np.clip(score, 0, 100))


# ==========================================
# 5. チャート描画
# ==========================================

def draw_chart(df, title):

    fig, ax = plt.subplots(figsize=(7, 3.5))

    for i, row in df.iterrows():

        o = row["open"]
        c = row["close"]
        h = row["high"]
        l = row["low"]

        color = "#16A34A" if c >= o else "#DC2626"

        ax.plot(
            [i, i],
            [l, h],
            color=color,
            linewidth=2
        )

        body_height = max(abs(c - o), 0.012)

        rect = Rectangle(
            (i - 0.22, min(o, c)),
            0.44,
            body_height,
            facecolor=color,
            edgecolor=color
        )

        ax.add_patch(rect)

    ax.set_title(title)
    ax.set_xticks(range(len(df)))
    ax.set_xlabel("Synthetic candle sequence")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    return fig


def image_bytes(fig):

    buffer = BytesIO()

    fig.savefig(
        buffer,
        format="png",
        dpi=120,
        bbox_inches="tight"
    )

    buffer.seek(0)

    return buffer.getvalue()


# ==========================================
# 6. お手本データベース
# ==========================================

@st.cache_data
def build_database():

    database = []

    for pattern_index, pattern in enumerate(PATTERNS):

        for sample_number in range(5):

            df = make_sample(
                pattern,
                seed=pattern_index * 100 + sample_number,
                noise=0.012
            )

            database.append({
                "pattern": pattern,
                "sample": sample_number + 1,
                "features": extract_features(df),
                "data": df
            })

    return database


database = build_database()

# ==========================================
# 7. パターン一覧
# ==========================================

st.header("① 登録済みパターン")

st.write(
    f"登録パターン数：{len(PATTERNS)}種類"
)

st.write(
    f"お手本データ数：{len(database)}件"
)

with st.expander("登録パターン一覧を見る"):

    for pattern in PATTERNS:

        st.write("・" + pattern)


# ==========================================
# 8. 架空の新規データを作成
# ==========================================

st.divider()

st.header("② 新しい架空データ")

pattern_names = list(PATTERNS.keys())

selected = st.selectbox(
    "テスト用データの種類（検証用）",
    pattern_names
)

noise_level = st.slider(
    "形状のばらつき",
    min_value=0.0,
    max_value=0.12,
    value=0.04,
    step=0.01
)

seed = st.number_input(
    "データ番号",
    min_value=1,
    max_value=999999,
    value=123
)

if st.button("新しい架空データを生成して分類", type="primary"):

    query = make_sample(
        selected,
        seed=int(seed),
        noise=noise_level
    )

    query_feature = extract_features(query)

    fig = draw_chart(
        query,
        "New Synthetic Sample"
    )

    st.subheader("入力された架空パターン")

    st.pyplot(fig)

    plt.close(fig)

    # ======================================
    # 9. データベースとの比較
    # ======================================

    results = []

    for item in database:

        score = calculate_similarity(
            query_feature,
            item["features"]
        )

        results.append({
            "pattern": item["pattern"],
            "sample": item["sample"],
            "similarity": score,
            "data": item["data"]
        })

    results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    # パターンごとに最高スコアを抽出
    best_by_pattern = {}

    for item in results:

        name = item["pattern"]

        if name not in best_by_pattern:
            best_by_pattern[name] = item

    ranking = sorted(
        best_by_pattern.values(),
        key=lambda x: x["similarity"],
        reverse=True
    )

    # ======================================
    # 10. 結果表示
    # ======================================

    st.divider()
    st.header("③ 分類結果")

    best = ranking[0]

    st.metric(
        "最も近いパターン",
        best["pattern"],
        f"{best['similarity']:.2f}%"
    )

    st.write(
        "以下は架空データ同士の形状比較結果です。"
    )

    # ======================================
    # 11. お手本画像との比較
    # ======================================

    st.subheader("入力画像と最も近いお手本")

    col1, col2 = st.columns(2)

    with col1:

        fig1 = draw_chart(
            query,
            "Input Pattern"
        )

        st.pyplot(fig1)
        plt.close(fig1)

    with col2:

        fig2 = draw_chart(
            best["data"],
            best["pattern"]
        )

        st.pyplot(fig2)
        plt.close(fig2)

    # ======================================
    # 12. 上位3候補
    # ======================================

    st.divider()

    st.subheader("類似パターン TOP 3")

    for i, item in enumerate(ranking[:3]):

        st.write(
            f"### {i + 1}位：{item['pattern']}"
        )

        st.progress(
            int(item["similarity"])
        )

        st.write(
            f"比較スコア：{item['similarity']:.2f}%"
        )

        fig = draw_chart(
            item["data"],
            item["pattern"]
        )

        st.pyplot(fig)
        plt.close(fig)

    # ======================================
    # 13. ランキング表
    # ======================================

    st.divider()

    st.subheader("全パターン比較")

    ranking_df = pd.DataFrame([
        {
            "順位": i + 1,
            "パターン名": item["pattern"],
            "類似度スコア": round(
                item["similarity"], 2
            )
        }
        for i, item in enumerate(ranking)
    ])

    st.dataframe(
        ranking_df,
        use_container_width=True
    )

    st.download_button(
        "比較結果CSVを保存",
        ranking_df.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "pattern_results_ver10.csv",
        "text/csv"
    )

    st.success(
        "架空データの分類が完了しました。"
    )

else:

    st.info(
        "上のボタンを押すと、新しい架空データを生成して"
        "登録済みのお手本と比較します。"
    )


# ==========================================
# 14. 説明
# ==========================================

st.divider()

st.caption(
    "このアプリは架空ローソク足の分類学習用です。"
    "類似度スコアは予測確率や認識精度ではありません。"
)
