
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageFilter, ImageEnhance
from io import BytesIO
import cv2

st.set_page_config(
    page_title="Candle Image Lab Ver.8",
    page_icon="📊",
    layout="wide"
)

st.title("Candle Image Lab Ver.8")
st.caption("Synthetic chart generation and image-processing laboratory")

# =====================================
# 1. 架空データ生成
# =====================================

def generate_data(count, seed, volatility):
    rng = np.random.default_rng(seed)
    close = [100.0]

    for _ in range(count):
        close.append(
            max(1, close[-1] + rng.normal(0, volatility))
        )

    rows = []

    for i in range(1, len(close)):
        o = close[i - 1]
        c = close[i]

        wick = abs(rng.normal(0.5, 0.25)) + 0.1

        h = max(o, c) + wick * rng.uniform(0.4, 1.5)
        l = min(o, c) - wick * rng.uniform(0.4, 1.5)

        rows.append({
            "index": i,
            "open": o,
            "high": h,
            "low": l,
            "close": c
        })

    return pd.DataFrame(rows)


# =====================================
# 2. チャート画像生成
# =====================================

def create_chart(df, palette):
    fig, ax = plt.subplots(figsize=(14, 7))

    for _, r in df.iterrows():
        x = r["index"]
        o = r["open"]
        h = r["high"]
        l = r["low"]
        c = r["close"]

        if c > o:
            color = palette[0]
        elif c < o:
            color = palette[1]
        else:
            color = "#888888"

        ax.plot(
            [x, x], [l, h],
            color=color,
            linewidth=1.5
        )

        bottom = min(o, c)
        height = max(abs(c - o), 0.02)

        ax.add_patch(
            Rectangle(
                (x - 0.3, bottom),
                0.6,
                height,
                facecolor=color,
                edgecolor=color
            )
        )

    ax.set_title("Synthetic Candlestick Chart")
    ax.set_xlabel("Index")
    ax.set_ylabel("Synthetic Value")
    ax.grid(alpha=0.2)

    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=150,
        bbox_inches="tight"
    )
    buffer.seek(0)

    return fig, buffer


# =====================================
# 3. 一般的な画像処理
# =====================================

def process_image(image, threshold):
    rgb = np.array(image.convert("RGB"))

    gray = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2GRAY
    )

    # 明暗による輪郭抽出
    blurred = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    edges = cv2.Canny(
        blurred,
        threshold,
        threshold * 2
    )

    # 輪郭の取得
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    result = rgb.copy()
    records = []

    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)

        if area < 8:
            continue

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result,
            (x, y),
            (x + w, y + h),
            (255, 180, 0),
            2
        )

        records.append({
            "ID": i + 1,
            "X": x,
            "Y": y,
            "幅": w,
            "高さ": h,
            "面積": round(area, 1),
            "縦横比": round(h / max(w, 1), 2)
        })

    return (
        Image.fromarray(edges),
        Image.fromarray(result),
        pd.DataFrame(records)
    )


# =====================================
# 4. サイドバー
# =====================================

st.sidebar.header("デモ画像設定")

count = st.sidebar.slider(
    "生成するデータ数",
    30, 200, 80
)

seed = st.sidebar.number_input(
    "乱数シード",
    1, 999999, 42
)

volatility = st.sidebar.slider(
    "変動幅",
    0.1, 3.0, 1.0
)

palette_name = st.sidebar.selectbox(
    "チャート配色",
    ["赤・青", "赤・緑", "白・黒"]
)

palettes = {
    "赤・青": ("#E53935", "#1976D2"),
    "赤・緑": ("#16A34A", "#DC2626"),
    "白・黒": ("#FFFFFF", "#333333")
}

palette = palettes[palette_name]

# =====================================
# 5. 架空チャート生成
# =====================================

st.header("① 架空チャート画像の生成")

df = generate_data(
    count,
    int(seed),
    volatility
)

fig, buffer = create_chart(df, palette)

st.pyplot(fig)
plt.close(fig)

st.download_button(
    "PNG画像をダウンロード",
    data=buffer.getvalue(),
    file_name="synthetic_chart_ver8.png",
    mime="image/png"
)

csv_data = df.to_csv(
    index=False
).encode("utf-8-sig")

st.download_button(
    "架空データCSVをダウンロード",
    data=csv_data,
    file_name="synthetic_data_ver8.csv",
    mime="text/csv"
)

st.divider()

# =====================================
# 6. 画像アップロード
# =====================================

st.header("② 画像アップロード")

uploaded = st.file_uploader(
    "画像を選択してください",
    type=["png", "jpg", "jpeg"]
)

threshold = st.slider(
    "輪郭検出の感度",
    10, 150, 50
)

if uploaded is not None:

    image = Image.open(uploaded).convert("RGB")

    st.subheader("アップロード画像")
    st.image(
        image,
        use_container_width=True
    )

    # =================================
    # 7. 画像処理
    # =================================

    st.header("③ 画像処理")

    edges, overlay, records = process_image(
        image,
        threshold
    )

    col1, col2 = st.columns(2)

    with col1:
        st.write("輪郭検出")
        st.image(
            edges,
            use_container_width=True
        )

    with col2:
        st.write("検出位置")
        st.image(
            overlay,
            use_container_width=True
        )

    # =================================
    # 8. 結果表示
    # =================================

    st.header("④ 検出結果")

    a, b, c = st.columns(3)

    a.metric(
        "検出領域数",
        len(records)
    )

    if len(records) > 0:
        b.metric(
            "平均幅",
            round(records["幅"].mean(), 1)
        )

        c.metric(
            "平均高さ",
            round(records["高さ"].mean(), 1)
        )

        st.dataframe(
            records,
            use_container_width=True
        )

        st.download_button(
            "検出結果CSVを保存",
            records.to_csv(
                index=False
            ).encode("utf-8-sig"),
            "image_regions_ver8.csv",
            "text/csv"
        )

    else:
        st.warning(
            "検出領域がありません。感度を変更してください。"
        )

    # =================================
    # 9. 画像情報
    # =================================

    st.header("⑤ 画像情報")

    st.json({
        "ファイル名": uploaded.name,
        "画像幅": image.width,
        "画像高さ": image.height,
        "画像形式": uploaded.type,
        "検出領域数": len(records)
    })

else:
    st.info(
        "まず上で生成した架空チャート画像を"
        "ダウンロードし、ここにアップロードしてください。"
    )

st.divider()

st.caption(
    "本アプリは架空データによる画像処理学習用です。"
    "輪郭検出は一般的な画像領域の検出であり、"
    "ローソク足の正確な認識や相場予測を行うものではありません。"
)
