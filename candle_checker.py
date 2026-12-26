
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image
from io import BytesIO
import cv2

st.set_page_config(
    page_title="Image Pattern Lab Ver.9",
    page_icon="📊",
    layout="wide"
)

st.title("Image Pattern Lab Ver.9")
st.caption("Synthetic image pattern similarity laboratory")

# =====================================
# 1. 架空チャート生成
# =====================================

def generate_chart(pattern, seed=42, count=40):
    rng = np.random.default_rng(seed)

    x = np.arange(count)

    if pattern == "山型":
        values = 100 + 10 * np.sin(
            np.linspace(0, np.pi, count)
        )

    elif pattern == "谷型":
        values = 100 - 10 * np.sin(
            np.linspace(0, np.pi, count)
        )

    elif pattern == "横ばい":
        values = np.ones(count) * 100

    elif pattern == "波型":
        values = 100 + 5 * np.sin(
            np.linspace(0, 4 * np.pi, count)
        )

    elif pattern == "右肩上がり":
        values = np.linspace(90, 110, count)

    else:
        values = np.linspace(110, 90, count)

    values = values + rng.normal(0, 0.7, count)

    fig, ax = plt.subplots(figsize=(10, 4))

    for i in range(count):
        o = values[i] + rng.normal(0, 0.5)
        c = values[i] + rng.normal(0, 0.5)
        h = max(o, c) + rng.uniform(0.2, 1.0)
        l = min(o, c) - rng.uniform(0.2, 1.0)

        color = "#16A34A" if c >= o else "#DC2626"

        ax.plot([i, i], [l, h], color=color)

        ax.add_patch(
            Rectangle(
                (i - 0.3, min(o, c)),
                0.6,
                max(abs(c - o), 0.05),
                color=color
            )
        )

    ax.grid(alpha=0.2)
    ax.set_title("Synthetic Pattern: " + pattern)
    fig.tight_layout()

    buffer = BytesIO()
    fig.savefig(
        buffer,
        format="png",
        dpi=120
    )
    buffer.seek(0)

    plt.close(fig)

    return Image.open(buffer).convert("RGB")


# =====================================
# 2. 画像特徴量
# =====================================

def image_features(image):
    image = image.convert("L")
    image = image.resize((128, 128))

    arr = np.array(image)

    edges = cv2.Canny(arr, 50, 150)

    histogram = cv2.calcHist(
        [arr],
        [0],
        None,
        [32],
        [0, 256]
    ).flatten()

    histogram = histogram / (
        np.linalg.norm(histogram) + 1e-8
    )

    edge_feature = cv2.resize(
        edges,
        (32, 32)
    ).flatten().astype(float)

    edge_feature /= (
        np.linalg.norm(edge_feature) + 1e-8
    )

    return np.concatenate([
        histogram,
        edge_feature
    ])


# =====================================
# 3. 類似度計算
# =====================================

def similarity(a, b):
    denominator = (
        np.linalg.norm(a) *
        np.linalg.norm(b)
    )

    if denominator == 0:
        return 0.0

    score = np.dot(a, b) / denominator

    return float(np.clip(score, 0, 1) * 100)


# =====================================
# 4. お手本パターン作成
# =====================================

st.header("① お手本パターン")

patterns = [
    "山型",
    "谷型",
    "横ばい",
    "波型",
    "右肩上がり",
    "右肩下がり"
]

reference_images = {}

cols = st.columns(3)

for i, name in enumerate(patterns):
    image = generate_chart(
        name,
        seed=100 + i
    )

    reference_images[name] = image

    with cols[i % 3]:
        st.image(
            image,
            caption=name,
            use_container_width=True
        )


# =====================================
# 5. 画像アップロード
# =====================================

st.divider()
st.header("② 画像アップロード")

uploaded = st.file_uploader(
    "比較したい架空画像を選択",
    type=["png", "jpg", "jpeg"]
)

if uploaded:

    target = Image.open(uploaded).convert("RGB")

    st.image(
        target,
        caption="比較対象画像",
        use_container_width=True
    )

    # =================================
    # 6. 比較
    # =================================

    st.header("③ 類似画像検索")

    target_feature = image_features(target)

    results = []

    for name, reference in reference_images.items():

        ref_feature = image_features(reference)

        score = similarity(
            target_feature,
            ref_feature
        )

        results.append({
            "pattern": name,
            "similarity": round(score, 2),
            "image": reference
        })

    results.sort(
        key=lambda x: x["similarity"],
        reverse=True
    )

    st.subheader("最も似ているパターン")

    best = results[0]

    left, right = st.columns(2)

    with left:
        st.image(
            target,
            caption="比較対象"
        )

    with right:
        st.image(
            best["image"],
            caption="最も類似したお手本：" + best["pattern"]
        )

    st.metric(
        "画像特徴量の類似度",
        f"{best['similarity']:.2f}%"
    )

    # =================================
    # 7. ランキング
    # =================================

    st.subheader("類似度ランキング")

    ranking = pd.DataFrame([
        {
            "順位": i + 1,
            "パターン": item["pattern"],
            "類似度": item["similarity"]
        }
        for i, item in enumerate(results)
    ])

    st.dataframe(
        ranking,
        use_container_width=True
    )

    st.bar_chart(
        ranking.set_index("パターン")["類似度"]
    )

    # =================================
    # 8. 上位画像
    # =================================

    st.subheader("上位パターン画像")

    top_cols = st.columns(3)

    for i, item in enumerate(results[:3]):

        with top_cols[i]:
            st.image(
                item["image"],
                caption=(
                    item["pattern"] +
                    " / " +
                    str(item["similarity"]) +
                    "%"
                ),
                use_container_width=True
            )

    # =================================
    # 9. CSV
    # =================================

    st.download_button(
        "比較結果CSVをダウンロード",
        ranking.to_csv(
            index=False
        ).encode("utf-8-sig"),
        "pattern_similarity_ver9.csv",
        "text/csv"
    )

else:
    st.info(
        "架空の画像をアップロードすると、"
        "お手本画像との類似度を比較できます。"
    )

st.caption(
    "架空データの画像比較学習用です。"
    "類似度は画像特徴量の比較値であり、"
    "予測確率や認識精度を表すものではありません。"
)
