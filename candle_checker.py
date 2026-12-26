
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io
import hashlib

st.set_page_config(
    page_title="Synthetic Pattern Finder Ver.12",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Synthetic Pattern Finder Ver.12")
st.caption("架空チャート画像の類似パターン検索・画像認識学習アプリ")

st.info(
    "このアプリは架空の学習用チャートだけを扱います。"
    "実際の金融市場の分析や売買判断には使用できません。"
)

# -----------------------------
# 架空パターン生成
# -----------------------------

PATTERNS = {
    "Pattern A": [10, 12, 11, 15, 14, 18, 17, 22, 20, 25],
    "Pattern B": [25, 22, 23, 19, 20, 16, 17, 12, 13, 9],
    "Pattern C": [10, 16, 20, 15, 11, 14, 19, 23, 18, 12],
    "Pattern D": [20, 15, 11, 14, 19, 23, 18, 13, 10, 15],
    "Pattern E": [10, 13, 11, 14, 12, 15, 13, 16, 14, 17],
    "Pattern F": [20, 17, 19, 15, 17, 13, 15, 11, 13, 9],
    "Pattern G": [10, 15, 20, 23, 25, 22, 18, 14, 11, 8],
    "Pattern H": [8, 12, 16, 20, 23, 21, 17, 13, 10, 8],
    "Pattern I": [10, 18, 12, 20, 14, 22, 16, 24, 18, 26],
    "Pattern J": [25, 17, 23, 15, 21, 13, 19, 11, 17, 9],
    "Pattern K": [10, 12, 16, 20, 17, 14, 12, 15, 19, 23],
    "Pattern L": [22, 18, 14, 11, 14, 17, 20, 17, 13, 10],
    "Pattern M": [10, 18, 22, 19, 15, 13, 16, 20, 23, 25],
    "Pattern N": [25, 21, 17, 14, 17, 20, 18, 14, 11, 8],
    "Pattern O": [10, 14, 18, 14, 10, 14, 18, 14, 10, 14],
    "Pattern P": [18, 14, 10, 14, 18, 14, 10, 14, 18, 14],
}

# -----------------------------
# 画像生成
# -----------------------------

def make_chart(values, seed=0):
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    fig.patch.set_facecolor("#101010")
    ax.set_facecolor("#101010")

    values = np.array(values, dtype=float)
    x = np.arange(len(values))

    for i, value in enumerate(values):
        previous = values[i - 1] if i > 0 else value - 1
        is_up = value >= previous

        color = "#00dc78" if is_up else "#ff4040"

        open_value = previous
        close_value = value

        high = max(open_value, close_value) + rng.uniform(0.5, 2)
        low = min(open_value, close_value) - rng.uniform(0.5, 2)

        ax.plot(
            [i, i],
            [low, high],
            color=color,
            linewidth=1.5
        )

        bottom = min(open_value, close_value)
        height = max(abs(close_value - open_value), 0.5)

        ax.bar(
            i,
            height,
            bottom=bottom,
            width=0.55,
            color=color
        )

    ax.set_xlim(-1, len(values))
    ax.set_ylim(min(values) - 5, max(values) + 5)
    ax.axis("off")

    fig.text(
        0.5, 0.03,
        "SYNTHETIC LEARNING SAMPLE",
        color="#aaaaaa",
        ha="center",
        fontsize=9
    )

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="png",
        facecolor=fig.get_facecolor(),
        bbox_inches="tight",
        dpi=100
    )
    plt.close(fig)
    buf.seek(0)

    return Image.open(buf).convert("RGB")


# -----------------------------
# 学習画像の識別
# -----------------------------

def make_token_image(image):
    """
    アプリ生成画像に識別用の小さな画素パターンを付ける。
    この印がある画像だけを比較対象にする。
    """
    image = image.copy().convert("RGB")
    pixels = np.array(image)

    token = [
        255, 0, 255, 0,
        255, 255, 0, 255,
        0, 255, 255, 0,
        255, 0, 0, 255
    ]

    h, w, _ = pixels.shape

    for i, value in enumerate(token):
        x = 3 + i
        y = 3
        pixels[y, x] = [value, 255 - value, 127]

    return Image.fromarray(pixels)


def has_valid_token(image):
    pixels = np.array(image.convert("RGB"))

    token = [
        255, 0, 255, 0,
        255, 255, 0, 255,
        0, 255, 255, 0,
        255, 0, 0, 255
    ]

    if pixels.shape[0] < 5 or pixels.shape[1] < 20:
        return False

    for i, value in enumerate(token):
        actual = pixels[3, 3 + i].astype(int)
        expected = np.array(
            [value, 255 - value, 127]
        )

        if np.max(np.abs(actual - expected)) > 5:
            return False

    return True


# -----------------------------
# 画像特徴の抽出
# -----------------------------

def extract_features(image):
    image = image.convert("L").resize((100, 70))
    arr = np.asarray(image, dtype=np.float32) / 255.0

    # 明るさの違いをある程度ならす
    arr = arr - np.mean(arr)

    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm

    return arr.flatten()


def similarity(image1, image2):
    a = extract_features(image1)
    b = extract_features(image2)

    distance = np.linalg.norm(a - b)

    score = 100 * np.exp(-distance * 1.5)

    return round(float(score), 2)


# -----------------------------
# 参考画像の作成
# -----------------------------

reference_images = {}

for i, (name, values) in enumerate(PATTERNS.items()):
    image = make_chart(values, seed=i)
    reference_images[name] = make_token_image(image)


# -----------------------------
# パターン一覧
# -----------------------------

st.header("① 架空パターン一覧")

names = list(reference_images.keys())

for row in range(0, len(names), 4):
    cols = st.columns(4)

    for col, name in zip(cols, names[row:row + 4]):
        with col:
            st.image(
                reference_images[name],
                caption=name,
                use_container_width=True
            )


# -----------------------------
# 画像ダウンロード
# -----------------------------

st.header("② 学習用画像をダウンロード")

selected_name = st.selectbox(
    "ダウンロードするパターン",
    names
)

download_buffer = io.BytesIO()
reference_images[selected_name].save(
    download_buffer,
    format="PNG"
)

st.download_button(
    "📥 このパターン画像をダウンロード",
    data=download_buffer.getvalue(),
    file_name=f"{selected_name}.png",
    mime="image/png"
)


# -----------------------------
# 画像アップロード
# -----------------------------

st.header("③ 画像をアップロードして比較")

uploaded_file = st.file_uploader(
    "このアプリでダウンロードしたPNG画像を選択",
    type=["png"]
)

if uploaded_file is not None:

    uploaded_image = Image.open(uploaded_file).convert("RGB")

    if not has_valid_token(uploaded_image):

        st.error(
            "この画像は比較できません。"
            "このアプリからダウンロードした"
            "学習用PNG画像を使用してください。"
        )

    else:

        st.subheader("アップロード画像")
        st.image(
            uploaded_image,
            caption="比較する画像",
            width=450
        )

        # -----------------------------
        # 類似度比較
        # -----------------------------

        results = []

        for name, ref_image in reference_images.items():

            score = similarity(
                uploaded_image,
                ref_image
            )

            results.append({
                "name": name,
                "score": score,
                "image": ref_image
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        st.header("④ 似ているパターン TOP3")

        for rank, result in enumerate(results[:3], 1):

            st.divider()

            st.subheader(
                f"第{rank}位：{result['name']}"
            )

            st.metric(
                "画像の類似度",
                f"{result['score']}%"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    uploaded_image,
                    caption="アップロード画像",
                    use_container_width=True
                )

            with col2:
                st.image(
                    result["image"],
                    caption="最も似ている参考画像",
                    use_container_width=True
                )

        st.caption(
            "類似度は画像の画素特徴に基づく参考値です。"
            "パターンの意味や将来の動きを示すものではありません。"
        )

st.divider()

st.caption(
    "Ver.12 | Synthetic Image Similarity Search"
)
