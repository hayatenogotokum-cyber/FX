
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import io

st.set_page_config(
    page_title="Image Pattern Finder Ver.13",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Image Pattern Finder Ver.13")
st.write("自分で用意した架空・抽象パターン画像を比較する学習アプリ")

st.info(
    "金融チャートや実際の市場データの分析には使用しない、"
    "一般的な画像の類似検索ツールです。"
)

# -------------------------
# 画像を特徴量に変換
# -------------------------

def prepare_image(file):
    img = Image.open(file).convert("RGB")
    return img

def extract_features(img):
    img = ImageOps.grayscale(img)
    img = img.resize((96, 96))
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # 明るさの違いを軽減
    arr = arr - arr.mean()

    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm

    return arr.flatten()

def compare_images(img1, img2):
    a = extract_features(img1)
    b = extract_features(img2)

    distance = np.linalg.norm(a - b)

    score = 100 * np.exp(-distance * 1.2)
    return round(float(score), 2)

# -------------------------
# セッション内の画像保存
# -------------------------

if "reference_images" not in st.session_state:
    st.session_state.reference_images = {}

# -------------------------
# 画像登録
# -------------------------

st.header("① 比較用の画像を登録")

reference_files = st.file_uploader(
    "比較したい画像を複数選択",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="reference_upload"
)

if reference_files:
    for file in reference_files:
        try:
            img = prepare_image(file)
            st.session_state.reference_images[file.name] = img
        except Exception:
            st.warning(f"{file.name} は読み込めませんでした。")

st.write(
    f"登録画像数：{len(st.session_state.reference_images)} 枚"
)

if st.button("登録画像をすべて削除"):
    st.session_state.reference_images = {}
    st.rerun()

# -------------------------
# 登録画像一覧
# -------------------------

st.header("② 登録した画像一覧")

if st.session_state.reference_images:
    names = list(st.session_state.reference_images.keys())

    cols = st.columns(4)

    for i, name in enumerate(names):
        with cols[i % 4]:
            st.image(
                st.session_state.reference_images[name],
                caption=name,
                use_container_width=True
            )
else:
    st.caption("まだ画像が登録されていません。")

# -------------------------
# 検索する画像
# -------------------------

st.divider()
st.header("③ 検索する画像をアップロード")

query_file = st.file_uploader(
    "比較元の画像を選択",
    type=["png", "jpg", "jpeg"],
    key="query_upload"
)

if query_file is not None:
    query_image = prepare_image(query_file)

    st.image(
        query_image,
        caption="検索する画像",
        width=400
    )

    if not st.session_state.reference_images:
        st.warning("先に比較用の画像を登録してください。")

    else:
        if st.button("🔍 類似画像を検索", type="primary"):

            results = []

            for name, ref_image in (
                st.session_state.reference_images.items()
            ):
                score = compare_images(
                    query_image,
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

            st.session_state.search_results = results

# -------------------------
# 結果表示
# -------------------------

if "search_results" in st.session_state:
    results = st.session_state.search_results

    st.divider()
    st.header("④ 類似画像検索結果 TOP3")

    for rank, result in enumerate(results[:3], 1):

        st.subheader(
            f"{rank}位：{result['name']}"
        )

        st.metric(
            "画像の類似度（参考値）",
            f"{result['score']}%"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                query_image,
                caption="検索元画像",
                use_container_width=True
            )

        with col2:
            st.image(
                result["image"],
                caption="比較対象画像",
                use_container_width=True
            )

        st.divider()

    st.caption(
        "類似度は画素の特徴を比較した参考値です。"
        "画像の意味や内容を理解しているわけではありません。"
    )

st.caption("Ver.13 | General Image Similarity Finder")
