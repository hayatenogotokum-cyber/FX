
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import io
import zipfile
import hashlib

st.set_page_config(
    page_title="Image Pattern Finder Ver.15",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Image Pattern Finder Ver.15")
st.caption("画像ライブラリ・自動類似画像検索")

# ==================================
# データ保存
# ==================================

if "library" not in st.session_state:
    st.session_state.library = {}

if "last_query_hash" not in st.session_state:
    st.session_state.last_query_hash = None

# ==================================
# 画像処理
# ==================================

def load_image(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def get_hash(data):
    return hashlib.sha256(data).hexdigest()


def extract_features(image):
    image = ImageOps.grayscale(image)
    image = ImageOps.fit(image, (96, 96))

    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = arr - arr.mean()

    norm = np.linalg.norm(arr)

    if norm > 0:
        arr = arr / norm

    return arr.flatten()


def compare_images(image1, image2):
    a = extract_features(image1)
    b = extract_features(image2)

    distance = np.linalg.norm(a - b)

    score = 100 * np.exp(-distance * 1.2)

    return round(float(score), 2)


# ==================================
# ライブラリ登録
# ==================================

st.header("① 比較用画像ライブラリ")

files = st.file_uploader(
    "比較用画像を複数アップロード",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="library_upload"
)

if files:
    added = 0

    for file in files:
        data = file.getvalue()
        digest = get_hash(data)

        if digest not in st.session_state.library:
            try:
                image = load_image(data)

                st.session_state.library[digest] = {
                    "name": file.name,
                    "image": image,
                    "data": data
                }

                added += 1

            except Exception:
                st.warning(f"{file.name} を読み込めませんでした。")

    if added:
        st.success(f"{added}枚をライブラリに追加しました。")


library = st.session_state.library

st.write(f"登録画像数：{len(library)}枚")

# ==================================
# ライブラリ表示
# ==================================

if library:
    cols = st.columns(4)

    for i, (digest, item) in enumerate(library.items()):
        with cols[i % 4]:
            st.image(
                item["image"],
                caption=item["name"],
                use_container_width=True
            )

            if st.button(
                "削除",
                key=f"delete_{digest}"
            ):
                del st.session_state.library[digest]
                st.rerun()


# ==================================
# ZIP保存
# ==================================

st.divider()
st.header("② ライブラリ保存")

if library:
    buffer = io.BytesIO()

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for digest, item in library.items():
            name = item["name"].replace("/", "_")
            archive.writestr(
                f"images/{digest[:10]}_{name}",
                item["data"]
            )

    st.download_button(
        "📦 画像ライブラリを保存",
        data=buffer.getvalue(),
        file_name="image_library.zip",
        mime="application/zip"
    )


# ==================================
# 検索画像アップロード
# ==================================

st.divider()
st.header("③ 検索画像")

query_file = st.file_uploader(
    "比較したい画像をアップロード",
    type=["png", "jpg", "jpeg"],
    key="query_upload"
)

# ==================================
# アップロード直後に自動分析
# ==================================

if query_file is not None:

    query_data = query_file.getvalue()
    query_hash = get_hash(query_data)

    query_image = load_image(query_data)

    st.subheader("アップロード画像")

    st.image(
        query_image,
        width=450
    )

    if not library:

        st.warning(
            "先に比較用画像をライブラリへ登録してください。"
        )

    else:

        with st.spinner("画像を比較しています..."):

            results = []

            for digest, item in library.items():

                score = compare_images(
                    query_image,
                    item["image"]
                )

                results.append({
                    "name": item["name"],
                    "score": score,
                    "image": item["image"]
                })

            results.sort(
                key=lambda x: x["score"],
                reverse=True
            )

        st.session_state.last_query_hash = query_hash

        # ==================================
        # 結果表示
        # ==================================

        st.divider()
        st.header("④ 自動分析結果 TOP3")

        for rank, result in enumerate(
            results[:3],
            start=1
        ):

            st.subheader(
                f"{rank}位：{result['name']}"
            )

            st.metric(
                "画像の類似度",
                f"{result['score']}%"
            )

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    query_image,
                    caption="アップロード画像",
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
            "類似度は画像の画素特徴による参考値です。"
        )


# ==================================
# 管理
# ==================================

st.header("⑤ 管理")

if st.button("ライブラリをすべて削除"):
    st.session_state.library = {}
    st.session_state.last_query_hash = None
    st.rerun()

st.caption("Ver.15 | Automatic Image Comparison")
