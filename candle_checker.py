
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import io
import zipfile
import json
import hashlib

st.set_page_config(
    page_title="Pattern Image Library",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Pattern Image Library Ver.14")
st.caption("画像登録・管理・類似画像検索")

# =====================================
# セッションデータ
# =====================================

if "library" not in st.session_state:
    st.session_state.library = {}

if "results" not in st.session_state:
    st.session_state.results = []

# =====================================
# 画像処理
# =====================================

def load_image(data):
    image = Image.open(io.BytesIO(data)).convert("RGB")
    return image

def image_hash(data):
    return hashlib.sha256(data).hexdigest()

def extract_features(image):
    image = ImageOps.grayscale(image)
    image = ImageOps.fit(image, (96, 96))

    arr = np.asarray(image, dtype=np.float32) / 255.0

    # 明るさの違いを軽減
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

# =====================================
# ZIPからライブラリを復元
# =====================================

st.header("① ライブラリの復元")

restore_file = st.file_uploader(
    "以前保存したライブラリZIPを選択",
    type=["zip"],
    key="restore_zip"
)

if restore_file is not None:
    if st.button("ZIPから画像を復元"):
        try:
            restored = 0

            with zipfile.ZipFile(restore_file) as archive:
                for filename in archive.namelist():

                    if not filename.lower().endswith(
                        (".png", ".jpg", ".jpeg")
                    ):
                        continue

                    data = archive.read(filename)

                    try:
                        image = load_image(data)
                    except Exception:
                        continue

                    name = filename.split("/")[-1]
                    digest = image_hash(data)

                    st.session_state.library[digest] = {
                        "name": name,
                        "data": data,
                        "image": image
                    }

                    restored += 1

            st.success(f"{restored}枚を復元しました。")
            st.rerun()

        except Exception as e:
            st.error(f"ZIPを読み込めませんでした: {e}")

# =====================================
# 画像登録
# =====================================

st.divider()
st.header("② 画像を登録")

uploaded_files = st.file_uploader(
    "画像を複数選択",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True,
    key="image_upload"
)

if uploaded_files:
    if st.button("選択した画像をライブラリに追加"):

        added = 0
        duplicated = 0

        for file in uploaded_files:
            data = file.getvalue()
            digest = image_hash(data)

            if digest in st.session_state.library:
                duplicated += 1
                continue

            try:
                image = load_image(data)

                st.session_state.library[digest] = {
                    "name": file.name,
                    "data": data,
                    "image": image
                }

                added += 1

            except Exception:
                st.warning(f"{file.name} は読み込めませんでした。")

        st.success(
            f"{added}枚を追加、{duplicated}枚は登録済みでした。"
        )

# =====================================
# ライブラリ一覧
# =====================================

st.divider()
st.header("③ 登録画像一覧")

library = st.session_state.library

st.metric("登録画像数", len(library))

if library:

    entries = list(library.items())

    cols = st.columns(4)

    for i, (digest, item) in enumerate(entries):

        with cols[i % 4]:

            st.image(
                item["image"],
                use_container_width=True
            )

            st.caption(item["name"])

            if st.button(
                "この画像を削除",
                key=f"delete_{digest}"
            ):
                del st.session_state.library[digest]
                st.rerun()

else:
    st.info("まだ画像が登録されていません。")

# =====================================
# ライブラリのバックアップ
# =====================================

st.divider()
st.header("④ ライブラリを保存")

if library:

    zip_buffer = io.BytesIO()

    with zipfile.ZipFile(
        zip_buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        manifest = []

        for digest, item in library.items():

            safe_name = item["name"].replace("/", "_")
            archive_name = f"images/{safe_name}"

            archive.writestr(
                archive_name,
                item["data"]
            )

            manifest.append({
                "name": item["name"],
                "hash": digest
            })

        archive.writestr(
            "library.json",
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2
            )
        )

    st.download_button(
        "📦 ライブラリをZIPで保存",
        data=zip_buffer.getvalue(),
        file_name="pattern_library.zip",
        mime="application/zip"
    )

else:
    st.caption("画像を登録すると保存できます。")

# =====================================
# 類似画像検索
# =====================================

st.divider()
st.header("⑤ 類似画像を検索")

query_file = st.file_uploader(
    "検索する画像をアップロード",
    type=["png", "jpg", "jpeg"],
    key="query_image"
)

if query_file is not None:

    query_image = load_image(query_file.getvalue())

    st.image(
        query_image,
        caption="検索元画像",
        width=400
    )

    if not library:
        st.warning("先に比較用画像を登録してください。")

    elif st.button("🔍 類似画像を検索", type="primary"):

        results = []

        for digest, item in library.items():

            score = compare_images(
                query_image,
                item["image"]
            )

            results.append({
                "name": item["name"],
                "score": score,
                "image": item["image"],
                "hash": digest
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        st.session_state.results = results

        st.session_state.query_data = (
            query_file.getvalue()
        )

# =====================================
# 検索結果
# =====================================

if st.session_state.results:

    st.divider()
    st.header("⑥ 類似画像 TOP3")

    query_data = st.session_state.get(
        "query_data"
    )

    if query_data:

        query_image = load_image(query_data)

        for rank, result in enumerate(
            st.session_state.results[:3],
            start=1
        ):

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

# =====================================
# 全削除
# =====================================

st.header("⑦ ライブラリ管理")

if st.button("登録画像をすべて削除"):
    st.session_state.library = {}
    st.session_state.results = []
    st.rerun()

st.caption("Ver.14 | Image Library & Similarity Finder")
