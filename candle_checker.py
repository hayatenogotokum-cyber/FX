
import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd
import io
import hashlib

st.set_page_config(
    page_title="Image Pattern Viewer",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ Image Pattern Viewer")
st.caption("自分でアップロードした画像の表示・管理ツール")

if "images" not in st.session_state:
    st.session_state.images = {}

st.header("① 画像をアップロード")

uploaded = st.file_uploader(
    "画像を選択してください",
    type=["png", "jpg", "jpeg"],
    accept_multiple_files=True
)

if uploaded:
    for file in uploaded:
        data = file.getvalue()
        image_id = hashlib.sha256(data).hexdigest()

        if image_id not in st.session_state.images:
            st.session_state.images[image_id] = {
                "name": file.name,
                "data": data
            }

    st.success("画像を読み込みました。")

st.divider()

st.header("② 登録画像一覧")

images = st.session_state.images

st.metric("登録画像数", len(images))

for image_id, item in list(images.items()):

    with st.expander(item["name"]):

        image = Image.open(
            io.BytesIO(item["data"])
        ).convert("RGB")

        st.image(
            image,
            caption=item["name"],
            use_container_width=True
        )

        width, height = image.size

        st.write(f"画像サイズ：{width} × {height}")

        if st.button(
            "この画像を削除",
            key=f"delete_{image_id}"
        ):
            del st.session_state.images[image_id]
            st.rerun()

st.divider()

st.header("③ 画像を個別に確認")

if images:

    selected_id = st.selectbox(
        "確認する画像",
        list(images.keys()),
        format_func=lambda x: images[x]["name"]
    )

    item = images[selected_id]

    image = Image.open(
        io.BytesIO(item["data"])
    ).convert("RGB")

    st.image(
        image,
        caption=item["name"],
        use_container_width=True
    )

    arr = np.asarray(image)

    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    c1, c2, c3 = st.columns(3)

    c1.metric("横幅", image.width)
    c2.metric("高さ", image.height)
    c3.metric("画素数", f"{image.width * image.height:,}")

    st.subheader("画像の基本情報")

    st.write({
        "形式": image.format,
        "色モード": image.mode,
        "サイズ": f"{image.width} × {image.height}"
    })

    st.subheader("色の構成")

    color_data = pd.DataFrame({
        "色": ["赤", "緑", "青"],
        "平均値": [
            round(float(r.mean()), 2),
            round(float(g.mean()), 2),
            round(float(b.mean()), 2)
        ]
    })

    st.dataframe(
        color_data,
        use_container_width=True
    )

    st.download_button(
        "画像をダウンロード",
        data=item["data"],
        file_name=item["name"],
        mime="image/png"
    )

else:
    st.info("まず画像をアップロードしてください。")

st.divider()

st.header("④ 登録画像をまとめて保存")

if images:

    buffer = io.BytesIO()

    import zipfile

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for image_id, item in images.items():
            archive.writestr(
                item["name"],
                item["data"]
            )

    st.download_button(
        "📦 全画像をZIP保存",
        data=buffer.getvalue(),
        file_name="my_images.zip",
        mime="application/zip"
    )

st.caption("Image Pattern Viewer Ver.1")
