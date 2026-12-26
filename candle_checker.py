
import streamlit as st
import numpy as np
from PIL import Image, ImageOps, ImageDraw
import io
import zipfile
import json
import hashlib

st.set_page_config(
    page_title="Pattern Finder Ver.16",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Pattern Finder Ver.16")
st.caption("画像ペア登録・類似画像検索・続きのサンプル表示")

# =====================================
# SESSION
# =====================================

if "patterns" not in st.session_state:
    st.session_state.patterns = {}

# =====================================
# IMAGE FUNCTIONS
# =====================================

def load_image(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def get_hash(data):
    return hashlib.sha256(data).hexdigest()


def features(image):
    gray = ImageOps.grayscale(image)
    gray = ImageOps.fit(gray, (96, 96))
    arr = np.asarray(gray, dtype=np.float32) / 255.0

    arr = arr - arr.mean()

    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm

    return arr.flatten()


def compare_images(a, b):
    fa = features(a)
    fb = features(b)

    distance = np.linalg.norm(fa - fb)

    return round(
        float(100 * np.exp(-distance * 1.2)),
        2
    )


def image_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def make_pair_id(name, before_data, after_data):
    raw = (
        name.encode("utf-8")
        + before_data
        + after_data
    )
    return hashlib.sha256(raw).hexdigest()


# =====================================
# FEATURE EXPLANATION
# =====================================

def describe_shape(image):
    gray = ImageOps.grayscale(image)
    gray = ImageOps.fit(gray, (120, 80))
    arr = np.asarray(gray, dtype=np.float32)

    # 画像を明暗の2値に近づける
    threshold = np.percentile(arr, 55)
    mask = arr < threshold

    # 横方向の明暗分布
    profile = mask.mean(axis=0)

    # 画像を左右4分割
    parts = np.array_split(profile, 4)

    values = [
        round(float(p.mean()), 3)
        for p in parts
    ]

    return values


def compare_shape_parts(a, b):
    fa = np.array(describe_shape(a))
    fb = np.array(describe_shape(b))

    differences = np.abs(fa - fb)

    labels = [
        "左側",
        "中央左",
        "中央右",
        "右側"
    ]

    result = []

    for label, diff in zip(labels, differences):
        result.append({
            "label": label,
            "difference": round(float(diff), 3)
        })

    return sorted(
        result,
        key=lambda x: x["difference"]
    )


# =====================================
# ZIP RESTORE
# =====================================

st.header("① 保存したライブラリを復元")

restore_file = st.file_uploader(
    "以前保存したZIPを選択",
    type=["zip"],
    key="restore"
)

if restore_file is not None:

    if st.button("ライブラリを復元"):

        try:
            count = 0

            with zipfile.ZipFile(restore_file) as archive:

                manifest = json.loads(
                    archive.read("patterns.json")
                )

                for item in manifest:

                    before_data = archive.read(
                        item["before_file"]
                    )

                    after_data = archive.read(
                        item["after_file"]
                    )

                    pid = item["id"]

                    st.session_state.patterns[pid] = {
                        "name": item["name"],
                        "before_data": before_data,
                        "after_data": after_data,
                        "before": load_image(before_data),
                        "after": load_image(after_data)
                    }

                    count += 1

            st.success(f"{count}件を復元しました。")
            st.rerun()

        except Exception as e:
            st.error(f"復元に失敗しました: {e}")


# =====================================
# REGISTER PAIRS
# =====================================

st.divider()
st.header("② パターンを登録")

st.write(
    "元の画像と、その後の画像をセットで登録します。"
)

with st.form("register_form"):

    pattern_name = st.text_input(
        "パターン名",
        placeholder="例：サンプルパターン01"
    )

    before_file = st.file_uploader(
        "元の画像",
        type=["png", "jpg", "jpeg"],
        key="before"
    )

    after_file = st.file_uploader(
        "その後の画像",
        type=["png", "jpg", "jpeg"],
        key="after"
    )

    submitted = st.form_submit_button(
        "パターンを登録"
    )

    if submitted:

        if (
            pattern_name.strip()
            and before_file is not None
            and after_file is not None
        ):

            before_data = before_file.getvalue()
            after_data = after_file.getvalue()

            pid = make_pair_id(
                pattern_name,
                before_data,
                after_data
            )

            st.session_state.patterns[pid] = {
                "name": pattern_name.strip(),
                "before_data": before_data,
                "after_data": after_data,
                "before": load_image(before_data),
                "after": load_image(after_data)
            }

            st.success("パターンを登録しました。")

        else:
            st.warning(
                "名前・元画像・続きの画像をすべて入力してください。"
            )


# =====================================
# LIBRARY
# =====================================

patterns = st.session_state.patterns

st.divider()
st.header("③ 登録済みパターン")

st.metric("登録パターン数", len(patterns))

if patterns:

    for pid, item in list(patterns.items()):

        with st.expander(item["name"]):

            col1, col2 = st.columns(2)

            with col1:
                st.image(
                    item["before"],
                    caption="元の画像",
                    use_container_width=True
                )

            with col2:
                st.image(
                    item["after"],
                    caption="その後の画像",
                    use_container_width=True
                )

            if st.button(
                "このパターンを削除",
                key=f"delete_{pid}"
            ):
                del st.session_state.patterns[pid]
                st.rerun()


# =====================================
# BACKUP
# =====================================

st.divider()
st.header("④ ライブラリを保存")

if patterns:

    buffer = io.BytesIO()

    manifest = []

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for index, (pid, item) in enumerate(
            patterns.items()
        ):

            before_path = f"images/{index}_before.png"
            after_path = f"images/{index}_after.png"

            archive.writestr(
                before_path,
                item["before_data"]
            )

            archive.writestr(
                after_path,
                item["after_data"]
            )

            manifest.append({
                "id": pid,
                "name": item["name"],
                "before_file": before_path,
                "after_file": after_path
            })

        archive.writestr(
            "patterns.json",
            json.dumps(
                manifest,
                ensure_ascii=False,
                indent=2
            )
        )

    st.download_button(
        "📦 全パターンをZIP保存",
        data=buffer.getvalue(),
        file_name="pattern_library.zip",
        mime="application/zip"
    )


# =====================================
# SEARCH
# =====================================

st.divider()
st.header("⑤ 画像を検索")

query_file = st.file_uploader(
    "検索する画像をアップロード",
    type=["png", "jpg", "jpeg"],
    key="query"
)

if query_file is not None:

    query_data = query_file.getvalue()
    query_image = load_image(query_data)

    st.image(
        query_image,
        caption="検索画像",
        width=450
    )

    if patterns:

        with st.spinner("類似画像を比較しています..."):

            results = []

            for pid, item in patterns.items():

                score = compare_images(
                    query_image,
                    item["before"]
                )

                results.append({
                    "id": pid,
                    "name": item["name"],
                    "score": score,
                    "before": item["before"],
                    "after": item["after"]
                })

            results.sort(
                key=lambda x: x["score"],
                reverse=True
            )

        # =================================
        # RESULTS
        # =================================

        st.divider()
        st.header("⑥ 類似パターン TOP3")

        for rank, result in enumerate(
            results[:3],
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
                    caption="検索画像",
                    use_container_width=True
                )

            with col2:
                st.image(
                    result["before"],
                    caption="登録された元画像",
                    use_container_width=True
                )

            st.markdown("#### このパターンに登録された続き")

            st.image(
                result["after"],
                caption="登録された続きのサンプル",
                use_container_width=True
            )

            # 形状の比較
            st.markdown("#### 画像の特徴比較")

            differences = compare_shape_parts(
                query_image,
                result["before"]
            )

            for part in differences:
                st.write(
                    f"・{part['label']}："
                    f"画像特徴の差 {part['difference']}"
                )

            st.divider()

        st.caption(
            "表示された続きは登録済みサンプルです。"
            "検索画像の実際の将来を予測したものではありません。"
        )

    else:

        st.warning(
            "先に元画像と続きの画像をセットで登録してください。"
        )


# =====================================
# CLEAR
# =====================================

st.divider()
st.header("⑦ 管理")

if st.button("ライブラリをすべて削除"):

    st.session_state.patterns = {}
    st.rerun()

st.caption("Ver.16 | Pattern Pair Finder")
