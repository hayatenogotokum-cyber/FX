
import streamlit as st
import numpy as np
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
import io
import zipfile
import json
import hashlib

st.set_page_config(
    page_title="Pattern Finder Ver.17",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Pattern Finder Ver.17")
st.caption("サンプル内蔵・画像比較・続きのサンプル表示")

# =====================================
# SESSION
# =====================================

if "patterns" not in st.session_state:
    st.session_state.patterns = {}

if "custom_loaded" not in st.session_state:
    st.session_state.custom_loaded = False


# =====================================
# IMAGE GENERATION
# =====================================

def make_wave(seed, length=24):
    rng = np.random.default_rng(seed)

    x = np.linspace(0, 1, length)

    # 架空の波形を生成
    amplitude = rng.uniform(0.5, 2.0)
    frequency = rng.uniform(1.0, 3.5)
    phase = rng.uniform(0, 2 * np.pi)
    trend = rng.uniform(-0.5, 0.5)

    y = (
        amplitude * np.sin(
            frequency * np.pi * x + phase
        )
        + trend * x
        + rng.normal(0, 0.12, length)
    )

    return y


def make_continuation(seed):
    rng = np.random.default_rng(seed + 1000)

    x = np.linspace(0, 1, 24)

    amplitude = rng.uniform(0.5, 2.0)
    frequency = rng.uniform(1.0, 3.5)
    phase = rng.uniform(0, 2 * np.pi)
    trend = rng.uniform(-0.5, 0.5)

    y = (
        amplitude * np.sin(
            frequency * np.pi * x + phase
        )
        + trend * x
        + rng.normal(0, 0.12, 24)
    )

    return y


def draw_wave(values, title):
    fig, ax = plt.subplots(figsize=(7, 3))

    fig.patch.set_facecolor("#151515")
    ax.set_facecolor("#151515")

    ax.plot(
        values,
        linewidth=2.5,
        color="#32d6a0"
    )

    ax.set_title(
        title,
        color="white"
    )

    ax.tick_params(colors="white")
    ax.grid(alpha=0.2)

    for spine in ax.spines.values():
        spine.set_color("#666666")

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


# =====================================
# IMAGE COMPARISON
# =====================================

def load_image(data):
    return Image.open(io.BytesIO(data)).convert("RGB")


def get_features(image):
    image = ImageOps.grayscale(image)
    image = ImageOps.fit(image, (96, 96))

    arr = np.asarray(
        image,
        dtype=np.float32
    ) / 255.0

    arr = arr - arr.mean()

    norm = np.linalg.norm(arr)

    if norm > 0:
        arr = arr / norm

    return arr.flatten()


def compare_images(a, b):
    fa = get_features(a)
    fb = get_features(b)

    distance = np.linalg.norm(fa - fb)

    return round(
        float(100 * np.exp(-distance * 1.2)),
        2
    )


def get_id(name, before_data, after_data):
    raw = (
        name.encode("utf-8")
        + before_data
        + after_data
    )

    return hashlib.sha256(raw).hexdigest()


# =====================================
# BUILT-IN SAMPLE LIBRARY
# =====================================

def create_builtin_patterns():

    patterns = {}

    for i in range(20):

        before_values = make_wave(i)

        after_values = make_continuation(i)

        before_image = draw_wave(
            before_values,
            f"Synthetic Sample {i + 1}"
        )

        after_image = draw_wave(
            after_values,
            f"Continuation Sample {i + 1}"
        )

        before_data = (
            image_to_bytes(before_image)
        )

        after_data = (
            image_to_bytes(after_image)
        )

        pid = get_id(
            f"Sample {i + 1}",
            before_data,
            after_data
        )

        patterns[pid] = {
            "name": f"内蔵サンプル {i + 1:02d}",
            "before": before_image,
            "after": after_image,
            "before_data": before_data,
            "after_data": after_data,
            "builtin": True
        }

    return patterns


def image_to_bytes(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


# =====================================
# LOAD BUILT-IN PATTERNS
# =====================================

if "builtin_patterns" not in st.session_state:

    st.session_state.builtin_patterns = (
        create_builtin_patterns()
    )


if "custom_patterns" not in st.session_state:
    st.session_state.custom_patterns = {}


def all_patterns():
    result = {}

    result.update(
        st.session_state.builtin_patterns
    )

    result.update(
        st.session_state.custom_patterns
    )

    return result


# =====================================
# MAIN LIBRARY
# =====================================

patterns = all_patterns()

st.header("① 内蔵サンプル")

st.write(
    f"最初から {len(st.session_state.builtin_patterns)} 組を用意しています。"
)

with st.expander("内蔵サンプル一覧を見る"):

    cols = st.columns(4)

    for i, (pid, item) in enumerate(
        st.session_state.builtin_patterns.items()
    ):

        with cols[i % 4]:

            st.image(
                item["before"],
                caption=item["name"],
                use_container_width=True
            )


# =====================================
# CUSTOM REGISTRATION
# =====================================

st.divider()
st.header("② 自分の画像ペアを追加")

with st.form("custom_register"):

    name = st.text_input(
        "パターン名",
        placeholder="自分のサンプル01"
    )

    before_file = st.file_uploader(
        "元画像",
        type=["png", "jpg", "jpeg"],
        key="custom_before"
    )

    after_file = st.file_uploader(
        "続きの画像",
        type=["png", "jpg", "jpeg"],
        key="custom_after"
    )

    submit = st.form_submit_button(
        "画像ペアを追加"
    )

    if submit:

        if name.strip() and before_file and after_file:

            before_data = before_file.getvalue()
            after_data = after_file.getvalue()

            pid = get_id(
                name,
                before_data,
                after_data
            )

            st.session_state.custom_patterns[pid] = {
                "name": name.strip(),
                "before": load_image(before_data),
                "after": load_image(after_data),
                "before_data": before_data,
                "after_data": after_data,
                "builtin": False
            }

            st.success("画像ペアを追加しました。")

        else:
            st.warning(
                "名前・元画像・続きの画像を入力してください。"
            )


# =====================================
# CUSTOM LIST
# =====================================

st.divider()
st.header("③ 自分で登録した画像")

custom = st.session_state.custom_patterns

st.metric("追加画像ペア数", len(custom))

for pid, item in list(custom.items()):

    with st.expander(item["name"]):

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                item["before"],
                caption="元画像",
                use_container_width=True
            )

        with col2:
            st.image(
                item["after"],
                caption="続き",
                use_container_width=True
            )

        if st.button(
            "削除",
            key=f"remove_{pid}"
        ):
            del st.session_state.custom_patterns[pid]
            st.rerun()


# =====================================
# BACKUP
# =====================================

st.divider()
st.header("④ 自分の登録画像を保存")

if custom:

    buffer = io.BytesIO()
    manifest = []

    with zipfile.ZipFile(
        buffer,
        "w",
        zipfile.ZIP_DEFLATED
    ) as archive:

        for i, (pid, item) in enumerate(custom.items()):

            before_path = f"images/{i}_before.png"
            after_path = f"images/{i}_after.png"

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
        "📦 自分の画像ペアをZIP保存",
        data=buffer.getvalue(),
        file_name="custom_patterns.zip",
        mime="application/zip"
    )


# =====================================
# RESTORE
# =====================================

st.header("⑤ 保存した画像を復元")

restore_file = st.file_uploader(
    "以前保存したZIPを選択",
    type=["zip"],
    key="restore_file"
)

if restore_file is not None:

    if st.button("ZIPを復元"):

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

                    st.session_state.custom_patterns[pid] = {
                        "name": item["name"],
                        "before": load_image(before_data),
                        "after": load_image(after_data),
                        "before_data": before_data,
                        "after_data": after_data,
                        "builtin": False
                    }

                    count += 1

            st.success(f"{count}組を復元しました。")
            st.rerun()

        except Exception as e:
            st.error(f"復元エラー: {e}")


# =====================================
# SEARCH
# =====================================

st.divider()
st.header("⑥ 画像をアップロードして自動検索")

query_file = st.file_uploader(
    "検索画像をアップロード",
    type=["png", "jpg", "jpeg"],
    key="query_file"
)

if query_file is not None:

    query_data = query_file.getvalue()

    query_hash = hashlib.sha256(
        query_data
    ).hexdigest()

    query_image = load_image(query_data)

    st.image(
        query_image,
        caption="検索画像",
        width=450
    )

    with st.spinner("内蔵サンプルと比較中..."):

        results = []

        for pid, item in patterns.items():

            score = compare_images(
                query_image,
                item["before"]
            )

            results.append({
                "name": item["name"],
                "score": score,
                "before": item["before"],
                "after": item["after"]
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

    st.success("比較が完了しました。")

    # =================================
    # TOP 3
    # =================================

    st.header("⑦ 類似パターン TOP3")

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
                caption="似ている登録画像",
                use_container_width=True
            )

        st.markdown("### 登録されている続き")

        st.image(
            result["after"],
            caption="続きのサンプル画像",
            use_container_width=True
        )

        st.divider()


# =====================================
# FOOTER
# =====================================

st.caption(
    "Ver.17 | Built-in Pattern Library"
)
