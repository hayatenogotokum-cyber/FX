
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import io

st.set_page_config(
    page_title="Wave Pattern Analyzer",
    page_icon="〰️",
    layout="wide"
)

st.title("〰️ Wave Pattern Analyzer")
st.caption("波形の山・谷・方向転換を分析する画像比較アプリ")

# ------------------------------------
# 波形データ生成
# ------------------------------------

def generate_wave(seed, n=100):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, n)

    style = seed % 6

    if style == 0:
        y = np.sin(x * 3 * np.pi)
    elif style == 1:
        y = np.sin(x * 5 * np.pi) * 0.6 + x
    elif style == 2:
        y = -np.abs(np.sin(x * 3 * np.pi)) + 0.5
    elif style == 3:
        y = np.cos(x * 3 * np.pi) * 0.7 - x
    elif style == 4:
        y = np.sin(x * 2 * np.pi) * 0.4 + np.sin(x * 6 * np.pi) * 0.2
    else:
        y = np.sin(x * 4 * np.pi) * 0.5 + 0.2 * np.cos(x * np.pi)

    y += rng.normal(0, 0.035, n)
    return x, y


# ------------------------------------
# 画像から波形を読み取る
# ------------------------------------

def extract_wave(image):
    image = image.convert("RGB")
    image = image.resize((300, 180))

    arr = np.asarray(image)
    r, g, b = arr[:,:,0], arr[:,:,1], arr[:,:,2]

    # 色付きの線を検出
    mask = (
        (g > r * 1.12) &
        (g > b * 0.85) &
        (g > 65)
    )

    values = []

    for col in range(arr.shape[1]):
        ys = np.where(mask[:, col])[0]

        if len(ys):
            values.append(
                float(np.median(ys))
            )
        else:
            values.append(np.nan)

    values = np.array(values)

    valid = np.isfinite(values)

    if valid.sum() < 15:
        return None

    indices = np.arange(len(values))
    values = np.interp(
        indices,
        indices[valid],
        values[valid]
    )

    values = -values
    values = values - values.mean()

    scale = values.std()

    if scale > 0:
        values = values / scale

    return values


# ------------------------------------
# 波形の特徴抽出
# ------------------------------------

def normalize_wave(y):
    y = np.asarray(y, dtype=float)

    y = np.interp(
        np.linspace(0, len(y)-1, 100),
        np.arange(len(y)),
        y
    )

    y = y - np.mean(y)

    std = np.std(y)

    if std > 0:
        y = y / std

    return y


def find_turning_points(y):
    peaks = []
    valleys = []

    for i in range(2, len(y)-2):

        if (
            y[i] > y[i-1]
            and y[i] > y[i+1]
            and y[i] >= y[i-2]
            and y[i] >= y[i+2]
        ):
            peaks.append(i)

        if (
            y[i] < y[i-1]
            and y[i] < y[i+1]
            and y[i] <= y[i-2]
            and y[i] <= y[i+2]
        ):
            valleys.append(i)

    return peaks, valleys


def classify_wave(y):
    y = normalize_wave(y)

    peaks, valleys = find_turning_points(y)

    first = np.mean(y[:15])
    last = np.mean(y[-15:])

    slope = last - first

    if slope > 0.35:
        direction = "上昇傾向"
    elif slope < -0.35:
        direction = "下降傾向"
    else:
        direction = "横ばい傾向"

    reversal = []

    for i in range(1, len(y)-1):
        before = y[i] - y[i-1]
        after = y[i+1] - y[i]

        if before < -0.08 and after > 0.08:
            reversal.append(("谷から上向き", i))

        elif before > 0.08 and after < -0.08:
            reversal.append(("山から下向き", i))

    return {
        "direction": direction,
        "peaks": peaks,
        "valleys": valleys,
        "reversals": reversal,
        "slope": slope
    }


# ------------------------------------
# 類似度
# ------------------------------------

def similarity(a, b):
    a = normalize_wave(a)
    b = normalize_wave(b)

    # 形状の相関
    corr = np.corrcoef(a, b)[0, 1]

    if not np.isfinite(corr):
        corr = 0

    return round(
        max(0, min(100, (corr + 1) * 50)),
        1
    )


# ------------------------------------
# グラフ表示
# ------------------------------------

def show_wave(y, title):
    y = normalize_wave(y)

    result = classify_wave(y)

    fig, ax = plt.subplots(figsize=(10, 3.5))

    ax.plot(
        y,
        linewidth=2.2,
        label="Wave"
    )

    if result["peaks"]:
        ax.scatter(
            result["peaks"],
            y[result["peaks"]],
            marker="^",
            s=70,
            label="山"
        )

    if result["valleys"]:
        ax.scatter(
            result["valleys"],
            y[result["valleys"]],
            marker="v",
            s=70,
            label="谷"
        )

    for name, position in result["reversals"]:
        ax.axvline(
            position,
            linestyle="--",
            alpha=0.35
        )

    ax.set_title(title)
    ax.grid(alpha=0.25)
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)


# ------------------------------------
# 内蔵サンプル
# ------------------------------------

if "samples" not in st.session_state:

    samples = []

    for i in range(24):
        x, y = generate_wave(i + 1)

        samples.append({
            "name": f"内蔵波形 {i+1:02d}",
            "wave": y,
            "builtin": True
        })

    st.session_state.samples = samples


# ------------------------------------
# 内蔵波形一覧
# ------------------------------------

st.header("① 内蔵サンプル")

with st.expander("24種類のサンプルを見る"):

    for start in range(0, 24, 3):

        cols = st.columns(3)

        for j, col in enumerate(cols):

            index = start + j

            if index >= 24:
                continue

            with col:
                item = st.session_state.samples[index]

                st.write(item["name"])

                fig, ax = plt.subplots(figsize=(4, 1.5))
                ax.plot(item["wave"])
                ax.grid(alpha=0.2)
                st.pyplot(fig)
                plt.close(fig)


# ------------------------------------
# 自作波形追加
# ------------------------------------

st.divider()
st.header("② 自分の波形を追加")

with st.form("add_wave"):

    sample_name = st.text_input(
        "波形名",
        placeholder="自作波形01"
    )

    upload = st.file_uploader(
        "波形画像",
        type=["png", "jpg", "jpeg"]
    )

    submitted = st.form_submit_button("追加")

    if submitted:

        if sample_name.strip() and upload:

            image = Image.open(upload)
            wave = extract_wave(image)

            if wave is None:
                st.error(
                    "波形を読み取れませんでした。緑色の線がはっきり見える画像を使ってください。"
                )
            else:
                st.session_state.samples.append({
                    "name": sample_name.strip(),
                    "wave": wave,
                    "builtin": False
                })

                st.success("追加しました。")
                st.rerun()

        else:
            st.warning("名前と画像を入力してください。")


# ------------------------------------
# 検索・分析
# ------------------------------------

st.divider()
st.header("③ 波形を分析")

query_file = st.file_uploader(
    "分析したい波形画像",
    type=["png", "jpg", "jpeg"],
    key="query"
)

if query_file:

    image = Image.open(query_file)
    query_wave = extract_wave(image)

    if query_wave is None:

        st.error(
            "波形を検出できませんでした。緑色の線がはっきり見える画像を使ってください。"
        )

    else:

        query_wave = normalize_wave(query_wave)

        st.subheader("読み取った波形")

        show_wave(
            query_wave,
            "アップロード画像から読み取った波形"
        )

        analysis = classify_wave(query_wave)

        st.subheader("④ 波形の特徴")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "全体の方向",
            analysis["direction"]
        )

        c2.metric(
            "山の数",
            len(analysis["peaks"])
        )

        c3.metric(
            "谷の数",
            len(analysis["valleys"])
        )

        st.write("### 検出した方向転換")

        if analysis["reversals"]:

            for name, position in analysis["reversals"]:
                st.write(
                    f"- {name}：全体の約{position}%地点"
                )

        else:
            st.write("明確な方向転換は検出されませんでした。")

        # --------------------------------
        # 類似波形
        # --------------------------------

        st.divider()
        st.header("⑤ 形が近い波形 TOP3")

        results = []

        for item in st.session_state.samples:

            score = similarity(
                query_wave,
                item["wave"]
            )

            results.append({
                "name": item["name"],
                "wave": item["wave"],
                "score": score
            })

        results.sort(
            key=lambda x: x["score"],
            reverse=True
        )

        for rank, item in enumerate(results[:3], 1):

            st.subheader(
                f"{rank}位：{item['name']}"
            )

            st.metric(
                "形状の類似度",
                f"{item['score']}%"
            )

            show_wave(
                item["wave"],
                item["name"]
            )

            features = classify_wave(
                item["wave"]
            )

            st.write(
                f"方向：{features['direction']}"
            )

            st.write(
                f"山：{len(features['peaks'])}個 / 谷：{len(features['valleys'])}個"
            )

st.divider()

st.caption(
    "Wave Pattern Analyzer | Synthetic waveform demo"
)
