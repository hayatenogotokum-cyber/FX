
import streamlit as st
import numpy as np
import pandas as pd
import cv2
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Candle Image Lab Ver.3",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Candle Image Lab Ver.3")
st.caption("画像認識・形状分類の学習アプリ")

st.info(
    "架空チャートや練習用画像を対象とした画像認識アプリです。"
    "実際の相場予測や売買判断には使用しません。"
)

# -------------------------
# 画像アップロード
# -------------------------

st.header("1. 画像アップロード")

uploaded = st.file_uploader(
    "練習用ローソク足画像を選択",
    type=["png", "jpg", "jpeg"]
)

def analyze_image(image):
    rgb = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    # 赤色領域
    red1 = cv2.inRange(
        hsv,
        np.array([0, 60, 50]),
        np.array([12, 255, 255])
    )

    red2 = cv2.inRange(
        hsv,
        np.array([168, 60, 50]),
        np.array([180, 255, 255])
    )

    red_mask = cv2.bitwise_or(red1, red2)

    # 緑色領域
    green_mask = cv2.inRange(
        hsv,
        np.array([35, 40, 40]),
        np.array([90, 255, 255])
    )

    combined = cv2.bitwise_or(
        red_mask,
        green_mask
    )

    # ノイズ除去
    kernel = np.ones((3, 3), np.uint8)

    combined = cv2.morphologyEx(
        combined,
        cv2.MORPH_OPEN,
        kernel
    )

    # 連結成分
    count, labels, stats, centroids = (
        cv2.connectedComponentsWithStats(
            combined,
            connectivity=8
        )
    )

    objects = []

    for i in range(1, count):
        x, y, w, h, area = stats[i]

        if area < 8:
            continue

        if h < 3:
            continue

        region = labels[y:y+h, x:x+w] == i

        red_pixels = np.count_nonzero(
            red_mask[y:y+h, x:x+w][region]
        )

        green_pixels = np.count_nonzero(
            green_mask[y:y+h, x:x+w][region]
        )

        color = (
            "赤"
            if red_pixels >= green_pixels
            else "緑"
        )

        ratio = w / max(h, 1)

        if ratio > 2:
            shape = "横長領域"
        elif ratio < 0.25:
            shape = "縦長領域"
        else:
            shape = "中間形状"

        objects.append({
            "X座標": int(x),
            "Y座標": int(y),
            "幅": int(w),
            "高さ": int(h),
            "画素数": int(area),
            "色": color,
            "形状": shape,
            "幅高さ比": round(ratio, 3)
        })

    return rgb, red_mask, green_mask, objects


# -------------------------
# 画像分析
# -------------------------

if uploaded is not None:

    try:
        image = Image.open(uploaded).convert("RGB")

        st.header("2. 読み込んだ画像")

        st.image(
            image,
            caption="アップロード画像",
            use_container_width=True
        )

        rgb, red_mask, green_mask, objects = (
            analyze_image(image)
        )

        df = pd.DataFrame(objects)

        st.header("3. 色領域分析")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "赤色画素数",
            f"{np.count_nonzero(red_mask):,}"
        )

        c2.metric(
            "緑色画素数",
            f"{np.count_nonzero(green_mask):,}"
        )

        c3.metric(
            "検出領域数",
            f"{len(objects)}"
        )

        col1, col2 = st.columns(2)

        with col1:
            st.image(
                red_mask,
                caption="赤色領域",
                use_container_width=True
            )

        with col2:
            st.image(
                green_mask,
                caption="緑色領域",
                use_container_width=True
            )

        # -------------------------
        # 検出位置の表示
        # -------------------------

        st.header("4. 検出位置")

        overlay = rgb.copy()

        for obj in objects:

            x = obj["X座標"]
            y = obj["Y座標"]
            w = obj["幅"]
            h = obj["高さ"]

            color = (
                (255, 80, 80)
                if obj["色"] == "赤"
                else (50, 220, 100)
            )

            cv2.rectangle(
                overlay,
                (x, y),
                (x+w, y+h),
                color,
                2
            )

        st.image(
            overlay,
            caption="検出領域の表示",
            use_container_width=True
        )

        # -------------------------
        # 分析表
        # -------------------------

        st.header("5. 分析結果")

        if len(df) > 0:

            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True
            )

            st.subheader("形状の分類")

            st.bar_chart(
                df["形状"].value_counts()
            )

            st.subheader("色の分類")

            st.bar_chart(
                df["色"].value_counts()
            )

            csv = df.to_csv(
                index=False,
                encoding="utf-8-sig"
            )

            st.download_button(
                "分析結果CSVをダウンロード",
                data=csv,
                file_name="image_analysis_ver3.csv",
                mime="text/csv"
            )

        else:
            st.warning(
                "認識できる色領域がありません。"
                "色や画像の大きさを確認してください。"
            )

        st.success("画像分析が完了しました。")

    except Exception as e:

        st.error(
            f"画像分析中にエラーが発生しました: {e}"
        )

else:

    st.header("2. サンプル画像")

    st.write(
        "画像をアップロードすると自動的に分析が始まります。"
    )

    st.success(
        "アプリは正常に起動しています。"
    )

st.divider()

st.caption(
    "Candle Image Lab Ver.3 | Educational image processing"
)
