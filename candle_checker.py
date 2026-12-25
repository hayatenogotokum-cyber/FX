from dataclasses import dataclass
from typing import List, Tuple
from PIL import Image


@dataclass
class CandleSignal:
    direction: str
    confidence: int
    reasons: List[str]


def estimate_chart_bias(image: Image.Image) -> CandleSignal:
    """
    ロウソク足チャート画像から簡易的な特徴量を計算し、
    上昇寄り・下降寄り・様子見のどれに傾いているか試算する関数。
    ※まだ学習済みAIや過去相場データを使った本格判定ではなく、
      特徴量を追加しやすいように整理したステップ2用コードだよ！
    """
    rgb = image.convert("RGB")
    width, height = rgb.size
    pixels = list(rgb.getdata())
    total = max(len(pixels), 1)

    avg_r = sum(p[0] for p in pixels) / total
    avg_g = sum(p[1] for p in pixels) / total
    avg_b = sum(p[2] for p in pixels) / total
    brightness = (avg_r + avg_g + avg_b) / 3.0

    # 緑と赤の差分でざっくり傾きを見る（チャート配色に合わせて後で調整する前提）
    rg_diff = avg_g - avg_r
    aspect_ratio = round(width / max(height, 1), 2)

    reasons: List[str] = [
        f"サイズ: {width}x{height}px（縦横比: {aspect_ratio}）",
        f"平均輝度: {brightness:.1f} / R-G差: {rg_diff:+.1f}",
    ]

    if rg_diff > 6.0:
        direction = "上がりそう（上昇寄りの試算）"
        confidence = min(85, int(55 + abs(rg_diff)))
        reasons.append("緑成分が赤成分よりやや優勢（仮の判定ルール）")
    elif rg_diff < -6.0:
        direction = "下がりそう（下降寄りの試算）"
        confidence = min(85, int(55 + abs(rg_diff)))
        reasons.append("赤成分が緑成分よりやや優勢（仮の判定ルール）")
    else:
        direction = "様子見（方向感うすめ）"
        confidence = 50
        reasons.append("色の偏りが小さく、まだ強いサインが出ていない状態")

    return CandleSignal(direction=direction, confidence=confidence, reasons=reasons)


def format_result(signal: CandleSignal) -> Tuple[str, str]:
    summary = f"{signal.direction}（目安スコア: {signal.confidence}%・テスト用）"
    notes = " / ".join(signal.reasons)
    return summary, notes


if __name__ == "__main__":
    # 動作確認用のダミー画像（200x120の緑っぽい画像）
    sample_img = Image.new("RGB", (200, 120), color=(90, 140, 100))
    res = format_result(estimate_chart_bias(sample_img))
    print("判定:", res[0])
    print("メモ:", res[1])
