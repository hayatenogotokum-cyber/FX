def suggest_filename(purpose: str = "candle_checker") -> str:
    """
    GitHubの「Name your file...」欄に入れるPythonファイル名を決める関数。
    スマホの小さい画面で打ち間違えないよう、短めで分かりやすい名前を提案するよ！
    """
    clean_name = purpose.strip().lower().replace(" ", "_")
    if not clean_name.endswith(".py"):
        clean_name = f"{clean_name}.py"
    return clean_name


if __name__ == "__main__":
    print("おすすめファイル名:", suggest_filename("fx_candle_app"))
