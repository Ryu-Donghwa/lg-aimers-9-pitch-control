"""2023년 이전의 F 행을 학습에서 빼면 어떻게 되는지 확인한다.

최종 모델(batter)과 피처, 파라미터, 시드가 같고 학습 행만 다르다.
저장소 최상위 폴더에서 `python experiments/drop_old_f.py`.
2024는 채택 판단용(시드 3개), 2023은 원인 진단용이다.
"""

import os

import numpy as np

from cv import (
    TARGET_COL, OOF_DIR, load_data, fit_predict, oof_path, load_oof,
    score, brier,
)

LAST_OLD_SEASON = 2022
RUNS = [(2024, 42), (2024, 1), (2024, 2), (2023, 42)]


def main():
    os.makedirs(OOF_DIR, exist_ok=True)
    df, features = load_data()
    old_f = (df["game_type"] == "F") & (df["season"] <= LAST_OLD_SEASON)

    for year, seed in RUNS:
        valid = df[df["season"] == year]
        y = valid[TARGET_COL].to_numpy()
        preds = {}
        for name, keep in [("batter", df["season"] < year),
                           ("drop_old_f", (df["season"] < year) & ~old_f)]:
            p = load_oof(name, year, seed)
            if p is None:
                p = fit_predict("batter", df[keep], valid, features["batter"], seed)
                np.save(oof_path(name, year, seed), p)
            preds[name] = p

        before, after = preds["batter"], preds["drop_old_f"]
        print(f"{year} 시드 {seed:2d}: 점수 {score(y, before):7.1f} -> "
              f"{score(y, after):7.1f} ({score(y, after) - score(y, before):+7.1f}), "
              f"Brier {brier(y, before):.6f} -> {brier(y, after):.6f} "
              f"({brier(y, after) - brier(y, before):+.6f})")
        for game_type in ["R", "F"]:
            m = (valid["game_type"] == game_type).to_numpy()
            print(f"    {game_type}: 실제 {y[m].mean():.3f}, "
                  f"예측 {before[m].mean():.3f} -> {after[m].mean():.3f}, "
                  f"Brier {brier(y[m], before[m]):.5f} -> {brier(y[m], after[m]):.5f}")


if __name__ == "__main__":
    main()
