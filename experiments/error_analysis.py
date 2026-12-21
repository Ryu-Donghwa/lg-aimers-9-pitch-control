"""저장된 예측값(oof/)으로 모델이 어디서 틀리는지 나눠 본다.

저장소 최상위 폴더에서 실행 (먼저 experiments/cv.py로 예측값을 만들어 둔다):
    python experiments/error_analysis.py            # 최종 모델(batter)
    python experiments/error_analysis.py base       # 3차 모델
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cv import (  # noqa: E402
    YEARS, TARGET_COL, TEAM_KEYS, TEAM_SMOOTHING, load_data, load_oof,
)

CALIBRATION_BINS = [0, 0.45, 0.5, 0.55, 0.6, 0.65, 1.0]
PITCH_BINS = [-1, 0, 19, 99, 499, 10 ** 7]
PITCH_LABELS = ["0", "1-19", "20-99", "100-499", "500+"]


def summarize(frame, by, pred="pred"):
    g = frame.groupby(by, observed=True)
    return pd.DataFrame({
        "n": g.size(),
        "actual": g[TARGET_COL].mean(),
        "pred": g[pred].mean(),
        "brier": g["err"].mean(),
    }).round(4)


def team_persistence(df, config):
    """팀별 평균 오차가 다음 해에도 같은 방향으로 이어지는지 (연도 간 상관계수)."""
    for key in TEAM_KEYS:
        effects = {}
        for year in YEARS:
            rows = df[df["season"] == year]
            resid = rows[TARGET_COL] - load_oof(config, year, 42)
            g = (resid - resid.mean()).groupby(rows[key])
            effects[year] = g.sum() / (g.size() + TEAM_SMOOTHING)
        corr = {f"{y}->{y + 1}": round(float(effects[y].corr(effects[y + 1])), 2)
                for y in YEARS[:-1]}
        print(f"{key}: 팀 {len(effects[YEARS[-1]])}개, 연도 간 상관 {corr}")


def main():
    config = sys.argv[1] if len(sys.argv) > 1 else "batter"
    df, _ = load_data()
    keep = ["season", "game_type", TARGET_COL, "cur_pitcher_n"]
    parts = []
    for year in YEARS:
        part = df.loc[df["season"] == year, keep].copy()
        part["pred"] = load_oof(config, year, 42)
        parts.append(part)
    frame = pd.concat(parts)
    frame["err"] = (frame["pred"] - frame[TARGET_COL]) ** 2

    pd.set_option("display.width", 120)
    print(f"[{config}] 시즌 x 경기 유형")
    print(summarize(frame, ["season", "game_type"]))
    frame["pitches"] = pd.cut(frame["cur_pitcher_n"], PITCH_BINS, labels=PITCH_LABELS)
    print("\n투수의 이번 시즌 투구 수 (모든 시즌)")
    print(summarize(frame, "pitches"))
    frame["pred_bin"] = pd.cut(frame["pred"], CALIBRATION_BINS)
    print("\n예측 확률 구간 (모든 시즌)")
    print(summarize(frame, "pred_bin"))
    last = frame[frame["season"] == YEARS[-1]]
    print(f"\n예측 확률 구간 ({YEARS[-1]})")
    print(summarize(last, "pred_bin"))
    print("\n팀별 평균 오차의 지속성")
    team_persistence(df, config)


if __name__ == "__main__":
    main()
