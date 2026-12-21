"""추론 스크립트. 전처리 함수는 여기에만 정의하고 train.py도 이것을 가져다 쓴다.

모든 피처는 "그 행의 값"과 "학습 데이터에서 미리 구한 상수"만으로 계산한다.
다른 test 행의 값이나 통계는 쓰지 않는다.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd

ID_COL = "row_id"
TARGET_COL = "control_success"

# 이번 시즌 표본이 적을 때 직전 시즌 리그 평균 쪽으로 당기는 가중치
SMOOTHING = 50
PLAYERS = ["pitcher", "batter"]

ENGINEERED_COLS = [
    "is_first_pitch", "is_two_strike", "is_three_ball", "is_full_count",
    "is_waste_pitch_count", "is_must_strike_count", "count_diff",
    "runner1b_dp_pressure",
]
PLATOON_COLS = ["platoon_same_hand"]
CURRENT_SEASON_COLS = [
    "cur_pitcher_n", "cur_pitcher_success_rate",
    "cur_batter_n", "cur_batter_success_rate",
]


# =======================
# 전처리
# =======================

def add_engineered_features(df):
    """볼카운트 유형 + 1루 주자 병살 압박."""
    df = df.copy()
    balls = df["balls_before"]
    strikes = df["strikes_before"]

    df["is_first_pitch"] = ((balls == 0) & (strikes == 0)).astype(int)
    df["is_two_strike"] = (strikes == 2).astype(int)
    df["is_three_ball"] = (balls == 3).astype(int)
    df["is_full_count"] = ((balls == 3) & (strikes == 2)).astype(int)
    df["is_waste_pitch_count"] = ((strikes == 2) & (balls <= 1)).astype(int)
    df["is_must_strike_count"] = ((balls == 3) & (strikes <= 1)).astype(int)
    df["count_diff"] = balls - strikes
    df["runner1b_dp_pressure"] = (
        (df["runner_on_1b"] == 1) & (df["outs_before"] < 2)).astype(int)
    return df


def add_platoon_feature(df):
    """투수와 타자의 손잡이 일치 여부."""
    df = df.copy()
    df["platoon_same_hand"] = (df["pitcher_hand"] == df["batter_hand"]).astype(int)
    return df


def add_current_season(df, who, season_end, league_rate):
    """커리어 누적값에서 직전 시즌 말까지의 누적을 빼 이번 시즌 성적만 남긴다.

    who        : "pitcher" 또는 "batter"
    season_end : {who}_id, season, n_end, s_end (시즌 말까지의 누적 투구/성공 수)
    league_rate: {시즌: 리그 평균 성공률}
    """
    df = df.copy()
    key = f"{who}_id"
    n = df[f"asof_{who}_n"]
    s = (n * df[f"asof_{who}_success_rate"].fillna(0)).round()

    n0 = pd.Series(0.0, index=df.index)
    s0 = pd.Series(0.0, index=df.index)
    prior = pd.Series(np.nan, index=df.index)

    for season in df["season"].unique():
        rows = df["season"] == season
        past = season_end[season_end["season"] < season]
        last = past.sort_values("season").groupby(key).last()
        ids = df.loc[rows, key]
        n0[rows] = ids.map(last["n_end"]).fillna(0).values
        s0[rows] = ids.map(last["s_end"]).fillna(0).values

        earlier = [y for y in league_rate if y < season]
        prior[rows] = league_rate[max(earlier) if earlier else min(league_rate)]

    cur_n = (n - n0).clip(lower=0)
    cur_s = (s - s0).clip(lower=0, upper=cur_n)
    df[f"cur_{who}_n"] = cur_n.astype("float32")
    df[f"cur_{who}_success_rate"] = (
        (cur_s + SMOOTHING * prior) / (cur_n + SMOOTHING)).astype("float32")
    return df


def build_features(df, season_ends, league_rate):
    """season_ends: {"pitcher": DataFrame, "batter": DataFrame}"""
    df = add_engineered_features(df)
    df = add_platoon_feature(df)
    for who in PLAYERS:
        df = add_current_season(df, who, season_ends[who], league_rate)
    return df


def load_history(model_dir):
    season_ends = {
        who: pd.read_csv(os.path.join(model_dir, f"{who}_season_end.csv"))
        for who in PLAYERS
    }
    with open(os.path.join(model_dir, "league_rate.json"), encoding="utf-8") as f:
        league_rate = {int(k): v for k, v in json.load(f).items()}
    return season_ends, league_rate


# =======================
# main
# =======================

def main():
    model = joblib.load("./model/xgb.pkl")
    season_ends, league_rate = load_history("./model")

    test = pd.read_csv("./data/test.csv", encoding="utf-8-sig")
    sub = pd.read_csv("./data/sample_submission.csv", encoding="utf-8-sig")

    X = build_features(test, season_ends, league_rate)
    preds = model.predict_proba(X[list(model.feature_names_in_)])[:, 1]

    pred_map = dict(zip(test[ID_COL], preds))
    n_missing = int((~sub[ID_COL].isin(pred_map)).sum())
    if n_missing:
        print(f"경고: 예측이 없어 placeholder를 유지한 row_id {n_missing}건")
    sub[TARGET_COL] = sub[ID_COL].map(pred_map).fillna(sub[TARGET_COL])

    os.makedirs("./output", exist_ok=True)
    sub.to_csv("./output/submission.csv", index=False, encoding="utf-8")
    print(f"Saved: ./output/submission.csv (rows={len(sub)})")


if __name__ == "__main__":
    main()
