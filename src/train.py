"""제출용 모델 학습. 3차 제출 구성(리더보드 720점)에 투수·타자 "이번 시즌 성적"을 더했다.

시즌별 CV, 0으로 자르기 전 점수 (3차 -> +투수 -> +타자):
    2020   342 ->   454 ->   577
    2021  1348 ->  1496 ->  1577
    2022  2319 ->  2412 ->  2414
    2023 -1109 ->  -763 ->  -496
    2024   696 ->   791 ->   828
2024의 타자 효과는 시드 3개에서 +29 ~ +42 (experiments/cv.py --seed).
리더보드에는 제출해 보지 않은 구성이다.

전처리 함수는 script.py에 있다. 실행: 저장소 최상위 폴더에서 `python src/train.py`
"""

import json
import os
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from xgboost import XGBClassifier

from script import (
    ID_COL, TARGET_COL, PLAYERS,
    ENGINEERED_COLS, PLATOON_COLS, CURRENT_SEASON_COLS,
    build_features,
)

DATA_DIR = os.environ.get("DATA_DIR", "data")
CAT_COLS = ["top_bottom", "game_type", "base_state"]

# 랜덤서치 후 5-fold CV로 재검증해 고른 값
XGB_PARAMS = dict(
    n_estimators=600, max_depth=5, learning_rate=0.01,
    subsample=0.6, colsample_bytree=0.6, min_child_weight=500,
    reg_lambda=1.0, reg_alpha=1.0, gamma=2.0,
)


def make_season_end(train, who):
    """선수별 시즌 말까지의 누적 투구 수와 성공 수."""
    n_col = f"asof_{who}_n"
    last = train.loc[train.groupby([f"{who}_id", "season"])[n_col].idxmax()]
    successes = (last[n_col] * last[f"asof_{who}_success_rate"].fillna(0)).round()
    return pd.DataFrame({
        f"{who}_id": last[f"{who}_id"],
        "season": last["season"],
        "n_end": last[n_col] + 1,
        "s_end": (successes + last[TARGET_COL]).astype(int),
    })


def build_pipeline(num_cols):
    preprocessor = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value",
                               unknown_value=-1), CAT_COLS),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ])
    return Pipeline([
        ("pre", preprocessor),
        ("clf", XGBClassifier(
            **XGB_PARAMS,
            tree_method="hist",
            device="cpu",
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
            random_state=42,
        )),
    ])


def main():
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                            encoding="utf-8-sig", nrows=0).columns
    base_features = [c for c in test_cols if c != ID_COL]

    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                        encoding="utf-8-sig",
                        usecols=base_features + [TARGET_COL])
    print("train:", train.shape)

    season_ends = {who: make_season_end(train, who) for who in PLAYERS}
    league = train.groupby("season")[TARGET_COL].mean()
    league_rate = {int(season): float(rate) for season, rate in league.items()}

    train = build_features(train, season_ends, league_rate)
    features = base_features + ENGINEERED_COLS + PLATOON_COLS + CURRENT_SEASON_COLS

    model = build_pipeline([c for c in features if c not in CAT_COLS])
    started = time.time()
    model.fit(train[features], train[TARGET_COL])
    print(f"학습 완료 :: {time.time() - started:.1f}s (피처 {len(features)}개)")

    os.makedirs("./model", exist_ok=True)
    joblib.dump(model, "./model/xgb.pkl", compress=3)
    for who in PLAYERS:
        season_ends[who].to_csv(f"./model/{who}_season_end.csv", index=False)
    with open("./model/league_rate.json", "w", encoding="utf-8") as f:
        json.dump(league_rate, f)
    print("저장 완료: ./model/")


if __name__ == "__main__":
    main()
