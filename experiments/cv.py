"""시즌별 CV: 과거 시즌으로 학습해 다음 시즌(2020~2024)을 예측한다.

저장소 최상위 폴더에서 실행:
    python experiments/cv.py                 # 전체 구성
    python experiments/cv.py base batter     # 일부 구성
    python experiments/cv.py batter --seed 1 --years 2024

예측값은 experiments/oof/ 에 저장해 두고 다시 쓴다.

구성
    base     : 볼카운트, 주자 압박, 손잡이 일치 (리더보드 720점 구성)
    pitcher  : base + 투수의 이번 시즌 성적
    batter   : pitcher + 타자의 이번 시즌 성적 (최종 채택)
    residual : batter와 같은 피처, 이번 시즌 투수 성공률을 출발점으로 차이만 학습
    lgbm     : batter와 같은 피처, LightGBM

추가로 저장된 예측값에서 계산하는 것
    start    : 모델 없이 투수의 이번 시즌 성공률만 사용
    blend    : batter(XGBoost)와 lgbm의 50:50 평균
    team     : batter에 팀별 오차 보정
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from script import (  # noqa: E402
    add_engineered_features, add_platoon_feature, add_current_season,
    ENGINEERED_COLS, PLATOON_COLS, CURRENT_SEASON_COLS, PLAYERS,
    ID_COL, TARGET_COL,
)
from train import build_pipeline, make_season_end, CAT_COLS  # noqa: E402

DATA_DIR = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
OOF_DIR = os.environ.get("OOF_DIR", os.path.join(ROOT, "experiments", "oof"))
YEARS = [2020, 2021, 2022, 2023, 2024]
CONFIGS = ["base", "pitcher", "batter", "residual", "lgbm"]
TEAM_SMOOTHING = 1000
TEAM_KEYS = ["pitcher_team_id", "batter_team_id"]

# XGBoost 설정과 비슷한 강도로 맞춘 값 (튜닝하지 않음)
LGB_PARAMS = dict(
    n_estimators=600, learning_rate=0.01, max_depth=5, num_leaves=31,
    min_child_samples=1000, subsample=0.6, subsample_freq=1,
    colsample_bytree=0.6, reg_alpha=1.0, reg_lambda=1.0,
    n_jobs=-1, verbose=-1,
)


def load_data():
    test_cols = pd.read_csv(os.path.join(DATA_DIR, "test.csv"),
                            encoding="utf-8-sig", nrows=0).columns
    base = [c for c in test_cols if c != ID_COL]
    df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"),
                     encoding="utf-8-sig", usecols=base + [TARGET_COL])

    # 각 시즌의 행은 그보다 앞선 시즌의 값만 참조하므로 검증 시즌 정보가 섞이지 않는다.
    season_ends = {who: make_season_end(df, who) for who in PLAYERS}
    league = df.groupby("season")[TARGET_COL].mean()
    league_rate = {int(s): float(v) for s, v in league.items()}

    df = add_engineered_features(df)
    df = add_platoon_feature(df)
    for who in PLAYERS:
        df = add_current_season(df, who, season_ends[who], league_rate)

    common = base + ENGINEERED_COLS + PLATOON_COLS
    full = common + CURRENT_SEASON_COLS
    features = {
        "base": common,
        "pitcher": common + [c for c in CURRENT_SEASON_COLS if "pitcher" in c],
        "batter": full, "residual": full, "lgbm": full,
    }
    return df, features


def start_margin(df):
    p = df["cur_pitcher_success_rate"].clip(0.01, 0.99).to_numpy(dtype="float64")
    return np.log(p / (1 - p))


def fit_predict(config, train, valid, feats, seed):
    model = build_pipeline([c for c in feats if c not in CAT_COLS])
    model.set_params(clf__random_state=seed)
    if config in ("base", "pitcher", "batter"):
        model.fit(train[feats], train[TARGET_COL])
        return model.predict_proba(valid[feats])[:, 1]

    pre = model.named_steps["pre"]
    x_train = pre.fit_transform(train[feats])
    x_valid = pre.transform(valid[feats])
    if config == "residual":
        clf = model.named_steps["clf"]
        clf.fit(x_train, train[TARGET_COL], base_margin=start_margin(train))
        return clf.predict_proba(x_valid, base_margin=start_margin(valid))[:, 1]

    from lightgbm import LGBMClassifier
    clf = LGBMClassifier(**LGB_PARAMS, random_state=seed)
    clf.fit(x_train, train[TARGET_COL])
    return clf.predict_proba(x_valid)[:, 1]


def oof_path(config, year, seed):
    suffix = "" if seed == 42 else f"_seed{seed}"
    return os.path.join(OOF_DIR, f"{config}_{year}{suffix}.npy")


def load_oof(config, year, seed):
    path = oof_path(config, year, seed)
    return np.load(path) if os.path.exists(path) else None


def score(y, p):
    """대회 지표. 음수도 그대로 보여준다(대회에서는 0으로 처리)."""
    r = y.mean()
    return 100000 * (1 - np.mean((p - y) ** 2) / (r * (1 - r)))


def brier(y, p):
    """Brier Score (낮을수록 좋다)."""
    return np.mean((p - y) ** 2)


def team_correction(df, year, seed):
    """앞선 시즌의 (실제 - 예측)에서 팀 사이의 차이만 뽑아 보정값을 만든다."""
    past = [(s, load_oof("batter", s, seed)) for s in YEARS if s < year]
    if any(p is None for _, p in past):
        return None
    rows = df[df["season"] == year]
    total = np.zeros(len(rows))  # 2020은 과거 예측이 없어 보정 0
    if not past:
        return total
    for key in TEAM_KEYS:
        effects = []
        for season, p in past:
            old = df[df["season"] == season]
            resid = old[TARGET_COL] - p
            g = (resid - resid.mean()).groupby(old[key])
            effects.append(g.sum() / (g.size() + TEAM_SMOOTHING))
        mean_effect = pd.concat(effects, axis=1).fillna(0).mean(axis=1)
        total += rows[key].map(mean_effect).fillna(0).to_numpy()
    return total


def report(df, years, seed, metric="score"):
    measure = score if metric == "score" else brier
    table = {}
    correlations = {}
    for year in years:
        rows = df[df["season"] == year]
        y = rows[TARGET_COL].to_numpy()
        preds = {c: load_oof(c, year, seed) for c in CONFIGS}
        if preds["batter"] is not None and preds["lgbm"] is not None:
            correlations[year] = np.corrcoef(preds["batter"], preds["lgbm"])[0, 1]
        out = {c: measure(y, p) for c, p in preds.items() if p is not None}
        out["start"] = measure(
            y, rows["cur_pitcher_success_rate"].to_numpy(dtype="float64"))
        if preds["batter"] is not None:
            if preds["lgbm"] is not None:
                out["blend"] = measure(y, (preds["batter"] + preds["lgbm"]) / 2)
            corr = team_correction(df, year, seed)
            if corr is not None:
                out["team"] = measure(y, np.clip(preds["batter"] + corr, 0, 1))
        table[year] = out
    result = pd.DataFrame(table).T
    order = ["start"] + CONFIGS[:4] + ["lgbm", "blend", "team"]
    result = result[[c for c in order if c in result.columns]]
    if len(years) > 1:
        # 일부 시즌이 빠진 열은 평균을 내지 않는다
        result.loc["mean"] = result.mean(skipna=False)
    print(result.round(1 if metric == "score" else 6).to_string(na_rep="-"))
    if correlations:
        shown = {y: round(float(c), 4) for y, c in correlations.items()}
        print("batter와 lgbm의 예측 상관계수:", shown)


def main():
    parser = argparse.ArgumentParser(description="시즌별 CV")
    parser.add_argument("configs", nargs="*", help=f"생략하면 전체: {CONFIGS}")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--years", type=int, nargs="+", default=YEARS, choices=YEARS)
    parser.add_argument("--metric", choices=["score", "brier"], default="score",
                        help="결과 표에 출력할 지표")
    args = parser.parse_args()
    unknown = [c for c in args.configs if c not in CONFIGS]
    if unknown:
        parser.error(f"알 수 없는 구성: {unknown}")

    os.makedirs(OOF_DIR, exist_ok=True)
    df, features = load_data()

    for year in args.years:
        for config in args.configs or CONFIGS:
            path = oof_path(config, year, args.seed)
            if os.path.exists(path):
                continue
            print(f"학습: {config} {year}", flush=True)
            p = fit_predict(config, df[df["season"] < year],
                            df[df["season"] == year], features[config], args.seed)
            np.save(path, p)

    report(df, args.years, args.seed, args.metric)


if __name__ == "__main__":
    main()
